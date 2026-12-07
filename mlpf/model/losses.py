from typing import ClassVar, Optional

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn import functional as F

from mlpf.logger import _logger

REGRESSION_FEATURES = ("pt", "eta", "sin_phi", "cos_phi", "energy")
LOSS_TASKS = (
    "Classification_binary",
    "Classification",
    "Regression_pt",
    "Regression_eta",
    "Regression_sin_phi",
    "Regression_cos_phi",
    "Regression_energy",
)


class CalibratedTaskLossWeights(nn.Module):
    """Calibrate task weights from early losses once, then keep them fixed."""

    method = "calibrated"

    def __init__(self, calibration_steps=100, epsilon=1e-8, min_weight=1e-2, max_weight=1e3):
        super().__init__()
        self.tasks = LOSS_TASKS
        self.calibration_steps = calibration_steps
        self.epsilon = epsilon
        self.min_weight = min_weight
        self.max_weight = max_weight
        self.reference_task_index = self.tasks.index("Classification_binary")

        # These buffers make both a completed and a partially completed
        # calibration exactly resumable from a checkpoint.
        self.register_buffer("weights", torch.ones(len(self.tasks)))
        self.register_buffer("loss_sums", torch.zeros(len(self.tasks), dtype=torch.float64))
        self.register_buffer("calibration_count", torch.tensor(0, dtype=torch.long))
        self.register_buffer("calibration_observations", torch.tensor(0, dtype=torch.long))
        self.register_buffer("calibrated", torch.tensor(False, dtype=torch.bool))

    def current_weights(self):
        return dict(zip(self.tasks, self.weights))

    @torch.no_grad()
    def _record_calibration_losses(self, losses):
        if self.calibrated:
            return

        batch_losses = torch.stack([losses[task].detach() for task in self.tasks]).to(dtype=self.loss_sums.dtype)
        observations = 1
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(batch_losses, op=dist.ReduceOp.SUM)
            observations = dist.get_world_size()

        # Reducing every calibration batch keeps these buffers identical on all
        # ranks, including when DDP broadcasts model buffers before a forward.
        self.loss_sums.add_(batch_losses)
        self.calibration_count.add_(1)
        self.calibration_observations.add_(observations)
        if self.calibration_count.item() < self.calibration_steps:
            return

        mean_losses = self.loss_sums / self.calibration_observations
        if not torch.isfinite(mean_losses).all():
            raise RuntimeError(f"Non-finite task losses during weight calibration: {mean_losses}")

        reference_loss = mean_losses[self.reference_task_index]
        calibrated_weights = reference_loss / mean_losses.clamp_min(self.epsilon)
        calibrated_weights.clamp_(min=self.min_weight, max=self.max_weight)
        self.weights.copy_(calibrated_weights.to(dtype=self.weights.dtype))
        self.calibrated.fill_(True)

        task_means = {task: value.item() for task, value in zip(self.tasks, mean_losses)}
        task_weights = {task: value.item() for task, value in self.current_weights().items()}
        _logger.info(
            f"Calibrated fixed task weights after {self.calibration_count.item()} steps "
            f"({self.calibration_observations.item()} rank-batches); they will apply from the next training step: "
            f"losses={task_means}, weights={task_weights}"
        )

    def forward(self, losses):
        # Clone so the last calibration batch is still optimized with unit
        # weights; calibrated weights take effect on the following step.
        applied_weights = self.weights.clone()
        weighted_losses = []
        diagnostics = {
            "weight": {},
            "weighted_loss": {},
        }
        for task, weight in zip(self.tasks, applied_weights):
            weighted_loss = weight * losses[task]
            diagnostics["weight"][task] = weight
            diagnostics["weighted_loss"][task] = weighted_loss
            weighted_losses.append(weighted_loss)

        if self.training:
            self._record_calibration_losses(losses)
        return sum(weighted_losses), diagnostics


class FAMOTaskLossWeights(nn.Module):
    """FAMO (Liu et al., NeurIPS 2023) on four particle reconstruction objectives.

    The detached coefficients have the gradient of FAMO's normalized log-loss
    surrogate. A constant fixed on the first batch preserves the initial scale
    of the seven component objectives relative to the fixed regularizers.
    """

    method = "famo"
    groups: ClassVar[dict[str, tuple[str, ...]]] = {
        "presence": ("Classification_binary",),
        "pid": ("Classification",),
        "direction": ("Regression_eta", "Regression_sin_phi", "Regression_cos_phi"),
        "momentum": ("Regression_pt", "Regression_energy"),
    }

    def __init__(self, epsilon=1e-8):
        super().__init__()
        self.epsilon = epsilon
        for name in ("logits", "first_moment", "second_moment"):
            self.register_buffer(name, torch.zeros(len(self.groups)))
        self.register_buffer("group_weights", torch.ones(len(self.groups)))
        self.register_buffer("scale", torch.tensor(0.0))
        self.register_buffer("updates", torch.tensor(0, dtype=torch.long))
        self.register_buffer("before", torch.zeros(len(self.groups)), persistent=False)

    def group_losses(self, losses):
        return torch.stack([torch.stack([losses[k].float() for k in keys]).mean() for keys in self.groups.values()])

    @classmethod
    def task_weights(cls, group_weights):
        """Expand the applied group weights into coefficients for the raw losses."""
        return {task: group_weights[group] / len(tasks) for group, tasks in cls.groups.items() for task in tasks}

    @staticmethod
    def _global_mean(values):
        result = values.detach().clone()
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(result)
            result.div_(dist.get_world_size())
        return result

    def _coefficients(self, means):
        # A group without supervision should not absorb all the weight via 1/epsilon.
        inverse = torch.where(means > 0, self.logits.softmax(0) / (means + self.epsilon), 0.0)
        return inverse / inverse.sum().clamp_min(self.epsilon)

    def forward(self, losses):
        grouped = self.group_losses(losses)
        if self.training:
            means = self._global_mean(grouped)
            coeff = self._coefficients(means)
            sizes = means.new_tensor([len(keys) for keys in self.groups.values()])
            initial_scale = means.dot(sizes) / coeff.dot(means).clamp_min(self.epsilon)
            self.scale.copy_(torch.where(self.scale > 0, self.scale, initial_scale))
            self.before.copy_(means)
            self.group_weights.copy_(coeff * self.scale)
        weights = self.group_weights.clone()
        weighted = grouped * weights
        diagnostics = {"weight": dict(zip(self.groups, weights)), "weighted_loss": dict(zip(self.groups, weighted.detach()))}
        return weighted.sum(), diagnostics

    @torch.no_grad()
    def update(self, post_losses):
        after = self._global_mean(self.group_losses(post_losses))
        progress = (self.before + self.epsilon).log() - (after + self.epsilon).log()
        z = self.logits.softmax(0)
        # Softmax Jacobian times log-loss decrease, followed by Adam on logits
        # with the reference implementation's coupled weight decay and defaults.
        grad = z * (progress - z.dot(progress)) + 0.01 * self.logits
        self.updates.add_(1)
        self.first_moment.lerp_(grad, 0.1)
        self.second_moment.mul_(0.999).addcmul_(grad, grad, value=0.001)
        m = self.first_moment / (1 - 0.9 ** self.updates)
        v = self.second_moment / (1 - 0.999 ** self.updates)
        self.logits.addcdiv_(m, v.sqrt() + 1e-8, value=-0.025)
        self.group_weights.copy_(self._coefficients(after) * self.scale)


def make_task_loss_weighter(task_loss_weights):
    settings = dict(task_loss_weights)
    method = settings.pop("method", "calibrated")
    if method == "famo":
        return FAMOTaskLossWeights(epsilon=settings.get("epsilon", 1e-8))
    if method != "calibrated":
        raise ValueError(f"Unknown task loss weighting method {method}")
    return CalibratedTaskLossWeights(**settings)


def _mask_no_target_regression(y, ypred):
    """Return copies with regression values zeroed where no target particle exists."""
    is_no_target = y["cls_id"] == 0

    def mask_values(values):
        masked = dict(values)
        for key in REGRESSION_FEATURES:
            if key in masked:
                masked[key] = torch.where(is_no_target, torch.zeros_like(masked[key]), masked[key])
        return masked

    return mask_values(y), mask_values(ypred)


def sliced_wasserstein_loss(y_pred, y_true, num_projections=200):
    # create normalized random basis vectors
    theta = torch.randn(num_projections, y_true.shape[-1]).to(device=y_true.device)
    theta = theta / torch.sqrt(torch.sum(theta**2, dim=1, keepdims=True))

    # project the features with the random basis
    A = torch.matmul(y_true, torch.transpose(theta, -1, -2))
    B = torch.matmul(y_pred, torch.transpose(theta, -1, -2))

    A_sorted = torch.sort(A, dim=-2).values
    B_sorted = torch.sort(B, dim=-2).values

    ret = torch.sqrt(torch.sum(torch.pow(A_sorted - B_sorted, 2), dim=[-1, -2]))
    return ret


def classification_loss(y, ypred, binary_focal_gamma=None):
    """Compute per-element particle-presence and particle-ID losses."""
    cls_id = y["cls_id"]
    num_elements = cls_id.numel()
    is_particle = cls_id != 0

    if binary_focal_gamma is None:
        binary = 10.0 * F.cross_entropy(ypred["cls_binary"], is_particle.long())
    else:
        binary = 10.0 * FocalLoss(gamma=binary_focal_gamma)(ypred["cls_binary"], is_particle.long())

    pid_per_element = FocalLoss(gamma=2.0, reduction="none")(ypred["cls_id_onehot"], cls_id)
    pid_per_element = torch.where(is_particle, pid_per_element, torch.zeros_like(pid_per_element))
    pid = pid_per_element.sum() / num_elements

    return {
        "Classification_binary": binary,
        "Classification": pid,
    }


def regression_loss(y, ypred, input_pt, regression_weights):
    """Compute per-particle kinematic losses for flattened event elements."""
    is_particle = y["cls_id"] != 0
    num_particles = is_particle.sum().clamp_min(1)
    sqrt_target_pt = torch.sqrt(torch.clamp(torch.exp(y["pt"]) * input_pt, min=1e-6))

    losses = {}
    for feature in REGRESSION_FEATURES:
        weight = regression_weights[feature]
        prediction = torch.nan_to_num(ypred[feature])
        per_element = weight * F.mse_loss(prediction, y[feature], reduction="none")
        per_element = torch.where(is_particle, per_element, torch.zeros_like(per_element))
        # Weight per-particle losses by sqrt(pt) for all kinematic targets so
        # high-pt particles (which dominate jet axes) drive eta/phi learning
        # too, not just pt/energy.
        per_element = per_element * sqrt_target_pt
        losses[f"Regression_{feature}"] = per_element.sum() / num_particles

    return losses


def particle_loss(y, ypred, input_pt, regression_weights, *, binary_focal_gamma=None):
    """Compute classification and regression losses over flattened particles."""
    losses = classification_loss(y, ypred, binary_focal_gamma=binary_focal_gamma)
    losses.update(regression_loss(y, ypred, input_pt, regression_weights))
    return losses


def event_loss(y, ypred, batch, regression_weights, *, binary_focal_gamma=None):
    """Compute losses for complete padded event batches.

    The standard loss currently contains only independent particle terms.
    Event-level terms comparing particle collections can be added here.
    """
    y, ypred = _mask_no_target_regression(y, ypred)
    valid = batch.mask.bool()

    particle_targets = {
        "cls_id": y["cls_id"][valid],
        **{feature: y[feature][valid] for feature in REGRESSION_FEATURES},
    }
    particle_predictions = {
        "cls_binary": ypred["cls_binary"][valid],
        "cls_id_onehot": ypred["cls_id_onehot"][valid],
        **{feature: ypred[feature][valid] for feature in REGRESSION_FEATURES},
    }
    input_pt = batch.X[..., 1][valid]

    return particle_loss(
        particle_targets,
        particle_predictions,
        input_pt,
        regression_weights,
        binary_focal_gamma=binary_focal_gamma,
    )


def mlpf_loss(y, ypred, batch, regression_weights, task_loss_weighter=None, *, binary_focal_gamma=None):
    """Compute the standard MLPF objective for a batch of events."""
    if task_loss_weighter is None:
        loss = event_loss(y, ypred, batch, regression_weights, binary_focal_gamma=binary_focal_gamma)
        loss_opt = sum(loss.values())
        task_loss_diagnostics = None
    else:
        unweighted_regression_weights = {feature: 1.0 for feature in REGRESSION_FEATURES}
        loss = event_loss(y, ypred, batch, unweighted_regression_weights, binary_focal_gamma=binary_focal_gamma)
        loss_opt, task_loss_diagnostics = task_loss_weighter(loss)

    loss["Total"] = loss_opt
    if torch.isnan(loss_opt):
        _logger.error(ypred)
        _logger.error(loss)
        raise Exception("Loss became NaN")

    # store these separately but detached
    for k in loss.keys():
        loss[k] = loss[k].detach()

    if task_loss_diagnostics is not None:
        task_loss_diagnostics = {
            diagnostic_name: {task: value.detach() for task, value in diagnostic_values.items()}
            for diagnostic_name, diagnostic_values in task_loss_diagnostics.items()
        }

    return loss_opt, loss, task_loss_diagnostics


# from https://github.com/AdeelH/pytorch-multi-class-focal-loss/blob/master/focal_loss.py
class FocalLoss(nn.Module):
    """Focal Loss, as described in https://arxiv.org/abs/1708.02002.
    It is essentially an enhancement to cross entropy loss and is
    useful for classification tasks when there is a large class imbalance.
    x is expected to contain raw, unnormalized scores for each class.
    y is expected to contain class labels.
    Shape:
        - x: (batch_size, C) or (batch_size, C, d1, d2, ..., dK), K > 0.
        - y: (batch_size,) or (batch_size, d1, d2, ..., dK), K > 0.
    """

    def __init__(self, alpha: Optional[Tensor] = None, gamma: float = 0.0, reduction: str = "mean", ignore_index: int = -100):
        """Constructor.
        Args:
            alpha (Tensor, optional): Weights for each class. Defaults to None.
            gamma (float, optional): A constant, as described in the paper.
                Defaults to 0.
            reduction (str, optional): 'mean', 'sum' or 'none'.
                Defaults to 'mean'.
            ignore_index (int, optional): class label to ignore.
                Defaults to -100.
        """
        if reduction not in ("mean", "sum", "none"):
            raise ValueError('Reduction must be one of: "mean", "sum", "none".')

        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

        self.nll_loss = nn.NLLLoss(weight=alpha, reduction="none")

    def __repr__(self):
        arg_keys = ["alpha", "gamma", "reduction"]
        arg_vals = [self.__dict__[k] for k in arg_keys]
        arg_strs = [f"{k}={v!r}" for k, v in zip(arg_keys, arg_vals)]
        arg_str = ", ".join(arg_strs)
        return f"{type(self).__name__}({arg_str})"

    def forward(self, x: Tensor, y: Tensor) -> Tensor:
        if x.ndim > 2:
            # (N, C, d1, d2, ..., dK) --> (N * d1 * ... * dK, C)
            c = x.shape[1]
            x = x.permute(0, *range(2, x.ndim), 1).reshape(-1, c)
            # (N, d1, d2, ..., dK) --> (N * d1 * ... * dK,)
            y = y.view(-1)

        # compute weighted cross entropy term: -alpha * log(pt)
        # (alpha is already part of self.nll_loss)
        log_p = F.log_softmax(x, dim=-1)
        ce = self.nll_loss(log_p, y)

        # get true class column from each row
        # this is slow due to indexing
        # all_rows = torch.arange(len(x))
        # log_pt = log_p[all_rows, y]
        log_pt = torch.gather(log_p, 1, y.unsqueeze(dim=-1)).squeeze(dim=-1)

        # compute focal term: (1 - pt)^gamma
        pt = log_pt.exp()
        focal_term = (1 - pt) ** self.gamma

        # the full loss: -alpha * ((1 - pt)^gamma) * log(pt)
        loss = focal_term * ce

        if self.reduction == "mean":
            loss = loss.mean()
        elif self.reduction == "sum":
            loss = loss.sum()

        return loss
