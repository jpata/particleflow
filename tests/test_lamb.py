import copy
import math

import pytest
import torch
from torch.optim import Optimizer

from mlpf.optimizers.lamb import Lamb


class ReferenceLamb(Optimizer):
    """Per-tensor Lamb implementation that preceded the foreach rewrite, kept as a numerical reference."""

    def __init__(
        self,
        params,
        lr=1e-3,
        bias_correction=True,
        betas=(0.9, 0.999),
        eps=1e-6,
        weight_decay=0.01,
        grad_averaging=True,
        max_grad_norm=1.0,
        trust_clip=False,
        always_adapt=False,
    ):
        defaults = dict(
            lr=lr,
            bias_correction=bias_correction,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            grad_averaging=grad_averaging,
            max_grad_norm=max_grad_norm,
            trust_clip=trust_clip,
            always_adapt=always_adapt,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        device = self.param_groups[0]["params"][0].device
        one_tensor = torch.tensor(1.0, device=device)
        global_grad_norm = torch.zeros(1, device=device)
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("Lamb does not support sparse gradients, consider SparseAdam instad.")
                global_grad_norm.add_(grad.pow(2).sum())

        global_grad_norm = torch.sqrt(global_grad_norm)
        max_grad_norm = torch.tensor(self.defaults["max_grad_norm"], device=device)
        clip_global_grad_norm = torch.where(global_grad_norm > max_grad_norm, global_grad_norm / max_grad_norm, one_tensor)

        for group in self.param_groups:
            bias_correction = 1 if group["bias_correction"] else 0
            beta1, beta2 = group["betas"]
            grad_averaging = 1 if group["grad_averaging"] else 0
            beta3 = 1 - beta1 if grad_averaging else 1.0

            if "step" in group:
                group["step"] += 1
            else:
                group["step"] = 1

            if bias_correction:
                bias_correction1 = 1 - beta1 ** group["step"]
                bias_correction2 = 1 - beta2 ** group["step"]
            else:
                bias_correction1, bias_correction2 = 1.0, 1.0

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.div_(clip_global_grad_norm)
                state = self.state[p]
                if len(state) == 0:
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)

                exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
                exp_avg.mul_(beta1).add_(grad, alpha=beta3)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(group["eps"])
                update = (exp_avg / bias_correction1).div_(denom)

                weight_decay = group["weight_decay"]
                if weight_decay != 0:
                    update.add_(p, alpha=weight_decay)

                if weight_decay != 0 or group["always_adapt"]:
                    w_norm = p.norm(2.0)
                    g_norm = update.norm(2.0)
                    trust_ratio = torch.where(
                        w_norm > 0,
                        torch.where(g_norm > 0, w_norm / g_norm, one_tensor),
                        one_tensor,
                    )
                    if group["trust_clip"]:
                        trust_ratio = torch.minimum(trust_ratio, one_tensor)
                    update.mul_(trust_ratio)

                p.add_(update, alpha=-group["lr"])

        return loss


class _Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.inp = torch.nn.Linear(8, 32)
        self.norm = torch.nn.LayerNorm(32)
        self.hidden = torch.nn.Linear(32, 32)
        self.out = torch.nn.Linear(32, 3)
        self.unused = torch.nn.Linear(4, 4)  # never receives a gradient

    def forward(self, x):
        return self.out(torch.relu(self.hidden(self.norm(torch.relu(self.inp(x))))))


def _param_groups(model):
    return [
        {"params": [model.inp.weight, model.hidden.weight, model.unused.weight]},
        {"params": [model.inp.bias, model.hidden.bias, model.norm.weight, model.norm.bias], "weight_decay": 0.0},
        {"params": [model.out.weight], "trust_clip": True, "lr": 3e-3},
        {"params": [model.out.bias, model.unused.bias], "weight_decay": 0.0, "always_adapt": True, "bias_correction": False, "grad_averaging": False},
    ]


def _make(opt_cls, seed=0):
    torch.manual_seed(seed)
    model = _Net()
    return model, opt_cls(_param_groups(model), lr=1e-2, weight_decay=0.01, max_grad_norm=0.5)


def _train(model, opt, steps, seed):
    gen = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        x = torch.randn(64, 8, generator=gen)
        y = torch.randn(64, 3, generator=gen)
        for p in model.parameters():
            p.grad = None
        torch.nn.functional.mse_loss(model(x), y).backward()
        opt.step()


def _max_deviation(model_a, opt_a, model_b, opt_b):
    """Max absolute and relative (to the tensor's max magnitude) deviation over params and optimizer state."""
    pairs = list(zip(model_a.parameters(), model_b.parameters()))
    for pa, pb in zip(model_a.parameters(), model_b.parameters()):
        sa, sb = opt_a.state.get(pa, {}), opt_b.state.get(pb, {})
        assert sa.keys() == sb.keys()
        pairs += [(sa[k], sb[k]) for k in sa]
    max_abs = max((a - b).abs().max().item() for a, b in pairs)
    max_rel = max(((a - b).abs().max() / a.abs().max().clamp(min=1e-30)).item() for a, b in pairs)
    return max_abs, max_rel


def test_lamb_matches_reference_implementation():
    model_ref, opt_ref = _make(ReferenceLamb)
    model_new, opt_new = _make(Lamb)
    _train(model_ref, opt_ref, 50, seed=1)
    _train(model_new, opt_new, 50, seed=1)

    assert [g["step"] for g in opt_new.param_groups] == [g["step"] for g in opt_ref.param_groups] == [50] * 4
    assert model_new.unused.weight not in opt_new.state
    max_abs, max_rel = _max_deviation(model_ref, opt_ref, model_new, opt_new)
    print(f"Lamb vs reference after 50 steps: max abs {max_abs:.2e}, max rel {max_rel:.2e}")
    assert max_rel < 1e-5


def test_lamb_resumes_from_reference_state_dict():
    model_ref, opt_ref = _make(ReferenceLamb)
    _train(model_ref, opt_ref, 20, seed=2)
    saved_model, saved_opt = copy.deepcopy(model_ref.state_dict()), copy.deepcopy(opt_ref.state_dict())
    _train(model_ref, opt_ref, 20, seed=3)

    model_new, opt_new = _make(Lamb, seed=123)
    model_new.load_state_dict(saved_model)
    opt_new.load_state_dict(saved_opt)
    _train(model_new, opt_new, 20, seed=3)

    assert [g["step"] for g in opt_new.param_groups] == [40] * 4
    max_abs, max_rel = _max_deviation(model_ref, opt_ref, model_new, opt_new)
    print(f"Lamb resumed from reference state_dict: max abs {max_abs:.2e}, max rel {max_rel:.2e}")
    assert max_rel < 1e-5
    # The state_dict written by the new implementation keeps the reference format.
    new_sd, ref_sd = opt_new.state_dict(), opt_ref.state_dict()
    assert new_sd["state"].keys() == ref_sd["state"].keys()
    assert all(new_sd["state"][k].keys() == {"exp_avg", "exp_avg_sq"} for k in new_sd["state"])
    assert [g.keys() for g in new_sd["param_groups"]] == [g.keys() for g in ref_sd["param_groups"]]


def test_lamb_rejects_sparse_gradients():
    emb = torch.nn.Embedding(10, 4, sparse=True)
    opt = Lamb(emb.parameters())
    emb(torch.tensor([1, 2])).sum().backward()
    with pytest.raises(RuntimeError, match="sparse"):
        opt.step()
