import json
import math
import os
import pickle as pkl
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.utils.data
from torch.optim.lr_scheduler import OneCycleLR, CosineAnnealingLR, ConstantLR, LambdaLR
import logging
from mlpf.conf import (
    MLPFConfig,
    Y_FEATURES,
    LRSchedule,
    WSDDecayShape,
    WSDScheduleConfig,
)


def rank_device(rank):
    """Device of a worker. rank is the global DDP rank (or "cpu"); the GPU is the local one,
    LOCAL_RANK under torchrun (multi-node, where the global rank exceeds the GPUs of a node), else rank."""
    if rank == "cpu":
        return torch.device("cpu")
    return torch.device("cuda", int(os.environ.get("LOCAL_RANK", rank)))


def unpack_target(y, model):
    ret = {}
    ret["cls_id"] = y[..., 0].long()
    ret["charge"] = torch.clamp((y[..., 1] + 1).to(dtype=torch.float32), 0, 2)  # -1, 0, 1 -> 0, 1, 2

    for i, feat in enumerate(Y_FEATURES):
        if i >= y.shape[-1]:
            break
        if i >= 2:  # skip the cls and charge as they are defined above
            ret[feat] = y[..., i].to(dtype=torch.float32)
    ret["phi"] = torch.atan2(ret["sin_phi"], ret["cos_phi"])
    # ispu can be fractional (pileup share of a merged target's energy, ColliderML): label by majority
    ret["ispu"] = (ret["ispu"] >= 0.5).to(dtype=torch.float32)
    # do some sanity checks
    # assert torch.all(ret["pt"] >= 0.0)  # pt
    # assert torch.all(torch.abs(ret["sin_phi"]) <= 1.0)  # sin_phi
    # assert torch.all(torch.abs(ret["cos_phi"]) <= 1.0)  # cos_phi
    # assert torch.all(ret["energy"] >= 0.0)  # energy

    # note ~ momentum = ["pt", "eta", "sin_phi", "cos_phi", "energy"]
    ret["momentum"] = y[..., 2:7].to(dtype=torch.float32)
    ret["p4"] = torch.cat([ret["pt"].unsqueeze(-1), ret["eta"].unsqueeze(-1), ret["phi"].unsqueeze(-1), ret["energy"].unsqueeze(-1)], dim=-1)

    return ret


# @torch.compile
def unpack_predictions(preds):
    ret = {}
    ret["cls_binary"], ret["cls_id_onehot"], ret["momentum"], ret["ispu"] = preds

    # unpacking
    ret["pt"] = ret["momentum"][..., 0]
    ret["eta"] = ret["momentum"][..., 1]
    ret["sin_phi"] = ret["momentum"][..., 2]
    ret["cos_phi"] = ret["momentum"][..., 3]
    ret["energy"] = ret["momentum"][..., 4]

    # first get the cases where a particle was predicted
    ret["cls_id"] = torch.argmax(ret["cls_binary"], dim=-1)
    # when a particle was predicted, get the particle ID
    ret["cls_id"][ret["cls_id"] == 1] = torch.argmax(ret["cls_id_onehot"], dim=-1)[ret["cls_id"] == 1]

    # get the predicted particle ID
    # ret["cls_id"] = torch.argmax(ret["cls_id_onehot"], dim=-1)

    # particle properties
    ret["phi"] = torch.atan2(ret["sin_phi"], ret["cos_phi"])
    p4_tensor_list = [
        ret["pt"].unsqueeze(dim=-1),
        ret["eta"].unsqueeze(dim=-1),
        ret["phi"].unsqueeze(dim=-1),
        ret["energy"].unsqueeze(dim=-1),
    ]
    ret["p4"] = torch.cat(p4_tensor_list, dim=-1)

    return ret


def save_HPs(config: MLPFConfig, mlpf, outdir):
    """Simple function to store the model parameters and training hyperparameters."""

    with open(f"{outdir}/model_kwargs.pkl", "wb") as f:
        pkl.dump(config, f, protocol=pkl.HIGHEST_PROTOCOL)

    num_mlpf_parameters = sum(p.numel() for p in mlpf.parameters() if p.requires_grad)

    with open(f"{outdir}/hyperparameters.json", "w") as fp:  # dump hyperparameters
        outdict = {"num_mlpf_params": num_mlpf_parameters}
        outdict.update(config.model_dump(mode="json"))
        json.dump(outdict, fp)


def get_model_state_dict(model):
    if isinstance(model, torch.nn.parallel.DistributedDataParallel):
        return model.module.state_dict()
    else:
        return model.state_dict()


def print_optimizer_stats(optimizer, stage):
    print(f"\nOptimizer statistics {stage}:")
    for i, param_group in enumerate(optimizer.param_groups):
        print(f"  Parameter group {i}:")
        print(f"    Learning rate: {param_group['lr']}")
        print(f"    Weight decay: {param_group['weight_decay']}")
        if "momentum" in param_group:
            print(f"    Momentum: {param_group['momentum']}")
        elif "betas" in param_group:
            print(f"    Betas: {param_group['betas']}")

    if hasattr(optimizer, "state"):
        print("  Optimizer state:")
        print(f"    Number of steps: {len(optimizer.state)}")
        if len(optimizer.state) > 0:
            first_param = next(iter(optimizer.state.values()))
            for key, value in first_param.items():
                if torch.is_tensor(value):
                    print(f"    {key}: shape {value.shape}, dtype {value.dtype}")
                else:
                    print(f"    {key}: {value}")


TASK_LOSS_WEIGHER_PREFIX = "task_loss_weighter."


INPUT_PROJECTIONS = ("nn0.0.weight", "_nn0_id.0.weight", "_nn0_reg.0.weight")


def drop_zero_hit_feature_columns(checkpoint, model):
    """Narrow the input projections of a checkpoint that has engineered hit-feature columns
    for a model whose element selection has no hits (e.g. the tracks and clusters of a general dataset).

    Hit features are zero on every row that is not a hit, so without hit rows those weight columns
    never contribute: dropping them leaves the outputs unchanged. Edits the checkpoint's model and
    optimizer state in place.
    """
    module = model.module if hasattr(model, "module") else model
    if not hasattr(module, "raw_input_dim") or module.hit_element_codes or module.input_dim != module.raw_input_dim:
        return checkpoint
    state = checkpoint["model_state_dict"]
    names = [name for name, _ in module.named_parameters()]
    optimizer_state = (checkpoint.get("optimizer_state_dict") or {}).get("state", {})
    for key in INPUT_PROJECTIONS:
        if key not in state or key not in names or state[key].ndim != 2 or state[key].shape[1] <= module.input_dim:
            continue
        weight = state[key]
        logging.warning(f"{key}: dropping {weight.shape[1] - module.input_dim} hit-feature input columns, which are zero without hit elements")
        state[key] = weight[:, : module.input_dim].contiguous()
        index = names.index(key)
        for name, value in optimizer_state.get(index, {}).items():
            if torch.is_tensor(value) and value.shape == weight.shape:
                optimizer_state[index][name] = value[:, : module.input_dim].contiguous()
    return checkpoint


def load_model_weights(checkpoint, model, strict=True, *, load_task_weights=True):
    module = model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model
    drop_zero_hit_feature_columns(checkpoint, module)
    state = checkpoint["model_state_dict"]
    if not load_task_weights:
        # Fine-tuning and inference load the network independently of the
        # saved training objective. Preserve any fresh FAMO buffers.
        state = {key: value for key, value in state.items() if not key.startswith(TASK_LOSS_WEIGHER_PREFIX)}
        state.update((key, value) for key, value in module.state_dict().items() if key.startswith(TASK_LOSS_WEIGHER_PREFIX))
    msg = module.load_state_dict(state, strict=strict)

    if len(msg.missing_keys) > 0:
        logging.warning(f"Missing keys in model state dict: {msg.missing_keys}")
    if len(msg.unexpected_keys) > 0:
        logging.warning(f"Unexpected keys in model state dict: {msg.unexpected_keys}")

    return model


def load_checkpoint(checkpoint, model, optimizer, strict=True, start_step=0):
    logging.info(f"Loading checkpoint with strict={strict}")
    model = load_model_weights(checkpoint, model, strict)

    if strict:
        print_optimizer_stats(optimizer, "Before loading optimizer state")
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        logging.info("Loaded optimizer state")
        print_optimizer_stats(optimizer, "After loading optimizer state")
    else:
        logging.info("Skipping optimizer state loading because strict=False")

    if "rng_state" in checkpoint["extra_state"]:
        torch.set_rng_state(checkpoint["extra_state"]["rng_state"].cpu())
        logging.info("Loaded RNG state")

    return model, optimizer


def save_checkpoint(checkpoint_path, model, optimizer=None, extra_state=None):
    if extra_state is None:
        extra_state = {}
    extra_state["rng_state"] = torch.get_rng_state()
    checkpoint_path = Path(checkpoint_path)
    # Publish the checkpoint only once serialization has finished.
    with TemporaryDirectory(dir=checkpoint_path.parent, prefix=".checkpoint-") as temporary_dir:
        temporary_path = Path(temporary_dir) / checkpoint_path.name
        torch.save(
            {
                "model_state_dict": get_model_state_dict(model),
                "optimizer_state_dict": optimizer.state_dict() if optimizer else None,
                "extra_state": extra_state,
            },
            temporary_path,
        )
        os.replace(temporary_path, checkpoint_path)


def load_lr_schedule(lr_schedule, checkpoint):
    """Loads the lr_schedule's state dict from checkpoint.

    The state dict already holds last_epoch (the number of scheduler steps taken), so the resumed
    schedule continues exactly where the saved one stopped."""
    if "lr_schedule_state_dict" in checkpoint["extra_state"].keys():
        lr_schedule.load_state_dict(checkpoint["extra_state"]["lr_schedule_state_dict"])
    else:
        raise KeyError("Couldn't find LR schedule state dict in checkpoint. extra_state contains: {}".format(checkpoint["extra_state"].keys()))


WSD_DECAY_SHAPES = {
    WSDDecayShape.LINEAR: lambda progress: 1.0 - progress,
    WSDDecayShape.SQRT: lambda progress: 1.0 - math.sqrt(progress),
    WSDDecayShape.COSINE: lambda progress: 0.5 * (1.0 + math.cos(math.pi * progress)),
}


def wsd_lr_factor(step: int, num_steps: int, wsd: WSDScheduleConfig) -> float:
    """Multiplier of the peak LR for training step `step` (1, ..., num_steps) of the warmup-stable-decay schedule."""
    decay_steps = wsd.num_decay_steps(num_steps)
    decay_start = num_steps - decay_steps
    if step <= wsd.warmup_steps:
        return step / wsd.warmup_steps
    if step <= decay_start:
        return 1.0
    # 1 on the last step; clipped because the scheduler is stepped once more after it
    progress = min(1.0, (step - decay_start) / decay_steps)
    return wsd.min_lr_ratio + (1.0 - wsd.min_lr_ratio) * WSD_DECAY_SHAPES[wsd.decay_shape](progress)


def get_lr_schedule(config: MLPFConfig, opt, num_steps, last_batch=-1):
    if config.lr_schedule == LRSchedule.CONSTANT:
        lr_schedule = ConstantLR(opt, factor=1.0, total_iters=num_steps)
    elif config.lr_schedule == LRSchedule.ONECYCLE:
        lr_schedule = OneCycleLR(
            opt,
            max_lr=config.lr,
            total_steps=num_steps,
            last_epoch=last_batch,
            pct_start=config.lr_schedule_config.get("onecycle", {}).get("pct_start") or 0.3,
        )
    elif config.lr_schedule == LRSchedule.COSINEDECAY:
        lr_schedule = CosineAnnealingLR(opt, T_max=num_steps, last_epoch=last_batch, eta_min=config.lr * 0.1)
    elif config.lr_schedule == LRSchedule.WSD:
        wsd = WSDScheduleConfig(**config.lr_schedule_config.get("wsd", {}))
        # LambdaLR passes the number of steps taken so far, one less than the step the LR is for. It does not save the
        # lambda in its state dict, so a resumed run follows the schedule of its own config.
        lr_schedule = LambdaLR(opt, lambda steps_taken: wsd_lr_factor(steps_taken + 1, num_steps, wsd), last_epoch=last_batch)
    elif config.lr_schedule == LRSchedule.REDUCE_LR_ON_PLATEAU:
        lr_schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt,
            mode=config.lr_schedule_config.get("reduce_lr_on_plateau", {}).get("mode", "min"),
            factor=config.lr_schedule_config.get("reduce_lr_on_plateau", {}).get("factor", 0.1),
            patience=config.lr_schedule_config.get("reduce_lr_on_plateau", {}).get("patience", 10),
            threshold=config.lr_schedule_config.get("reduce_lr_on_plateau", {}).get("threshold", 1e-4),
            threshold_mode=config.lr_schedule_config.get("reduce_lr_on_plateau", {}).get("threshold_mode", "rel"),
            cooldown=config.lr_schedule_config.get("reduce_lr_on_plateau", {}).get("cooldown", 0),
            min_lr=config.lr_schedule_config.get("reduce_lr_on_plateau", {}).get("min_lr", 0),
            eps=config.lr_schedule_config.get("reduce_lr_on_plateau", {}).get("eps", 1e-8),
        )
    else:
        raise ValueError(f"Supported values for lr_schedule are {list(LRSchedule)}")
    return lr_schedule


def count_parameters(model):
    import pandas as pd

    column_names = ["Modules", "Trainable parameters", "Non-trainable parameters"]
    table = pd.DataFrame(columns=column_names)
    trainable_params = 0
    nontrainable_params = 0
    for ii, (name, parameter) in enumerate(model.named_parameters()):
        params = parameter.numel()
        if not parameter.requires_grad:
            table = pd.concat(
                [
                    table,
                    pd.DataFrame({column_names[0]: name, column_names[1]: 0, column_names[2]: params}, index=[ii]),
                ]
            )
            nontrainable_params += params
        else:
            table = pd.concat(
                [
                    table,
                    pd.DataFrame({column_names[0]: name, column_names[1]: params, column_names[2]: 0}, index=[ii]),
                ]
            )
            trainable_params += params
    return trainable_params, nontrainable_params, table
