"""Track/cluster models on the general (*_full) datasets.

With full_elements=[track, cluster] a hit-dataset set model (e.g. cld_hits) trains the same input
encoder and backbone as a model of the *_pf datasets: no engineered hit features, which are zero
without hit rows. Key tests: the encoder and backbone match the *_pf model, a set training step runs,
hit features without hit inputs are an error, hit selections keep their features, and checkpoints with the zero hit-feature input columns load
exactly, with their optimizer state.
"""

import pytest
import torch

from mlpf.conf import MLPFConfig
from mlpf.model.mlpf import MLPF
from mlpf.model.PFDataset import PFBatch
from mlpf.model.training import model_step
from mlpf.model.utils import INPUT_PROJECTIONS, load_checkpoint
from mlpf.optimizers import get_optimizer
from tests.test_set_prediction import REGRESSION_WEIGHTS, make_target_tensor

MODEL = {"type": "attention", "input_encoding": "split", "attention": {"num_convs": 1, "num_heads": 2, "head_dim": 8, "attention_type": "simple"}}


def has_hits(elements):
    return any(kind.startswith("hit_") for kind in elements)


def config(dataset, sample, elements=("track", "cluster"), output_mode="set", **model):
    return MLPFConfig.model_validate(
        {
            "dataset": dataset,
            "data_dir": "/tmp",
            "full_elements": list(elements),
            "model": {**MODEL, "output_mode": output_mode, "hit_feature_engineering": {"enabled": has_hits(elements)}, **model},
            "conv_type": "attention",
            "test_dataset": {sample: {"version": "1.0.0", "splits": ["1"]}},
        }
    )


def encoder_and_backbone(model):
    return {name: tuple(value.shape) for name, value in model.state_dict().items() if name.startswith(("nn0.", "conv_"))}


def test_full_track_cluster_set_model_has_the_pf_encoder_and_backbone():
    pf = MLPF(config("cld", "cld_edm_ttbar_pf", output_mode="elementwise"))
    full_config = config("cld_hits", "cld_edm_ttbar_full")
    full = MLPF(full_config)
    assert full_config.input_dim == pf.raw_input_dim == 19
    assert isinstance(full.feature_engineering, torch.nn.Identity)
    assert full.input_dim == full.raw_input_dim == 19
    assert encoder_and_backbone(full) and encoder_and_backbone(full) == encoder_and_backbone(pf)

    X = torch.rand(1, 10, 19) + 0.1
    X[..., 0] = torch.tensor([1.0, 2.0] * 5)
    torch.testing.assert_close(full._engineer_input_features(X, X[..., 0] != 0), X)
    loss, _, _, _, _, _ = model_step(PFBatch(X=X, ytarget_set=make_target_tensor(num_targets=2)), full, None, REGRESSION_WEIGHTS)
    loss.backward()
    assert torch.isfinite(loss) and full.nn0[0].weight.grad is not None


@pytest.mark.parametrize("elements", [("track", "cluster"), ("cluster",)])
def test_hit_features_without_hits_are_rejected(elements):
    with pytest.raises(
        ValueError, match="has no hits, so the engineered hit features would be all zeros: set model.hit_feature_engineering.enabled false"
    ):
        config("cld_hits", "cld_edm_ttbar_full", elements=elements, hit_feature_engineering={"enabled": True})


def test_hit_selections_keep_their_engineered_features():
    model = MLPF(config("cld_hits", "cld_edm_ttbar_full", elements=("track", "hit_calo")))
    assert model.input_dim > model.raw_input_dim == 16


def test_checkpoints_with_zero_hit_feature_columns_load_exactly():
    model = MLPF(config("cld_hits", "cld_edm_ttbar_full"))
    optimizer = get_optimizer(model, config("cld_hits", "cld_edm_ttbar_full"))
    X = torch.rand(1, 10, 19) + 0.1
    X[..., 0] = torch.tensor([1.0, 2.0] * 5)
    loss, _, _, _, _, _ = model_step(PFBatch(X=X, ytarget_set=make_target_tensor(num_targets=2)), model, None, REGRESSION_WEIGHTS)
    loss.backward()
    optimizer.step()

    # A checkpoint of the same model with 86 extra input columns, which only ever multiplied zeros.
    names = [name for name, _ in model.named_parameters()]
    checkpoint = {
        "model_state_dict": {k: v.clone() for k, v in model.state_dict().items()},
        "optimizer_state_dict": optimizer.state_dict(),
        "extra_state": {},
    }
    weight = checkpoint["model_state_dict"]["nn0.0.weight"]
    checkpoint["model_state_dict"]["nn0.0.weight"] = torch.cat([weight, torch.randn(weight.shape[0], 86)], dim=1)
    state = checkpoint["optimizer_state_dict"]["state"][names.index("nn0.0.weight")]
    for key in ("exp_avg", "exp_avg_sq"):
        state[key] = torch.cat([state[key], torch.rand(weight.shape[0], 86)], dim=1)

    reference = model(X, X[..., 0] != 0)
    saved = config("cld_hits", "cld_edm_ttbar_full").model_dump(mode="json")
    saved["model"]["hit_feature_engineering"]["enabled"] = True
    restored = MLPFConfig.from_saved(saved)
    assert not restored.model.hit_feature_engineering.enabled
    loaded = MLPF(restored)
    loaded_optimizer = get_optimizer(loaded, restored)
    load_checkpoint(checkpoint, loaded, loaded_optimizer)
    for expected, value in zip(reference, loaded(X, X[..., 0] != 0)):
        torch.testing.assert_close(value, expected)
    assert "nn0.0.weight" in INPUT_PROJECTIONS
    assert loaded_optimizer.state[loaded.nn0[0].weight]["exp_avg"].shape == weight.shape
