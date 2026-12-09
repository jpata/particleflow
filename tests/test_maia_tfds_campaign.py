import awkward as ak
import numpy as np
import pytest
import tensorflow_datasets as tfds

from mlpf.heptfds.full_utils.utils import x_features
from scripts import build_maia_tfds as campaign


def test_packed_tf_example_matches_stock_serializer(tmp_path):
    features = campaign.MaiaEdmTtbarPf(config="1", data_dir=str(tmp_path)).info.features
    encoded = features.encode_example(
        {
            "X": np.ones((5, 19), dtype=np.float32),
            "ytarget": np.zeros((5, 14), dtype=np.float32),
            "ycand": np.ones((5, 14), dtype=np.float32),
            "genmet": np.float32(0.5),
            "genjets": np.empty((0, 4), dtype=np.float32),
            "targetjets": np.array([[1.0, -0.5, 0.25, 2.0]], dtype=np.float32),
        }
    )
    stock = tfds.core.ExampleSerializer(features.get_serialized_info()).serialize_example(encoded)
    parse = campaign.tf_example_pb2.Example.FromString
    assert parse(stock) == parse(campaign.serialize_encoded(encoded))


def test_plan_uses_all_shards_once_with_disjoint_configs(tmp_path):
    for name in reversed(campaign.SOURCE_NAMES):
        (tmp_path / name).touch()
    plan = campaign.plan_shards(tmp_path)
    train = [path.name for splits in plan.values() for path in splits["train"]]
    test = [path.name for splits in plan.values() for path in splits["test"]]
    assert tuple(plan) == ("1", "2", "3", "4", "5")
    assert len(set(train + test)) == 50
    assert tuple(train + test) == campaign.SOURCE_NAMES
    for splits in plan.values():
        assert len(splits["train"]) == 8
        assert len(splits["test"]) == 2
    (tmp_path / test[0]).unlink()
    with pytest.raises(ValueError, match=test[0]):
        campaign.plan_shards(tmp_path)


def test_paired_config_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(campaign, "ROWS_PER_FILE", 2)
    monkeypatch.setattr(campaign, "SHARD_BYTES", 1)
    widths = x_features("maia")
    event = {f"X_{kind}": [[0.0] * len(features)] for kind, features in widths.items()}
    event.update({f"ylabel_{kind}": [[0.0] * 7] for kind in widths})
    for kind in ("track", "cluster"):
        event[f"ytarget_{kind}"] = [[0.0] * 14]
        event[f"ycand_{kind}"] = [[0.0] * 14]
    event.update(
        genmet=1.0,
        genjet=[[10.0, 0.0, 0.0, 10.0]],
        targetjet=[],
        targetjet_full=[],
        target_particles=[],
        target_instances=[],
        target_energy_accounting=[0.0] * 4,
    )
    train, test = tmp_path / "train.parquet", tmp_path / "test.parquet"
    ak.to_parquet(ak.Array([event, dict(event, genmet=2.0)]), train)
    ak.to_parquet(ak.Array([dict(event, genmet=3.0), dict(event, genmet=4.0)]), test)
    splits = {"train": [train], "test": [test]}
    manifest = campaign.build_config("1", splits, tmp_path)
    assert manifest["files"] == {"train": ["train.parquet"], "test": ["test.parquet"]}
    assert manifest["events"] == {"train": 2, "test": 2}
    for path in ("maia_edm_ttbar_pf/1/1.3.0", "maia_edm_ttbar_full/1/1.0.0"):
        builder = tfds.builder_from_directory(str(tmp_path / path))
        assert builder.info.splits["train"].shard_lengths == [1, 1]
        assert builder.info.splits["test"].shard_lengths == [1, 1]
    assert campaign.build_config("1", splits, tmp_path) == manifest
    with pytest.raises(ValueError, match="different source files"):
        campaign.build_config("1", {"train": [test], "test": [train]}, tmp_path)
