"""Input normalization and feature bag on the tracks and clusters of the general (*_full) datasets.

With full_elements=[track, cluster] a general dataset reads in the X_FEATURES layout of its source's
track/cluster datasets, normalized with its own <source>_full_<version> statistics. Key tests: the
layouts match, the set model validates and trains a step with both layers, the statistics are those
of <source>_full at the source id, and hits, other element orders and mixed *_pf/*_full samples are
rejected.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from mlpf import conf
from mlpf.conf import ELEMENT_TYPES, SOURCE_IDS, TRACK_CLUSTER_SOURCES, MLPFConfig, column_names, column_transform, load_stats, stats_path
from mlpf.heptfds.full_utils.utils import x_features
from mlpf.data.full_targets import LABEL_FEATURES
from mlpf.model.feature_bag import FEATURE_VOCABULARY
from mlpf.model.full_view import materialize_full_example
from mlpf.model.input_normalization import InputNormalization
from mlpf.model.mlpf import MLPF
from mlpf.model.PFDataset import PFBatch
from scripts import compute_input_normalization_stats as stats_script
from tests.test_set_prediction import REGRESSION_WEIGHTS, make_target_tensor

TRACK, CLUSTER = 1, 2
FULL_SOURCES = ("cld", "clic", "idea", "ild", "maia", "colliderml")


def write_stats(dataset, version, offset):
    """Statistics with mean = column + offset and std = 2."""
    stats = {}
    for elemtype, name in ELEMENT_TYPES.items():
        names = column_names(dataset, elemtype)
        stats[name] = [
            {"column": column, "name": names[column], **column_transform(names[column]), "mean": column + offset, "std": 2.0}
            for column in range(1, len(names))
        ]
    stats_path(dataset, version).write_text(yaml.safe_dump(stats))


@pytest.fixture
def synthetic_stats(tmp_path, monkeypatch):
    monkeypatch.setattr(conf, "STATS_DIR", tmp_path)
    write_stats("cld", "1.0.0", 100.0)
    write_stats("cld_full", "1.0.0", 0.0)
    write_stats("clic_full", "1.0.0", 0.0)


def full_config(samples, elements=("track", "cluster"), feature_bag=True):
    return MLPFConfig.model_validate(
        {
            "dataset": "cld_hits",
            "data_dir": "/tmp",
            "full_elements": list(elements),
            "model": {
                "type": "attention",
                "output_mode": "set",
                "input_encoding": "split",
                "input_normalization": True,
                "feature_bag": feature_bag,
                "hit_feature_engineering": {"enabled": any(kind.startswith("hit_") for kind in elements)},
                "attention": {"num_convs": 1, "num_heads": 2, "head_dim": 8, "attention_type": "simple"},
                "set_decoder": {"num_slots": 4, "num_layers": 1, "num_heads": 2},
            },
            "conv_type": "attention",
            "test_dataset": {name: {"version": "1.0.0", "splits": ["1"]} for name in samples},
        }
    )


@pytest.mark.parametrize("source", FULL_SOURCES)
def test_full_tracks_and_clusters_have_the_track_cluster_layout(source):
    assert source in TRACK_CLUSTER_SOURCES
    features = x_features(source)
    for elemtype, kind in ((TRACK, "track"), (CLUSTER, "cluster")):
        names = column_names(f"{source}_full", elemtype)
        assert names == column_names(source, elemtype)
        # Columns past a kind's own width are the zero padding of the wider kind.
        assert names[1 : len(features[kind])] == features[kind][1:]
        assert set(names[len(features[kind]) :]) <= {"Null"}


def test_set_model_with_feature_bag_and_normalization_on_full_tracks_and_clusters(synthetic_stats):
    config = full_config(["cld_edm_ttbar_full", "clic_edm_qq_full"])
    assert config.dataset_versions() == {"cld": "1.0.0", "clic": "1.0.0"}
    assert config.normalization_versions() == {"cld_full": "1.0.0", "clic_full": "1.0.0"}
    assert config.input_dim == 19 and config.elemtypes_nonzero == [1, 2]
    model = MLPF(config)
    assert model.nn0[0].in_features == len(FEATURE_VOCABULARY)

    X = torch.rand(2, 10, config.input_dim) + 0.1
    X[..., 0] = torch.tensor([1.0, 2.0] * 5)
    source_id = torch.tensor([SOURCE_IDS["cld"], SOURCE_IDS["clic"]])
    batch = PFBatch(X=X, ytarget_set=make_target_tensor(batch_size=2, num_targets=2))
    batch.source_id = source_id
    from mlpf.model.training import model_step

    loss, _, _, _, _, _ = model_step(batch, model, None, REGRESSION_WEIGHTS)
    loss.backward()
    assert torch.isfinite(loss)
    assert model.nn0[0].weight.grad is not None


def test_full_samples_use_their_own_statistics_at_the_source_id(synthetic_stats):
    # cld_full has mean = column and std 2; cld (the *_pf statistics) is shifted by 100.
    X = torch.zeros(1, 1, 19)
    X[..., 0] = CLUSTER
    X[..., 2] = 2.0 + 4.0  # eta, linear
    normalization = InputNormalization(19, {"cld_full": "1.0.0"})
    assert normalization(X, torch.tensor([SOURCE_IDS["cld"]]))[0, 0, 2].item() == pytest.approx(2.0)


def test_hits_other_element_orders_and_mixed_views_are_rejected(synthetic_stats):
    for elements in (["hit_tracker", "hit_calo"], ["track", "cluster", "hit_calo"], ["cluster", "track"], ["track"]):
        with pytest.raises(ValueError, match=r"input_normalization supports track/cluster samples .*full_elements=\['track', 'cluster'\]"):
            full_config(["cld_edm_ttbar_full"], elements, feature_bag=False)
        with pytest.raises(ValueError, match=r"feature_bag supports track/cluster samples .*full_elements=\['track', 'cluster'\]"):
            full_config(["cld_edm_ttbar_full"], elements)
    with pytest.raises(ValueError, match="either the \\*_pf or the \\*_full datasets"):
        full_config(["cld_edm_ttbar_full", "cld_edm_ttbar_pf"]).normalization_versions()


def test_full_samples_need_full_statistics(synthetic_stats):
    with pytest.raises(ValueError, match="No input normalization statistics .*idea_full_1.0.0.yaml"):
        full_config(["idea_edm_ttbar_full"])


class FakeFullBuilder:
    """TFDS builder of in-memory general-dataset train events."""

    def __init__(self, name, events):
        self.events = events
        features = {f"X_{kind}": SimpleNamespace(shape=(None, len(x_features("cld")[kind]))) for kind in stats_script.FULL_ELEMENTS}
        self.info = SimpleNamespace(full_name=name, splits={"train": SimpleNamespace(num_examples=len(events))}, features=features)

    def as_data_source(self, split):
        return self.events


def full_event(rng):
    features = x_features("cld")
    event = {"ytarget_particles": np.zeros((0, len(conf.Y_FEATURES)), dtype=np.float32)}
    for kind, code, n in (("track", 1, 3), ("cluster", 2, 4), ("hit_tracker", 3, 6), ("hit_calo", 4, 5)):
        x = rng.exponential(1.0, (n, len(features[kind]))).astype(np.float32)
        x[:, 0] = code
        event[f"X_{kind}"], event[f"ylabel_{kind}"] = x, np.zeros((n, len(LABEL_FEATURES)), dtype=np.float32)
    return event


def test_statistics_script_reads_full_tracks_and_clusters_as_training_does(tmp_path, monkeypatch):
    for sample in ("ttbar", "qq"):
        (tmp_path / f"cld_edm_{sample}_full" / "1" / "1.0.0").mkdir(parents=True)
    monkeypatch.setattr(stats_script.tfds, "builder", lambda name, data_dir: name)
    assert stats_script.open_builds("cld_full", "1.0.0", tmp_path) == ["cld_edm_qq_full/1:1.0.0", "cld_edm_ttbar_full/1:1.0.0"]
    assert stats_script.open_builds("cld_full", "1.0.0", tmp_path, ["edm_ttbar"]) == ["cld_edm_ttbar_full/1:1.0.0"]

    rng = np.random.default_rng(0)
    events = [full_event(rng) for _ in range(3)]
    monkeypatch.setattr(conf, "STATS_DIR", tmp_path)
    monkeypatch.setattr(
        stats_script, "open_builds", lambda dataset, version, data_dir, samples: [FakeFullBuilder("cld_edm_ttbar_full/1/1.0.0", events)]
    )
    for step in (stats_script.map_shard, stats_script.reduce_shards):
        step(SimpleNamespace(dataset="cld_full", version="1.0.0", data_dir=None, samples=None, work_dir=tmp_path / "work", shard=0, num_shards=1))

    stats = load_stats("cld_full", "1.0.0")
    X = np.concatenate([materialize_full_example(event, ["track", "cluster"])["X"] for event in events]).astype(np.float64)
    assert len(stats["track"]) == len(stats["cluster"]) == X.shape[1] - 1
    for elemtype, name in ELEMENT_TYPES.items():
        for column in stats[name]:
            raw = X[X[:, 0] == elemtype, column["column"]]
            values = conf.transform_values(raw, column)
            assert column["mean"] == pytest.approx(0.0 if column["sparse"] else values.mean(), abs=1e-6)

    # The hit sections hold the same quantities for the hit columns, under the names of the hit layout.
    written = yaml.safe_load(stats_path("cld_full", "1.0.0").read_text())
    hit_names = x_features("cld")["hit_calo"]
    for kind in ("hit_tracker", "hit_calo"):
        # As training reads the hits, with the azimuth of the hit position.
        hits = np.concatenate([materialize_full_example(event, [kind], source="cld")["X"] for event in events]).astype(np.float64)
        assert [column["name"] for column in written[kind]] == hit_names[1:]
        for column in written[kind]:
            values = hits[:, column["column"]]
            assert column["min"] == pytest.approx(values.min()) and column["max"] == pytest.approx(values.max())
            if column["name"] in conf.HIT_CATEGORICAL_COLUMNS:
                # Integer codes are listed with their range only.
                assert column["categorical"] and "mean" not in column and "std" not in column
                continue
            scale = conf.HIT_LOG1P_SCALES.get(kind, {}).get(column["name"], conf.LOG1P_SCALES.get(column["name"]))
            assert column["log1p_scale"] == scale
            values = np.log1p(values / scale) if scale else values
            assert column["mean"] == pytest.approx(values.mean(), rel=1e-6)
            assert column["std"] == pytest.approx(values.std(), rel=1e-6)
        assert {column["name"] for column in written[kind] if column.get("categorical")} == set(conf.HIT_CATEGORICAL_COLUMNS)
    # Tracker deposits have their own scale; calorimeter deposits keep the common one.
    energy = {kind: next(column for column in written[kind] if column["name"] == "energy")["log1p_scale"] for kind in ("hit_tracker", "hit_calo")}
    assert energy["hit_tracker"] != energy["hit_calo"] == conf.LOG1P_SCALES["energy"]
