"""
Spec: Validates the input normalization (mlpf/model/input_normalization.py), which
standardizes each track/cluster input column with the statistics of its dataset version,
after the clip and transform its statistics record (log1p, signed log1p, arcsinh or none), and its
statistics script (scripts/compute_input_normalization_stats.py). Key tests: the transformed quantities are
input column names with one transform each, committed statistics match the current column names, statistics
keep the transform they record when the default changes, renamed columns and double transforms are refused,
a column is standardized with its own dataset's statistics, signed columns are compressed symmetrically,
sparse columns are scaled by the RMS of their nonzero values and keep 0 at 0, constant columns are zeroed while the element type and padding rows
are kept, the configuration takes one version with statistics per track/cluster dataset, a
normalized MLPF runs on a batch mixing datasets, and the shards of the script reduce to the
statistics of all train events, with the clipped and non-finite values counted.
"""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from mlpf import conf
from mlpf.conf import ELEMENT_TYPES, LOG1P_SCALES, SOURCE_IDS, MLPFConfig, column_names, column_transform, load_stats, stats_path
from mlpf.model.input_normalization import InputNormalization
from mlpf.model.mlpf import MLPF
from scripts import compute_input_normalization_stats as stats_script

VERSIONS = {"cld": "3.2.1", "clic": "3.2.1", "colliderml": "1.1.0", "idea": "0.1.0"}
TRACK, CLUSTER = 1, 2


@pytest.fixture
def synthetic_stats(tmp_path, monkeypatch):
    """Statistics of VERSIONS with mean = column + source id and std = 2, except a constant track column 15."""
    monkeypatch.setattr(conf, "STATS_DIR", tmp_path)
    for dataset, version in VERSIONS.items():
        stats = {}
        for elemtype, name in ELEMENT_TYPES.items():
            names = column_names(dataset, elemtype)
            stats[name] = [
                {
                    "column": column,
                    "name": names[column],
                    **column_transform(names[column]),
                    "mean": column + SOURCE_IDS[dataset],
                    "std": 0.0 if (elemtype, column) == (TRACK, 15) else 2.0,
                }
                for column in range(1, 17)
            ]
        stats_path(dataset, version).write_text(yaml.safe_dump(stats))


def test_transforms_are_given_for_input_column_names_and_one_per_column():
    names = {name for dataset in conf.X_FEATURES for elemtype in ELEMENT_TYPES for name in column_names(dataset, elemtype)}
    tables = (set(LOG1P_SCALES), set(conf.SIGNED_LOG1P_SCALES), set(conf.ARCSINH_COLUMNS))
    assert set().union(*tables, conf.SPARSE_COLUMNS, conf.CLIP_BOUNDS) <= names
    assert sum(len(table) for table in tables) == len(set().union(*tables))
    for name in names:
        assert conf.recorded_transform({"name": name, **conf.written_transform(column_transform(name))}) == column_transform(name)


@pytest.mark.parametrize("path", sorted(conf.STATS_DIR.glob("*.yaml")), ids=lambda path: path.stem)
def test_committed_statistics_match_the_column_names_and_transforms(path):
    stats = load_stats(*path.stem.rsplit("_", 1))
    for name in ELEMENT_TYPES.values():
        assert [column["column"] for column in stats[name]] == list(range(1, len(stats[name]) + 1))


def column_with(dataset, elemtype, key):
    """A column of the dataset whose default transform sets the key, and that transform."""
    for column, name in enumerate(column_names(dataset, elemtype)):
        if column and column_transform(name)[key]:
            return column, column_transform(name)
    raise AssertionError(f"No {dataset} column with a default {key}")


def test_statistics_of_renamed_columns_are_refused(synthetic_stats):
    path = stats_path("cld", "3.2.1")
    stats = yaml.safe_load(path.read_text())
    stats["cluster"][4]["name"] = "renamed"
    path.write_text(yaml.safe_dump(stats))
    with pytest.raises(ValueError, match=f"cluster column 5 as 'renamed', not '{column_names('cld', CLUSTER)[5]}'"):
        load_stats("cld", "3.2.1")


def test_statistics_recording_two_transforms_of_a_column_are_refused(synthetic_stats):
    path = stats_path("cld", "3.2.1")
    stats = yaml.safe_load(path.read_text())
    stats["cluster"][4].update(log1p_scale=1.0, arcsinh=True)
    path.write_text(yaml.safe_dump(stats))
    with pytest.raises(ValueError, match="more than one of log1p, signed log1p and arcsinh"):
        load_stats("cld", "3.2.1")


def test_statistics_keep_the_transform_they_record_when_the_default_changes(synthetic_stats):
    # Statistics written before a transform existed do not list it: the model applies what they record.
    column, default = column_with("cld", TRACK, "signed_log1p_scale")
    path = stats_path("cld", "3.2.1")
    stats = yaml.safe_load(path.read_text())
    entry = stats["track"][column - 1]
    del entry["signed_log1p_scale"]
    entry["clip"] = [-3.0, 3.0]
    path.write_text(yaml.safe_dump(stats))
    assert load_stats("cld", "3.2.1")["track"][column - 1]["signed_log1p_scale"] is None

    X = torch.zeros(1, 2, 17)
    X[..., 0] = TRACK
    X[0, :, column] = torch.tensor([1.0e8, -1.0])
    out = InputNormalization(17, VERSIONS)(X, torch.tensor([SOURCE_IDS["cld"]]))[0, :, column]
    assert out.tolist() == pytest.approx([(3.0 - entry["mean"]) / entry["std"], (-1.0 - entry["mean"]) / entry["std"]])


def test_statistics_that_are_not_finite_are_refused(synthetic_stats):
    path = stats_path("cld", "3.2.1")
    stats = yaml.safe_load(path.read_text())
    stats["track"][5]["mean"] = float("nan")
    path.write_text(yaml.safe_dump(stats))
    with pytest.raises(ValueError, match="track column 6 mean or std that is not finite"):
        load_stats("cld", "3.2.1")


@pytest.mark.parametrize("dataset", VERSIONS)
def test_columns_are_standardized_with_their_dataset_statistics(synthetic_stats, dataset):
    # Cluster column 2 (eta) is linear and column 5 (energy) log1p(x / 0.01) in every dataset.
    shift = SOURCE_IDS[dataset]
    X = torch.zeros(1, 1, 17)
    X[..., 0] = CLUSTER
    X[..., 2] = 2 + shift + 4.0
    X[..., 5] = 0.01 * math.expm1(5 + shift - 2.0)
    out = InputNormalization(17, VERSIONS)(X, torch.tensor([shift]))[0, 0]
    assert out[2].item() == pytest.approx(2.0, abs=1e-4)
    assert out[5].item() == pytest.approx(-1.0, abs=1e-4)


@pytest.mark.parametrize("key", ["signed_log1p_scale", "arcsinh"])
def test_signed_columns_are_compressed_symmetrically_before_standardization(synthetic_stats, key):
    column, transform = column_with("cld", TRACK, key)
    stats = load_stats("cld", "3.2.1")["track"][column - 1]
    raw = np.array([0.0, 1.0e-3, -1.0e-3, 50.0, -50.0])
    scale = transform["signed_log1p_scale"]
    transformed = np.sign(raw) * np.log1p(np.abs(raw) / scale) if key == "signed_log1p_scale" else np.arcsinh(raw)
    assert np.allclose(transformed, -transformed[[0, 2, 1, 4, 3]])

    X = torch.zeros(1, len(raw), 17)
    X[..., 0] = TRACK
    X[0, :, column] = torch.as_tensor(raw, dtype=torch.float32)
    out = InputNormalization(17, VERSIONS)(X, torch.tensor([SOURCE_IDS["cld"]]))[0, :, column]
    assert out.tolist() == pytest.approx(((transformed - stats["mean"]) / stats["std"]).tolist(), abs=1e-5)


def test_constant_columns_are_zeroed_and_element_type_and_padding_kept(synthetic_stats):
    X = torch.rand(2, 4, 17) * 10.0
    X[..., 0] = torch.tensor([[1.0, 2.0, 0.0, 0.0], [2.0, 1.0, 1.0, 0.0]])
    X[X[..., 0] == 0] = 0.0
    out = InputNormalization(17, VERSIONS)(X, torch.tensor([SOURCE_IDS["cld"], SOURCE_IDS["idea"]]))
    assert torch.equal(out[..., 0], X[..., 0])
    assert torch.equal(out[X[..., 0] == 0], X[X[..., 0] == 0])
    assert torch.all(out[X[..., 0] == TRACK][:, 15] == 0)


def make_config(samples):
    return MLPFConfig.model_validate(
        {
            "dataset": "cld",
            "data_dir": "/tmp",
            "input_dim": 17,
            "model": {
                "type": "attention",
                "input_normalization": True,
                "attention": {"num_convs": 1, "num_heads": 2, "head_dim": 8, "attention_type": "simple"},
            },
            "conv_type": "attention",
            "test_dataset": {name: {"version": version, "splits": ["1"]} for name, version in samples.items()},
        }
    )


def test_normalized_model_runs_on_a_batch_mixing_datasets(synthetic_stats):
    config = make_config({"cld_edm_ttbar_pf": "3.2.1", "clic_edm_qq_pf": "3.2.1", "idea_edm_qq_pf": "0.1.0"})
    assert config.dataset_versions() == {"cld": "3.2.1", "clic": "3.2.1", "idea": "0.1.0"}
    model = MLPF(config)

    X = torch.rand(3, 16, 17) * 1000.0
    X[..., 0] = torch.randint(1, 3, (3, 16)).float()
    mask = torch.ones(3, 16, dtype=torch.bool)
    source_id = torch.tensor([SOURCE_IDS["cld"], SOURCE_IDS["clic"], SOURCE_IDS["idea"]])
    preds_binary, preds_pid, preds_momentum, _ = model(X, mask, source_id=source_id)

    assert preds_binary.shape == (3, 16, 2)
    assert torch.isfinite(preds_pid).all()
    assert torch.isfinite(preds_momentum).all()


def test_input_normalization_needs_one_version_with_statistics_per_track_cluster_dataset(synthetic_stats):
    with pytest.raises(ValueError, match="cld samples have versions"):
        make_config({"cld_edm_ttbar_pf": "3.2.1", "cld_edm_qq_pf": "3.3.0"})
    with pytest.raises(ValueError, match="No input normalization statistics"):
        make_config({"cld_edm_ttbar_pf": "0.0.0"})
    with pytest.raises(ValueError, match="supports track/cluster samples|support only model.output_mode='set'"):
        make_config({"clic_edm_ttbar_full": "1.0.0"})


class FakeBuilder:
    """TFDS builder of in-memory train events."""

    def __init__(self, name, events):
        self.events = events
        splits = {"train": SimpleNamespace(num_examples=len(events))}
        self.info = SimpleNamespace(full_name=name, splits=splits, features={"X": SimpleNamespace(shape=(None, 17))})

    def as_data_source(self, split):
        return [{"X": X} for X in self.events]


def random_events(rng):
    """Seven events of random tracks and clusters with positive features."""
    return [np.column_stack([rng.integers(1, 3, n), rng.exponential(10.0, (n, 16))]).astype(np.float32) for n in rng.integers(1, 50, 7)]


def expected_statistics(raw, column):
    """Mean and std of one column after the transform its statistics record."""
    values = np.clip(raw, *(column["clip"] or (-np.inf, np.inf)))
    if column["log1p_scale"]:
        values = np.log1p(values / column["log1p_scale"])
    elif column["signed_log1p_scale"]:
        values = np.sign(values) * np.log1p(np.abs(values) / column["signed_log1p_scale"])
    elif column["arcsinh"]:
        values = np.arcsinh(values)
    if column["sparse"]:
        # Not centred, and scaled by the RMS of the nonzero values.
        return 0.0, np.sqrt(np.square(values[raw != 0]).mean())
    return values.mean(), values.std()


def patch_builds(monkeypatch, tmp_path, events):
    monkeypatch.setattr(conf, "STATS_DIR", tmp_path)
    builders = [FakeBuilder("a/1/0.0.0", events[:3]), FakeBuilder("b/1/0.0.0", events[3:])]
    monkeypatch.setattr(stats_script, "open_builds", lambda dataset, version, data_dir, samples: builders)
    monkeypatch.setattr(stats_script, "CHUNK_EVENTS", 2)


def run_step(step, tmp_path, **shard):
    step(SimpleNamespace(dataset="cld", version="0.0.0", data_dir=None, samples=None, work_dir=tmp_path / "work", **shard))


def test_statistics_script_refuses_statistics_that_are_not_finite(tmp_path, monkeypatch):
    events = random_events(np.random.default_rng(0))
    # A NaN track pt makes the mean and std of CLD track column 1 NaN.
    events[0][np.flatnonzero(events[0][:, 0] == TRACK)[0], 1] = np.nan
    patch_builds(monkeypatch, tmp_path, events)
    run_step(stats_script.map_shard, tmp_path, shard=0, num_shards=1)
    with pytest.raises(SystemExit, match="not finite, not written:\ntrack .*'name': 'pt'.*'nonfinite': 1"):
        run_step(stats_script.reduce_shards, tmp_path)
    assert not stats_path("cld", "0.0.0").exists()


def test_statistics_script_reduces_the_shards_to_the_statistics_of_all_train_events(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    events = random_events(rng)
    transforms = {elemtype: [column_transform(name) for name in column_names("cld", elemtype)[:17]] for elemtype in ELEMENT_TYPES}
    for X in events:
        for elemtype, by_column in transforms.items():
            rows = X[:, 0] == elemtype
            for column, transform in enumerate(by_column):
                if transform["signed_log1p_scale"] or transform["arcsinh"]:
                    X[rows, column] *= rng.choice([-1.0, 1.0], rows.sum())
                elif transform["sparse"]:
                    # Mostly 0, as the muon-system columns of a cluster.
                    X[rows, column] *= rng.random(rows.sum()) < 0.3
                elif transform["clip"]:
                    X[rows, column] -= 5.0
    patch_builds(monkeypatch, tmp_path, events)

    def run(step, **shard):
        run_step(step, tmp_path, **shard)

    # Shard 1 of 3 (events 2 and 3) spans both builds.
    for shard in (0, 2):
        run(stats_script.map_shard, shard=shard, num_shards=3)
    with pytest.raises(SystemExit, match="Missing"):
        run(stats_script.reduce_shards)
    run(stats_script.map_shard, shard=1, num_shards=3)
    run(stats_script.reduce_shards)

    stats = load_stats("cld", "0.0.0")
    assert stats["events"] == len(events)
    X = np.concatenate(events).astype(np.float64)
    for elemtype, name in ELEMENT_TYPES.items():
        for column in stats[name]:
            raw = X[X[:, 0] == elemtype, column["column"]]
            bounds = column["clip"] or (-np.inf, np.inf)
            assert (column["mean"], column["std"]) == pytest.approx(expected_statistics(raw, column), abs=1e-6)
            if column["sparse"]:
                assert 0 < (raw != 0).mean() < 1 and column["nonzero_fraction"] == pytest.approx((raw != 0).mean())
                nonzero = np.log1p(raw[raw != 0] / column["log1p_scale"])
                assert (column["nonzero_mean"], column["nonzero_std"]) == pytest.approx((nonzero.mean(), nonzero.std()), abs=1e-6)
            clipped = int(((raw < bounds[0]) | (raw > bounds[1])).sum())
            assert (column["min"], column["max"], column["clipped"], column["nonfinite"]) == (raw.min(), raw.max(), clipped, 0)
    # Every kind of transform is exercised, and the values shifted below a lower bound are counted.
    columns = [column for name in ELEMENT_TYPES.values() for column in stats[name]]
    for key in ("log1p_scale", "signed_log1p_scale", "arcsinh", "sparse", "clip"):
        assert any(column[key] for column in columns), key
    assert any(column["clipped"] > 0 for column in columns)


def test_statistics_script_reads_the_selected_samples(tmp_path, monkeypatch):
    for sample in ("ttbar_nopu", "ttbar_pu200", "zee_pu200"):
        for config in ("1", "2"):
            (tmp_path / f"colliderml_{sample}_pf" / config / "1.5.0").mkdir(parents=True)
    monkeypatch.setattr(stats_script.tfds, "builder", lambda name, data_dir: name)
    selected = stats_script.open_builds("colliderml", "1.5.0", tmp_path, ["ttbar_nopu", "ttbar_pu200"])
    assert selected == [f"colliderml_{sample}_pf/{config}:1.5.0" for sample in ("ttbar_nopu", "ttbar_pu200") for config in ("1", "2")]
    assert len(stats_script.open_builds("colliderml", "1.5.0", tmp_path)) == 6
    with pytest.raises(SystemExit, match="No colliderml_ggf_nopu_pf samples of version 1.5.0"):
        stats_script.open_builds("colliderml", "1.5.0", tmp_path, ["ttbar_nopu", "ggf_nopu"])


def test_statistics_script_discovers_cms_sample_configs(tmp_path, monkeypatch):
    for sample in ("qcd", "qcd_nopu", "ttbar", "ttbar_nopu", "ztt", "ztt_nopu"):
        (tmp_path / f"cms_pf_{sample}" / "1" / "2.8.0").mkdir(parents=True)
    monkeypatch.setattr(stats_script.tfds, "builder", lambda name, data_dir: name)
    builds = stats_script.open_builds("cms", "2.8.0", tmp_path)
    assert builds == [f"cms_pf_{sample}/1:2.8.0" for sample in ("qcd", "qcd_nopu", "ttbar", "ttbar_nopu", "ztt", "ztt_nopu")]
    assert stats_script.open_builds("cms", "2.8.0", tmp_path, ["ttbar_nopu"]) == ["cms_pf_ttbar_nopu/1:2.8.0"]


def test_cms_statistics_combine_all_calo_element_types(tmp_path, monkeypatch):
    monkeypatch.setattr(conf, "STATS_DIR", tmp_path)
    track = np.zeros((1, len(conf.X_FEATURES["cms"])), dtype=np.float32)
    ps1 = track.copy()
    hfhad = track.copy()
    track[0, :2] = [1, 1]
    ps1[0, :2] = [2, 2]
    hfhad[0, :2] = [9, 8]
    builder = FakeBuilder("cms_pf_qcd/1/2.8.0", [np.concatenate([track, ps1]), hfhad])
    builder.info.features["X"].shape = (None, len(conf.X_FEATURES["cms"]))
    monkeypatch.setattr(stats_script, "open_builds", lambda *args: [builder])
    args = SimpleNamespace(dataset="cms", version="2.8.0", data_dir=None, samples=None, work_dir=tmp_path / "work", shard=0, num_shards=1)
    stats_script.map_shard(args)
    stats_script.reduce_shards(args)
    stats = load_stats("cms", "2.8.0")
    pt = stats["cluster"][0]
    values = np.log1p(np.array([2.0, 8.0]) / 0.01)
    assert (pt["mean"], pt["std"]) == pytest.approx((values.mean(), values.std()))
