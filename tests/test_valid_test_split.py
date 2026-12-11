"""
Spec: Tests 'valid_test_split', which splits the held-out TFDS split of every configuration by event index (even
events validate, odd events test). Checks that 'PFDataset' applies it before 'num_samples' truncation, that the
validation loaders and 'run_test' select disjoint halves of every TFDS configuration under nvalid/ntest truncation,
that the plots made during training use the validation half, that the default keeps the previous behaviour, and that
testing or resuming a checkpoint trained with the split without it is refused.
"""

import inspect

import pytest

from mlpf.conf import MLPFConfig
from mlpf.model import training
from mlpf.model.PFDataset import PFDataset, get_interleaved_dataloaders

# number of events per (TFDS config, TFDS split)
SIZES = {"1": {"train": 20, "test": 11}, "2": {"train": 20, "test": 8}}
SAMPLE = "colliderml_ttbar_nopu_pf"


class MockBuilder:
    def __init__(self, name):
        self.name = name
        self.data_path = "/tmp/dummy_data"

    def as_data_source(self, split):
        config = self.name.split("/")[1].split(":")[0]
        # events are tagged with (config, TFDS split, index) so tests can check what was selected
        return [(config, split, i) for i in range(SIZES[config][split])]


@pytest.fixture
def mock_tfds(monkeypatch):
    monkeypatch.setattr("mlpf.model.PFDataset.tfds.builder", lambda name, data_dir=None: MockBuilder(name))
    monkeypatch.setattr("mlpf.model.PFDataset.TFDSDataSource", lambda ds, **kwargs: ds)


def events(ds):
    return [ds[i] for i in range(len(ds))]


def make_config(**overrides):
    datasets = {"colliderml": {"physical": {"batch_size": 1, "samples": {SAMPLE: {"version": "1.0.0", "splits": ["1", "2"]}}}}}
    return MLPFConfig.model_validate(
        {
            "dataset": "colliderml",
            "data_dir": "/tmp/dummy_data",
            "model": {"type": "attention", "attention": {"num_convs": 2}},
            "conv_type": "attention",
            "train_dataset": datasets,
            "valid_dataset": datasets,
            "test_dataset": {SAMPLE: {"version": "1.0.0", "splits": ["1", "2"], "batch_size": 1}},
            "num_workers": 0,
            "sampler_mode": "interleaved-shards",
            **overrides,
        }
    )


def test_pfdataset_halves(mock_tfds):
    name = f"{SAMPLE}/1:1.0.0"
    full = events(PFDataset("", name, "test").ds)
    assert full == events(PFDataset("", name, "valid").ds) == [("1", "test", i) for i in range(11)]

    valid = events(PFDataset("", name, "valid", valid_test_split=True).ds)
    test = events(PFDataset("", name, "test", valid_test_split=True).ds)
    assert [e[2] for e in valid] == [0, 2, 4, 6, 8, 10]
    assert [e[2] for e in test] == [1, 3, 5, 7, 9]
    assert sorted(valid + test) == full

    # num_samples takes the first events of the selected half
    assert [e[2] for e in events(PFDataset("", name, "valid", num_samples=3, valid_test_split=True).ds)] == [0, 2, 4]
    assert [e[2] for e in events(PFDataset("", name, "test", num_samples=3, valid_test_split=True).ds)] == [1, 3, 5]
    assert len(PFDataset("", name, "test", num_samples=100, valid_test_split=True)) == 5
    # without the split, num_samples behaves as before
    assert [e[2] for e in events(PFDataset("", name, "test", num_samples=3).ds)] == [0, 1, 2]

    # the training split is never affected
    assert events(PFDataset("", name, "train", valid_test_split=True).ds) == [("1", "train", i) for i in range(20)]


def test_pfdataset_rejects_empty_half(monkeypatch, mock_tfds):
    monkeypatch.setitem(SIZES, "3", {"train": 1, "test": 1})
    with pytest.raises(ValueError, match="empty"):
        PFDataset("", f"{SAMPLE}/3:1.0.0", "test", valid_test_split=True)


def valid_events(config, world_size=1, rank="cpu"):
    loaders, _ = get_interleaved_dataloaders(world_size, rank, config, use_cuda=False, use_ray=False)
    return [events(shard) for shard in loaders["valid"].data_loaders[0].dataset.datasets]


def test_validation_loader_uses_valid_half_of_every_config(mock_tfds):
    assert valid_events(make_config()) == [[("1", "test", i) for i in range(11)], [("2", "test", i) for i in range(8)]]

    config = make_config(valid_test_split=True)
    per_config = valid_events(config)
    assert [[e[:2] for e in shard] for shard in per_config] == [[("1", "test")] * 6, [("2", "test")] * 4]
    assert [[e[2] for e in shard] for shard in per_config] == [[0, 2, 4, 6, 8, 10], [0, 2, 4, 6]]
    # identical on every call and rank, independent of the seed
    config.seed = 1234
    assert valid_events(config) == per_config
    assert valid_events(config, world_size=2, rank=1) == per_config

    # nvalid splits the budget over the configs and takes the first events of each valid half
    config.nvalid = 6
    assert [[e[2] for e in shard] for shard in valid_events(config)] == [[0, 2, 4], [0, 2, 4]]
    # fewer events than configs truncates the configs, as without the split
    config.nvalid = 1
    assert valid_events(config) == [[("1", "test", 0)]]


def run_test_events(config, monkeypatch, split="test"):
    class Recorded(Exception):
        pass

    selected = []

    def recording_dataset(*args, **kwargs):
        ds = PFDataset(*args, **kwargs)
        selected.append(events(ds.ds))
        if len(selected) == len(config.test_dataset[SAMPLE].splits[: config.ntest or None]):
            raise Recorded
        return ds

    monkeypatch.setattr(training, "PFDataset", recording_dataset)
    with pytest.raises(Recorded):
        training.run_test("cpu", 1, config, "/tmp/unused", None, SAMPLE, "_test", None, split=split)
    return selected


def test_run_test_uses_test_half_disjoint_from_validation(monkeypatch, mock_tfds):
    config = make_config(valid_test_split=True)
    test = run_test_events(config, monkeypatch)
    assert [[e[2] for e in shard] for shard in test] == [[1, 3, 5, 7, 9], [1, 3, 5, 7]]
    valid = valid_events(config)
    for valid_shard, test_shard in zip(valid, test, strict=True):
        assert not set(valid_shard) & set(test_shard)
        assert valid_shard and test_shard

    config.ntest = 4
    assert [[e[2] for e in shard] for shard in run_test_events(config, monkeypatch)] == [[1, 3], [1, 3]]

    # the plots made during training read the validation half
    config.nvalid = 4
    assert (
        run_test_events(config, monkeypatch, split="valid")
        == valid_events(config)
        == [[("1", "test", 0), ("1", "test", 2)], [("2", "test", 0), ("2", "test", 2)]]
    )

    # without the split, test and validation read the same held-out events
    config = make_config(ntest=4, nvalid=4)
    assert run_test_events(config, monkeypatch) == run_test_events(config, monkeypatch, split="valid") == valid_events(config)


def test_shared_truth_replay_uses_validation_half(mock_tfds):
    from scripts.training.reevaluate_manifest import shared_validation_loaders

    sample = "colliderml_ttbar_full"
    config = make_config(
        dataset="colliderml_hits",
        model={"type": "attention", "output_mode": "set"},
        valid_dataset={"colliderml_hits": {"physical": {"batch_size": 1, "samples": {sample: {"version": "1.0.0", "splits": ["1", "2"]}}}}},
        valid_test_split=True,
        nvalid=4,
    )

    loaders, selection = shared_validation_loaders(config, "cpu", 1)
    assert events(loaders[0].dataset) == [("1", "test", 0), ("1", "test", 2), ("2", "test", 0), ("2", "test", 2)]
    assert [entry["events"] for entry in selection] == [2, 2]


def test_training_plots_never_read_the_test_half():
    source = inspect.getsource(training._run_validation_cycle)
    assert source.count("run_test(") == 1 and 'split="valid"' in source


def test_validation_loader_state_records_the_split(mock_tfds):
    loaders, _ = get_interleaved_dataloaders(1, "cpu", make_config(valid_test_split=True), use_cuda=False, use_ray=False)
    state = loaders["valid"].state_dict()
    assert state["valid_test_split"] is True
    loaders["valid"].load_state_dict(state)
    # without the split the state is unchanged from before the option existed
    loaders, _ = get_interleaved_dataloaders(1, "cpu", make_config(), use_cuda=False, use_ray=False)
    assert "valid_test_split" not in loaders["valid"].state_dict()


def checkpoint_with(trained_with_split):
    valid_state = {"cur_index": 0, "batches_yielded_per_loader": [0]}
    if trained_with_split:
        valid_state["valid_test_split"] = True
    return {"extra_state": {"step": 10, "valid_loader_state_dict": valid_state}}


@pytest.mark.parametrize("trained,current", [(False, False), (True, True), (False, True)])
def test_checkpoint_split_check_accepts(trained, current):
    training.check_checkpoint_valid_test_split(checkpoint_with(trained), make_config(valid_test_split=current))


def test_checkpoint_split_check_rejects_testing_without_the_split():
    with pytest.raises(ValueError, match="--valid_test_split true"):
        training.check_checkpoint_valid_test_split(checkpoint_with(True), make_config())
    # a fine-tune starts a new run and may choose its own split
    training.check_checkpoint_valid_test_split(checkpoint_with(True), make_config(load_weights_only=True))
    # checkpoints without the loader state (e.g. weights-only exports) are not rejected
    training.check_checkpoint_valid_test_split({"model_state_dict": {}}, make_config())
