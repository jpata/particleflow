"""
Spec: Tests core data pipeline logic in 'mlpf.model.PFDataset'. Validates 'PFBatch' creation and device transfer, 'Collater' padding and stacking for multi-particle events, and 'TFDSDataSource' transformations. Key checks: CMS-specific PID remapping and log-based target feature scaling (e.g., pt/energy normalization).
"""

import unittest
import torch
import numpy as np
from tests.mock_data import MockTFDS
from mlpf.model.PFDataset import PFBatch, Collater, TFDSDataSource, parse_float_features


class TestPFBatch(unittest.TestCase):
    def test_basic(self):
        X = torch.tensor([[[1.0, 2.0], [0.0, 0.0]]])
        ytarget = torch.tensor([[[3.0, 4.0], [0.0, 0.0]]])
        batch = PFBatch(X=X, ytarget=ytarget)

        self.assertTrue(torch.equal(batch.X, X))
        self.assertTrue(torch.equal(batch.ytarget, ytarget))
        # Mask should be true where X[:, :, 0] != 0
        expected_mask = torch.tensor([[True, False]])
        self.assertTrue(torch.equal(batch.mask, expected_mask))

    def test_to_device(self):
        X = torch.tensor([[[1.0, 2.0]]])
        batch = PFBatch(X=X)
        # Just test it doesn't crash, since we might not have GPU
        device = torch.device("cpu")
        batch_cpu = batch.to(device)
        self.assertEqual(batch_cpu.X.device.type, "cpu")


class TestCollater(unittest.TestCase):
    def test_padding_and_stacking(self):
        per_particle = ["X", "ytarget"]
        per_event = ["genmet"]
        collater = Collater(per_particle, per_event)

        item1 = {
            "X": np.array([[1.0, 1.1], [1.2, 1.3]]),
            "ytarget": np.array([[2.0, 2.1], [2.2, 2.3]]),
            "genmet": np.array([10.0]),
        }
        item2 = {
            "X": np.array([[3.0, 3.1]]),
            "ytarget": np.array([[4.0, 4.1]]),
            "genmet": np.array([20.0]),
        }

        batch = collater([item1, item2])

        # item2 should be padded with zeros to length 2
        self.assertEqual(batch.X.shape, (2, 2, 2))
        self.assertEqual(batch.X[1, 1, 0], 0.0)
        self.assertEqual(batch.X[1, 1, 1], 0.0)

        self.assertEqual(batch.ytarget.shape, (2, 2, 2))
        self.assertEqual(batch.genmet.shape, (2, 1))
        self.assertTrue(torch.equal(batch.genmet, torch.tensor([[10.0], [20.0]])))


class TestTFDSDataSource(unittest.TestCase):
    def test_cms_remapping(self):
        # CMS remapping logic:
        # if name starts with cms_:
        # (X[:, 0] == 1) & (ytarget[:, 0] == 2) -> ytarget[:, 0] = 1
        data = {
            "X": np.array([[1, 10.0, 0.0, 0.0, 0.0, 10.0], [4, 10.0, 0.0, 0.0, 0.0, 10.0]]),
            "ytarget": np.array([[2, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0], [1, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0]]),
            "ycand": np.array([[0, 0], [0, 0]]),
        }
        mock_ds = MockTFDS([data], name="cms_pf")
        ds = TFDSDataSource(mock_ds, sort=False)

        ret = ds[0]
        # (X[0,0]==1 and ytarget[0,0]==2) -> ytarget[0,0] becomes 1
        self.assertEqual(ret["ytarget"][0, 0], 1)
        # (X[1,0]==4 and ytarget[1,0]==1) -> ytarget[1,0] becomes 5
        self.assertEqual(ret["ytarget"][1, 0], 5)

    def test_log_transforms(self):
        # pt transform: log(ytarget_pt / X_pt)
        # X_pt is at index 1, ytarget_pt is at index 2
        data = {
            "X": np.array([[1, 10.0, 0.0, 0.0, 0.0, 10.0]]),
            "ytarget": np.array([[1, 0.0, 20.0, 0.0, 0.0, 0.0, 40.0]]),
            "ycand": np.array([[0, 0]]),
        }
        mock_ds = MockTFDS([data], name="generic")
        ds = TFDSDataSource(mock_ds, sort=False)

        ret = ds[0]
        # target_pt = log(20/10) = log(2)
        self.assertAlmostEqual(ret["ytarget"][0, 2], np.log(2.0))
        # target_e = log(40/10) = log(4)
        self.assertAlmostEqual(ret["ytarget"][0, 6], np.log(4.0))
        self.assertEqual(ret["ytarget_pt_orig"][0], 20.0)
        self.assertEqual(ret["ytarget_e_orig"][0], 40.0)

    def test_padding(self):
        data = {
            "X": np.array([[1, 10.0, 0.0, 0.0, 0.0, 10.0]]),
            "ytarget": np.array([[1, 0.0, 20.0, 0.0, 0.0, 0.0, 40.0]]),
            "ycand": np.array([[0, 0]]),
        }
        mock_ds = MockTFDS([data], name="generic")
        # Pad to multiple of 4
        ds = TFDSDataSource(mock_ds, sort=False, pad_to_multiple=4)

        ret = ds[0]
        self.assertEqual(ret["X"].shape[0], 4)
        self.assertEqual(ret["ytarget"].shape[0], 4)
        self.assertEqual(ret["X"][1, 0], 0)  # Padded with zero

    def test_set_mode_requires_general_dataset(self):
        # Old-style hit examples (one full target row per particle on a representative hit)
        # are no longer supported: set-mode targets come from the *_full target table.
        ytarget = np.zeros((2, 14), dtype=np.float32)
        ytarget[0, [0, 2, 5, 6, 13]] = [1, 20.0, 1.0, 40.0, 1]
        data = {
            "X": np.array([[1, 10.0, 0.0, 0.0, 1.0, 10.0], [2, 4.0, 0.0, 0.0, 1.0, 4.0]], dtype=np.float32),
            "ytarget": ytarget,
            "ycand": np.zeros_like(ytarget),
        }
        ds = TFDSDataSource(MockTFDS([data], name="cld_edm_ttbar_hits"), sort=False, build_target_set=True)

        with self.assertRaisesRegex(ValueError, "requires a general \\*_full dataset"):
            ds[0]


def test_collater_pads_inputs_and_set_targets_independently():
    collater = Collater(["X", "ytarget", "ytarget_set"], [])
    item1 = {
        "X": np.ones((4, 2), dtype=np.float32),
        "ytarget": np.ones((4, 2), dtype=np.float32),
        "ytarget_set": np.ones((2, 2), dtype=np.float32),
    }
    item2 = {
        "X": np.ones((2, 2), dtype=np.float32),
        "ytarget": np.ones((2, 2), dtype=np.float32),
        "ytarget_set": np.ones((1, 2), dtype=np.float32),
    }

    batch = collater([item1, item2])

    assert batch.X.shape == (2, 4, 2)
    assert batch.ytarget_set.shape == (2, 2, 2)
    torch.testing.assert_close(batch.target_mask, torch.tensor([[True, True], [True, False]]))


def test_collater_drops_events_with_more_targets_than_slots():
    collater = Collater(["X", "ytarget_set"], [], max_targets=2)
    items = [{"X": np.ones((3, 2), dtype=np.float32), "ytarget_set": np.ones((n, 2), dtype=np.float32)} for n in (2, 3, 1)]
    # zero-padded target rows do not count as targets
    items[1]["ytarget_set"][1:, 0] = 0

    batch = collater(items)
    assert batch.X.shape[0] == 3

    items[1]["ytarget_set"][:, 0] = 1
    batch = collater(items)
    assert batch.X.shape[0] == 2
    torch.testing.assert_close(batch.target_mask.sum(dim=1), torch.tensor([2, 1]))


def test_parse_float_features_matches_tfds():
    import tensorflow_datasets as tfds

    shapes = {"X_track": (None, 3), "X_hit_calo": (None, 2), "empty": (None, 4), "genmet": ()}
    features = tfds.features.FeaturesDict({key: tfds.features.Tensor(shape=shape, dtype=np.float32) for key, shape in shapes.items()})
    rng = np.random.default_rng(0)
    example = {
        "X_track": rng.normal(size=(5, 3)).astype(np.float32),
        "X_hit_calo": rng.normal(size=(1000, 2)).astype(np.float32),
        "empty": np.zeros((0, 4), dtype=np.float32),
        "genmet": np.float32(1.5),
    }
    record = features.serialize_example(example)
    expected = features.deserialize_example_np(record)

    specs = {key: shapes[key] for key in ("X_track", "empty", "genmet")}
    parsed = parse_float_features(record, specs)
    assert set(parsed) == set(specs)
    for key in ("X_track", "empty"):
        assert parsed[key].dtype == expected[key].dtype and parsed[key].flags.writeable
        np.testing.assert_array_equal(parsed[key], expected[key])
    assert parsed["genmet"] == expected["genmet"] and type(parsed["genmet"]) is type(expected["genmet"])

    with np.testing.assert_raises(KeyError):
        parse_float_features(record, {"missing": (None, 3)})


if __name__ == "__main__":
    unittest.main()
