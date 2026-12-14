import awkward as ak
import numpy as np
import pytest

from mlpf.standalone_eval.key4hep import evaluator

if not all(hasattr(evaluator, name) for name in ("event_inputs", "find_config", "particles")):
    pytest.skip("Standalone Key4hep evaluator helpers are required", allow_module_level=True)

from mlpf.standalone_eval.key4hep.evaluator import event_inputs, find_config, particles


def _events():
    # one event: 2 tracks with 3 features, 1 cluster with 4 features; targets have 7 columns
    ytarget_track = [[211, 1, 10.0, 0.5, 0.0, 1.0, 12.0], [0, 0, 0, 0, 0, 0, 0]]
    ytarget_cluster = [[22, 0, 5.0, -1.0, 1.0, 0.0, 7.0]]
    return ak.Array(
        {
            "X_track": [[[1, 2, 3], [1, 4, 5]]],
            "X_cluster": [[[2, 6, 7, 8]]],
            "ytarget_track": [ytarget_track],
            "ytarget_cluster": [ytarget_cluster],
            "ycand_track": [ytarget_track],
            "ycand_cluster": [ytarget_cluster],
            "X_hit_tracker": [[[3, 1, 1, 1]]],
            "X_hit_calo": [[[4, 2, 2, 2], [4, 3, 3, 3]]],
            "ytarget_hit_tracker": [[ytarget_track[0]]],
            "ytarget_hit_calo": [[ytarget_cluster[0], ytarget_track[1]]],
        }
    )


def test_track_cluster_inputs_match_tfds_layout():
    X, ytarget, ycand = event_inputs(_events(), 0, "cld", input_dim=6)
    # tracks first, then clusters, padded to the widest element and then to input_dim
    np.testing.assert_array_equal(X, [[1, 2, 3, 0, 0, 0], [1, 4, 5, 0, 0, 0], [2, 6, 7, 8, 0, 0]])
    assert ytarget.shape == (3, 7)
    np.testing.assert_array_equal(ycand, ytarget)


def test_hit_inputs_have_no_baseline():
    X, ytarget, ycand = event_inputs(_events(), 0, "cld_hits", input_dim=4)
    np.testing.assert_array_equal(X[:, 0], [3, 4, 4])
    assert ytarget.shape == (3, 7)
    assert ycand.shape == (0, 7)


def test_inputs_wider_than_model_are_rejected():
    with pytest.raises(ValueError, match="input_dim"):
        event_inputs(_events(), 0, "cld", input_dim=3)


def test_particles_drop_empty_rows_and_compute_phi():
    _, ytarget, _ = event_inputs(_events(), 0, "cld", input_dim=6)
    p = particles(ytarget)
    np.testing.assert_array_equal(p["pdg"], [211, 22])
    np.testing.assert_allclose(p["phi"], [0.0, np.pi / 2])
    np.testing.assert_allclose(p["energy"], [12.0, 7.0])


def test_find_config_prefers_inference_config(tmp_path):
    checkpoint = tmp_path / "checkpoints" / "checkpoint-1.pth"
    checkpoint.parent.mkdir()
    checkpoint.touch()
    with pytest.raises(ValueError):
        find_config(checkpoint)
    (tmp_path / "model_kwargs.pkl").touch()
    assert find_config(checkpoint).name == "model_kwargs.pkl"
    (tmp_path / "inference-config.yaml").touch()
    assert find_config(checkpoint).name == "inference-config.yaml"
