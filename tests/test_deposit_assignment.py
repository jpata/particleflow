"""Deposit-greedy cluster assignment (majority_deposit) and the same_origin merge policy."""

import awkward as ak
import numpy as np
import pytest
from scipy.sparse import csr_matrix

from mlpf.data import target_building as tb


def photon_neutron_event():
    """A 10 GeV hard-scatter photon (9 GeV in cluster 0, 1 GeV in cluster 1) and a 20 GeV pileup
    neutron (5 GeV in cluster 0 only); one hit per cluster, no tracks."""
    gen_features = ak.Array(
        {
            "PDG": [22, 2112],
            "charge": [0, 0],
            "pt": [10.0, 20.0],
            "eta": [0.1, 0.1],
            "phi": [0.0, 0.0],
            "energy": [10.0, 20.0],
            "ispu": [0.0, 1.0],
            "generatorStatus": [1, 1],
            "simulatorStatus": [0x01000000] * 2,
            "gp_to_track": [0.0, 0.0],
            "gp_to_cluster": [10.0, 5.0],
            "jet_idx": [-1, -1],
            "particle_number": [1, 2],
        }
    )
    return tb.EventData(
        gen_features=gen_features,
        hit_features=ak.Array({"type": [0, 0]}),
        cluster_features=ak.Array({"type": [0, 0]}),
        track_features=ak.Array({"type": []}),
        genparticle_to_hit=(np.array([0, 0, 1]), np.array([0, 1, 0]), np.array([9.0, 1.0, 5.0])),
        genparticle_to_track=(np.array([], dtype=np.int32), np.array([], dtype=np.int32), np.array([], dtype=float)),
        hit_to_cluster=(np.array([0, 1]), np.array([0, 1]), np.array([1.0, 1.0])),
        gp_merges=(np.array([], dtype=np.int32), np.array([], dtype=np.int32)),
    )


DEPOSITS = csr_matrix(np.array([[9.0, 1.0], [5.0, 0.0]]))
NO_TRACKS = csr_matrix((2, 0))


def test_energy_score_moves_photon_off_its_cluster():
    # the existing rule: the photon is moved to the 1 GeV cluster so the neutron keeps one
    result = tb.match_majority_tracks_then_energy(NO_TRACKS, DEPOSITS, np.array([10.0, 20.0]))
    assert result[:, 1].tolist() == [1, 0]


def test_deposit_greedy_keeps_photon_on_its_cluster():
    result = tb.match_majority_tracks_then_deposit(NO_TRACKS, DEPOSITS)
    assert result[:, 1].tolist() == [0, -1]


def test_deposit_greedy_larger_depositor_wins():
    # the neutron deposited more in cluster 0: it owns it, the photon falls back to cluster 1
    result = tb.match_majority_tracks_then_deposit(NO_TRACKS, csr_matrix(np.array([[9.0, 1.0], [12.0, 0.0]])))
    assert result[:, 1].tolist() == [1, 0]


def test_deposit_greedy_skips_tracked_particles():
    # particle 0 owns the track (0.9 of its hits) and so does not compete for clusters
    tracks = csr_matrix(np.array([[0.9], [0.1]]))
    result = tb.match_majority_tracks_then_deposit(tracks, csr_matrix(np.array([[50.0], [1.0]])))
    assert result.tolist() == [[0, -1], [-1, 0]]


def test_tracks_identical_to_energy_rule():
    rng = np.random.default_rng(0)
    tracks = csr_matrix(rng.dirichlet(np.ones(6), size=8).T * (rng.random((6, 8)) < 0.5))
    clusters = csr_matrix(rng.random((6, 5)) * (rng.random((6, 5)) < 0.4))
    a = tb.match_majority_tracks_then_deposit(tracks, clusters)
    b = tb.match_majority_tracks_then_energy(tracks, clusters, rng.random(6) * 10)
    assert a[:, 0].tolist() == b[:, 0].tolist()


def test_merge_any_mixes_origins():
    new, objects, *_ = tb.assign_genparticles_to_obj_and_merge(photon_neutron_event(), assignment="majority_deposit")
    assert objects.tolist() == [[-1, 0]]
    assert ak.to_list(new.gen_features["energy"]) == pytest.approx([30.0])
    assert ak.to_list(new.gen_features["ispu"]) == pytest.approx([2.0 / 3.0])


def test_merge_same_origin_drops_the_other_origin():
    new, objects, *_ = tb.assign_genparticles_to_obj_and_merge(
        photon_neutron_event(), assignment="majority_deposit", merge_policy="same_origin"
    )
    assert objects.tolist() == [[-1, 0]]
    assert ak.to_list(new.gen_features["energy"]) == pytest.approx([10.0])
    assert ak.to_list(new.gen_features["ispu"]) == [0.0]


def test_merge_same_origin_keeps_same_origin_merges():
    event = photon_neutron_event()
    event.gen_features = ak.with_field(event.gen_features, [0.0, 0.0], "ispu")  # both hard scatter
    new, *_ = tb.assign_genparticles_to_obj_and_merge(event, assignment="majority_deposit", merge_policy="same_origin")
    assert ak.to_list(new.gen_features["energy"]) == pytest.approx([30.0])
    assert ak.to_list(new.gen_features["ispu"]) == [0.0]


def test_unknown_merge_policy():
    with pytest.raises(ValueError):
        tb.assign_genparticles_to_obj_and_merge(photon_neutron_event(), merge_policy="nope")


def _parquet_with_tag(path, tag):
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.table({"event_id": [0]})
    pq.write_table(table.replace_schema_metadata({b"mlpf.target_assignment": tag}), path)


def test_pu200_builder_requires_the_deposit_assignment(tmp_path):
    pytest.importorskip("tensorflow_datasets")
    from mlpf.data.colliderml.postprocessing import _assignment_tag
    from mlpf.heptfds.colliderml_pf.ttbar_pu200 import TARGET_ASSIGNMENT, check_target_assignment

    expected = TARGET_ASSIGNMENT["1.6.0"]
    # the tag the builder expects is the one the converter writes for these settings
    assert expected == _assignment_tag("majority_deposit", "same_origin")
    _parquet_with_tag(tmp_path / "train-00000-of-01000.parquet", expected)
    check_target_assignment(tmp_path, expected)
    _parquet_with_tag(tmp_path / "train-00001-of-01000.parquet", _assignment_tag("majority_energy"))
    with pytest.raises(ValueError, match="1 of 2 parquet files"):
        check_target_assignment(tmp_path, expected)
