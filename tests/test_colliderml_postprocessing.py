# Unit tests for the ColliderML converter's per-event record (track/cluster and general views).
import awkward as ak
import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from mlpf.data.colliderml.make_test_fixture import make_fixture
from mlpf.data.colliderml.postprocessing import _event_record_one, particle_feature_order, pileup_sample, process_one_file
from mlpf.data.colliderml.reader import shard_paths

PN = particle_feature_order.index("particle_number")
ISPU = particle_feature_order.index("ispu")


def _record(fields):
    return ak.Record({k: ak.from_iter(v) for k, v in fields.items()})


def _shared_hits_event():
    # Two photons A (pid 1) and B (pid 2) share four well-separated ECAL cells (one cluster
    # each). A leads on cells 0 and 2 and B on cells 1 and 3, with the minor contributor listed
    # last on cells 0 and 2 and first on 1 and 3, so neither a hit-major nor a particle-major
    # COO order lets a "last entry wins" write agree with the largest contributor on all four.
    # The exclusive rows land on cells 0 (A) and 1 (B); cells 2 and 3 carry only inclusive
    # marks. A tracked pi+ (pid 3, no calo deposit) keeps the track/tracker tables non-empty.
    particles = _record(
        {
            "particle_id": [1, 2, 3],
            "pdg_id": [22, 22, 211],
            "charge": [0.0, 0.0, 1.0],
            "px": [200.0, 0.0, 1.0],
            "py": [0.0, 150.0, 0.0],
            "pz": [0.0, 0.0, 10.0],
            "energy": [200.0, 150.0, 10.1],
            "vertex_primary": [1, 1, 1],
            "primary": [True, True, True],
            "parent_id": [-1, -1, -1],
        }
    )
    calo = _record(
        {
            "detector": [10, 10, 10, 10],
            "total_energy": [3.1, 2.1, 1.05, 0.85],
            "x": [1500.0, -1500.0, 0.0, 0.0],
            "y": [0.0, 0.0, 1500.0, -1500.0],
            "z": [0.0, 0.0, 0.0, 0.0],
            "contrib_particle_ids": [[1, 2], [1, 2], [1, 2], [1, 2]],
            "contrib_energies": [[3.0, 0.1], [0.1, 2.0], [1.0, 0.05], [0.05, 0.8]],
            "contrib_times": [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
        }
    )
    tracks = _record({"d0": [0.01], "z0": [0.02], "phi": [0.3], "theta": [0.1], "qop": [0.1], "majority_particle_id": [3], "hit_ids": [[0, 1, 2]]})
    tracker = _record({"particle_id": [3, 3, 3], "x": [30.0, 60.0, 90.0], "y": [0.0, 0.0, 0.0], "z": [300.0, 600.0, 900.0], "time": [0.0, 0.0, 0.0]})
    return particles, tracks, calo, tracker


def test_track_x_carries_perigee_track_state_parameters():
    # col 10 = tanLambda = 1/tan(theta), col 11 = omega = q/pT [1/mm], col 12 =
    # radiusOfInnermostHit = transverse radius of the innermost owned tracker hit (30 mm here).
    particles, tracks, calo, tracker = _shared_hits_event()
    rec = _event_record_one(0, particles, tracks, calo, tracker)

    x = rec["X_track"]
    assert x.shape == (1, 17)
    assert np.isclose(x[0, 10], 1.0 / np.tan(0.1), rtol=1e-5)
    # qop = 0.1, theta = 0.1 -> pt = sin(0.1)/0.1; omega = 3e-4 * 3 T / pt
    pt = np.sin(0.1) / 0.1
    assert np.isclose(x[0, 11], 9e-4 / pt, rtol=1e-5)
    assert np.isclose(x[0, 12], 30.0, atol=1e-6)


def test_all_pileup_marks_every_target_ispu():
    # vertex_primary is 1 everywhere, so the default rule gives ispu=0; all_pileup (set for
    # pileup_only samples) overrides it on every target row of every view and on the element pufrac
    assert pileup_sample("pileup_only_pu0") and not pileup_sample("ttbar_pu200")
    particles, tracks, calo, tracker = _shared_hits_event()
    for all_pileup, expected in ((False, 0.0), (True, 1.0)):
        rec = _event_record_one(0, particles, tracks, calo, tracker, all_pileup=all_pileup)
        for key in ("ytarget_track", "ytarget_cluster", "target_particles"):
            y = rec[key]
            targets = y[y[:, 0] != 0]
            assert len(targets) and np.all(targets[:, ISPU] == expected), key
        assert np.all(rec["pufrac_track"] == expected) and np.all(rec["pufrac_cluster"][rec["pufrac_cluster"] > 0] == 1.0)
        assert len(rec["pufrac_track"]) and np.any(rec["pufrac_cluster"] == expected)
        # the hard-scatter gen reference is empty for an all-pileup event; *_withpu keeps it all
        assert (len(rec["genjet"]) == 0) == all_pileup and rec["genmet_withpu"] > 0


def test_calo_hit_pn_is_largest_contributor():
    particles, tracks, calo, tracker = _shared_hits_event()
    rec = _event_record_one(0, particles, tracks, calo, tracker)

    labels = rec["ylabel_hit_calo"]
    # both photons are targets; particle_number follows leaf order (A=1, B=2)
    assert labels[:, 0].tolist() == [1.0, 2.0, 1.0, 2.0]
    assert np.all(labels[:, 2] == 1)  # each photon made its own deposits
    np.testing.assert_allclose(labels[:, 3], [3.0 / 3.1, 2.0 / 2.1, 1.0 / 1.05, 0.8 / 0.85], rtol=1e-5)


def test_tracker_only_target_and_tracker_hit_labels():
    # The pi+ has no calo deposit; it is a target through its track and tracker hits, which
    # all carry its particle number. Tracker-hit kinematic inputs stay zero: the release has
    # no tracker-hit energy (and no simulated momentum, so the true momentum labels are zero).
    particles, tracks, calo, tracker = _shared_hits_event()
    rec = _event_record_one(0, particles, tracks, calo, tracker)

    x, labels = rec["X_hit_tracker"], rec["ylabel_hit_tracker"]
    assert labels[:, 0].tolist() == [3.0, 3.0, 3.0]
    assert labels[:, 2].tolist() == [1.0, 1.0, 1.0]
    assert np.all(labels[:, 4:7] == 0.0)
    assert np.all(x[:, 1:6] == 0.0)
    assert rec["ylabel_track"][0, :3].tolist() == [3.0, labels[0, 1], 1.0]
    assert rec["target_particles"][2, 0] == 211


def test_resume_reconverts_partial_output_and_skips_complete_one(tmp_path):
    make_fixture(tmp_path / "src", n_events=6)
    paths = [shard_paths(tmp_path / "src", "ttbar_pu0", obj)[0] for obj in ("particles", "tracks", "calo_hits", "tracker_hits")]
    ofn = tmp_path / "out" / "shard.parquet"

    def rows():
        return pq.ParquetFile(ofn).metadata.num_rows

    process_one_file(*paths, ofn, num_events=2)  # debug cap
    assert rows() == 2
    process_one_file(*paths, ofn)  # a full run must not take the capped file for done
    assert rows() == 3
    assert "target_particles" in pq.read_schema(ofn).names
    mtime = ofn.stat().st_mtime_ns
    process_one_file(*paths, ofn)  # complete: skipped
    assert ofn.stat().st_mtime_ns == mtime


def test_event_missing_from_one_table_is_dropped(tmp_path):
    # release-1 ttbar_pu0 train-00991: the tracks table lacks one event (999 vs 1000 rows)
    make_fixture(tmp_path / "src", n_events=8)
    paths = [shard_paths(tmp_path / "src", "ttbar_pu0", obj)[0] for obj in ("particles", "tracks", "calo_hits", "tracker_hits")]
    tracks = pq.read_table(paths[1])
    missing = tracks["event_id"][1].as_py()
    pq.write_table(tracks.filter(pc.not_equal(tracks["event_id"], missing)), paths[1])
    ofn = tmp_path / "out" / "shard.parquet"

    process_one_file(*paths, ofn)
    ids = pq.read_table(ofn)["event_id"].to_pylist()
    assert len(ids) == 3 and missing not in ids
    mtime = ofn.stat().st_mtime_ns
    process_one_file(*paths, ofn)  # the 3-event output counts as complete: skipped
    assert ofn.stat().st_mtime_ns == mtime


def test_events_with_corrupt_calo_hits_are_dropped(tmp_path):
    # release-1 dihiggs/ggf/higgs_portal/hidden_valley_pu0 shards carry events with region code
    # 255 hits, or hits whose contrib_particle_ids and contrib_energies lengths differ
    make_fixture(tmp_path / "src", n_events=8)
    paths = [shard_paths(tmp_path / "src", "ttbar_pu0", obj)[0] for obj in ("particles", "tracks", "calo_hits", "tracker_hits")]
    ofn = tmp_path / "out" / "shard.parquet"
    process_one_file(*paths, ofn)
    ids_clean = pq.read_table(ofn)["event_id"].to_pylist()
    assert len(ids_clean) >= 3
    ofn.unlink()

    calo = ak.from_parquet(paths[2])
    rows = [list(calo["event_id"]).index(e) for e in ids_clean[:2]]
    det = ak.to_list(calo["detector"])
    det[rows[0]][0] = 255
    energies = ak.to_list(calo["contrib_energies"])
    energies[rows[1]][0] = []
    calo = ak.with_field(calo, ak.values_astype(ak.Array(det), np.uint8), "detector")
    calo = ak.with_field(calo, ak.values_astype(ak.Array(energies), np.float32), "contrib_energies")
    pq.write_table(ak.to_arrow_table(calo, extensionarray=False), paths[2])

    process_one_file(*paths, ofn)
    assert pq.read_table(ofn)["event_id"].to_pylist() == ids_clean[2:]
    mtime = ofn.stat().st_mtime_ns
    process_one_file(*paths, ofn)  # the reduced output counts as complete: skipped
    assert ofn.stat().st_mtime_ns == mtime


def test_unsplit_pi0_target_is_a_photon():
    # a pi0 without recorded decay products stays a leaf in truth.py; the converter labels its
    # target a photon (like the split ones), not the shared mapping's neutral hadron
    particles, tracks, calo, tracker = _shared_hits_event()
    pdg = ak.to_list(particles["pdg_id"])
    pdg[1] = 111
    particles = ak.Record({k: (ak.Array(pdg) if k == "pdg_id" else particles[k]) for k in particles.fields})
    rec = _event_record_one(0, particles, tracks, calo, tracker)

    y = rec["ytarget_cluster"]
    classes = sorted(y[y[:, 0] != 0, 0].tolist())
    assert classes == [22.0, 22.0]


def test_pileup_fraction_of_elements_and_hard_scatter_gen_reference():
    # Photon B (pid 2) comes from a pileup collision and leaves one of the three track hits.
    particles, tracks, calo, tracker = _shared_hits_event()
    particles = _record({k: ([1, 2, 1] if k == "vertex_primary" else particles[k]) for k in particles.fields})
    tracker = _record({k: ([3, 3, 2] if k == "particle_id" else tracker[k]) for k in tracker.fields})
    rec = _event_record_one(0, particles, tracks, calo, tracker)

    assert rec["pufrac_track"].tolist() == [np.float32(1 / 3)]
    # one cluster per cell: its pileup fraction is B's share of the cell energy
    pufrac_cell = np.array([0.1 / 3.1, 2.0 / 2.1, 0.05 / 1.05, 0.8 / 0.85])
    assert np.allclose(rec["pufrac_cluster"][rec["hit_to_cluster"]], pufrac_cell, rtol=1e-5)
    # the hard-scatter gen reference drops B (150 GeV along y): one jet less, smaller MET
    assert len(rec["genjet"]) == len(rec["genjet_withpu"]) - 1
    assert rec["genmet"] < rec["genmet_withpu"]


def test_resume_reconverts_greedy_targets_with_same_event_count(tmp_path):
    make_fixture(tmp_path / "src", n_events=6)
    paths = [shard_paths(tmp_path / "src", "ttbar_pu0", obj)[0] for obj in ("particles", "tracks", "calo_hits", "tracker_hits")]
    ofn = tmp_path / "out" / "shard.parquet"
    process_one_file(*paths, ofn)
    table = pq.read_table(ofn)
    assert table.schema.metadata[b"mlpf.target_assignment"] == b"majority_deposit+same_origin-v1"
    pq.write_table(table.replace_schema_metadata(None), ofn)
    process_one_file(*paths, ofn)
    assert pq.read_metadata(ofn).metadata[b"mlpf.target_assignment"] == b"majority_deposit+same_origin-v1"
    # a complete output of another rule is reconverted, not skipped
    process_one_file(*paths, ofn, assignment="greedy", merge_policy="any")
    assert pq.read_metadata(ofn).metadata[b"mlpf.target_assignment"] == b"greedy-v1"


def test_converter_track_target_uses_majority_hits_over_particle_energy():
    particles, tracks, calo, tracker = _shared_hits_event()
    # The high-energy photon contributes only one of the three track hits.
    tracker = _record({k: ([3, 3, 1] if k == "particle_id" else tracker[k]) for k in tracker.fields})
    rec = _event_record_one(0, particles, tracks, calo, tracker)
    assert rec["ytarget_track"][0, PN] == 3
    assert rec["ytarget_track"][0, 0] == 211


def test_resume_reconverts_outputs_without_pileup_truth(tmp_path):
    make_fixture(tmp_path / "src", n_events=6)
    paths = [shard_paths(tmp_path / "src", "ttbar_pu0", obj)[0] for obj in ("particles", "tracks", "calo_hits", "tracker_hits")]
    ofn = tmp_path / "out" / "shard.parquet"
    process_one_file(*paths, ofn)
    table = pq.read_table(ofn)
    metadata = dict(table.schema.metadata)
    del metadata[b"mlpf.pileup_truth"]
    old_fields = ["genmet_withpu", "genjet_withpu", "pufrac_track", "pufrac_cluster"]
    pq.write_table(table.drop(old_fields).replace_schema_metadata(metadata), ofn)

    process_one_file(*paths, ofn)

    restored = pq.read_table(ofn)
    assert restored.schema.metadata[b"mlpf.pileup_truth"] == b"energy-fraction-v1"
    assert restored.schema.metadata[b"mlpf.target_assignment"] == b"majority_deposit+same_origin-v1"
    assert set(old_fields).issubset(restored.column_names)


@pytest.mark.parametrize(("key", "value"), [(b"mlpf.forward_truth", b"drop-eta3.5-v1"), (b"mlpf.full_truth_azimuth", b"sin-cos-v1")])
def test_resume_reconverts_outputs_without_truth_metadata(tmp_path, key, value):
    make_fixture(tmp_path / "src", n_events=6)
    paths = [shard_paths(tmp_path / "src", "ttbar_pu0", obj)[0] for obj in ("particles", "tracks", "calo_hits", "tracker_hits")]
    ofn = tmp_path / "out" / "shard.parquet"
    process_one_file(*paths, ofn)
    table = pq.read_table(ofn)
    assert table.schema.metadata[key] == value
    metadata = dict(table.schema.metadata)
    del metadata[key]
    pq.write_table(table.replace_schema_metadata(metadata), ofn)

    process_one_file(*paths, ofn)

    assert pq.read_metadata(ofn).metadata[key] == value


def test_pileup_fields_roundtrip_to_tfds(tmp_path):
    from mlpf.data.colliderml.postprocessing import _batch_arrow_arrays
    from mlpf.heptfds.colliderml_utils.utils import generate_examples
    import pyarrow as pa

    particles, tracks, calo, tracker = _shared_hits_event()
    particles = _record({k: ([1, 2, 1] if k == "vertex_primary" else particles[k]) for k in particles.fields})
    tracker = _record({k: ([3, 3, 2] if k == "particle_id" else tracker[k]) for k in tracker.fields})
    rec = _event_record_one(123, particles, tracks, calo, tracker)
    cols = _batch_arrow_arrays([rec])
    ofn = tmp_path / "events.parquet"
    pq.write_table(pa.Table.from_arrays([a for _, a in cols], names=[k for k, _ in cols]), ofn)

    ((legacy_key, example),) = generate_examples([ofn])
    ((stable_key, _),) = generate_examples([ofn], stable_event_keys=True)
    relocated = ofn.rename(tmp_path / "relocated.parquet")
    ((relocated_key, _),) = generate_examples([relocated], stable_event_keys=True)
    assert legacy_key == f"{ofn}_0"
    assert stable_key == relocated_key == "123"

    assert example["event_id"] == 123
    assert example["pufrac"].shape == (len(example["X"]),)
    np.testing.assert_array_equal(example["pufrac"], np.concatenate([rec["pufrac_track"], rec["pufrac_cluster"]]))
    np.testing.assert_array_equal(example["genjets"], rec["genjet"])
    np.testing.assert_array_equal(example["genjets_withpu"], rec["genjet_withpu"])
    assert example["genmet"] == rec["genmet"]
    assert example["genmet_withpu"] == rec["genmet_withpu"]


def test_full_view_targets_and_accounting():
    particles, tracks, calo, tracker = _shared_hits_event()
    rec = _event_record_one(0, particles, tracks, calo, tracker)
    targets = rec["target_particles"]
    assert targets[:, PN].tolist() == [1, 2, 3]
    assert targets[:, 0].tolist() == [22, 22, 211]
    np.testing.assert_allclose(targets[:, 4:6], [[0, 1], [1, 0], [0, 1]], atol=1e-7)
    np.testing.assert_allclose(rec["targetjet_full"][:, 2], [0, np.pi / 2], atol=1e-7)
    accounting = rec["target_energy_accounting"]
    assert np.isclose(accounting[0], accounting[1:].sum()) and np.isclose(accounting[3], targets[:, 6].sum())


def test_full_view_parquet_roundtrip_and_tfds_contract(tmp_path):
    from mlpf.heptfds.full_utils.utils import OPTIONAL_EVENT_FIELDS, REQUIRED, convert_event

    make_fixture(tmp_path / "src", n_events=6)
    paths = [shard_paths(tmp_path / "src", "ttbar_pu0", obj)[0] for obj in ("particles", "tracks", "calo_hits", "tracker_hits")]
    ofn = tmp_path / "out" / "shard.parquet"
    process_one_file(*paths, ofn)
    mtime = ofn.stat().st_mtime_ns
    process_one_file(*paths, ofn)
    assert ofn.stat().st_mtime_ns == mtime
    result = ak.from_parquet(ofn)
    fields = REQUIRED | set(OPTIONAL_EVENT_FIELDS["colliderml"])
    for index in range(len(result["X_track"])):
        example = convert_event({name: result[name][index] for name in fields}, "colliderml")
        assert example["X_track"].shape[1] == 17 and example["X_cluster"].shape[1] == 17
        assert len(example["ylabel_hit_calo"]) == len(example["X_hit_calo"])
        assert "genmet_withpu" in example and "genjets_withpu" in example
    legacy = {name: result[name][0] for name in fields}
    targets = np.asarray(legacy["target_particles"]).copy()
    targets[:, 4:6] = 0
    legacy["target_particles"] = targets
    with pytest.raises(ValueError, match="Invalid ColliderML target azimuth"):
        convert_event(legacy, "colliderml")
