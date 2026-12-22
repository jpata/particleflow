import fcntl
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread
from types import SimpleNamespace

import awkward as ak
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mlpf.data.colliderml.make_test_fixture import _event_arrays
from mlpf.data.colliderml.release_v23 import CALO_CELL_ENERGY, SOURCE_SCHEMA, TABLES, TFDS_VERSION, iter_events, tracker_owners
from mlpf.data.colliderml.truth import DEFAULT_CALIBRATION
from scripts.flatiron import colliderml_v23
from scripts.flatiron.colliderml_v23 import (
    N_RANGES,
    build_views,
    config_ranges,
    convert,
    converted_path,
    range_name,
)


def make_v23_shard(path, first):
    path.mkdir()
    rows = {name: [] for name in TABLES}
    rng = np.random.default_rng(150)
    for event_id, n_cand in ((first, 0), (first + 1, 2)):
        particles, tracks, calo, hits = _event_arrays(rng, event_id)
        deposits = calo.pop("total_energy")
        calo["energy"] = [energy * DEFAULT_CALIBRATION[region] for energy, region in zip(deposits, calo["detector"], strict=True)]
        hits["particle_ids"] = [[value] for value in hits.pop("particle_id")]
        del hits["time"]
        pfos = {
            "event_id": event_id,
            "pfo_id": list(range(n_cand)),
            "pdg": [-11, 22][:n_cand],
            "charge": [1, 0][:n_cand],
            "px": [2.0, -3.0][:n_cand],
            "py": [0.1, 1.2][:n_cand],
            "pz": [-0.5, 2.2][:n_cand],
            "energy": [3.0, 4.0][:n_cand],
        }
        for name, row in zip(TABLES, (particles, tracks, calo, hits, pfos), strict=True):
            rows[name].append(row)
    paths = {name: path / f"{name}.parquet" for name in rows}
    for name, filename in paths.items():
        table = pa.Table.from_pylist(rows[name])
        pq.write_table(table.replace_schema_metadata({b"table": TABLES[name].encode(), b"schema_version": SOURCE_SCHEMA}), filename)
    return paths


def test_tracker_truth_leaves_shared_hits_unassigned():
    hits = ak.Record({"particle_ids": [[8, 8], [8, 9], [], [12], [9]]})
    owners, shared = tracker_owners(hits, ak.Array([8, 9]))
    np.testing.assert_array_equal(owners, [8, -1, -1, -1, 9])
    assert shared == 1


def test_fixed_configs_cover_inventory_once():
    keys = [range_name(index) for index in range(N_RANGES)]
    plans = [config_ranges(keys, config) for config in range(1, 11)]
    assert [key for plan in plans for key in plan["train"]] == keys[:1152]
    assert [key for plan in plans for key in plan["test"]] == keys[1152:]


def test_corrected_stage_uses_its_own_receipt(tmp_path, monkeypatch):
    pilot = tmp_path / "pilot"
    pilot.mkdir()
    old_receipt = pilot / "config-1.json"
    old_receipt.write_text("{}")
    args = SimpleNamespace(
        workspace=tmp_path,
        pilot=True,
        config=1,
        pilot_events=2,
        batch_ranges=3,
        workers=1,
        dry_run=False,
        validate_pilot=False,
        prune_parquet=False,
        tfds_scratch=None,
    )
    manifest = {"ranges": [range_name(index) for index in range(N_RANGES)]}
    converted_dirs = []
    monkeypatch.setattr(colliderml_v23, "run_batches", lambda args, root, selected, manifest, output_dir, *rest: converted_dirs.append(output_dir))
    monkeypatch.setattr(colliderml_v23, "build_views", lambda *args: {"outputs": {}, "events": {"train": 4, "test": 2}})

    colliderml_v23.run_stage(args, manifest)

    build = pilot / f"build-{TFDS_VERSION}"
    assert converted_dirs == [build / "parquet" / "1"]
    assert (build / "config-1.json").is_file()
    assert old_receipt.read_text() == "{}"


def test_only_duplicate_configs_are_locked(tmp_path, monkeypatch):
    (tmp_path / "manifest.json").touch()
    monkeypatch.setattr(colliderml_v23, "read_manifest", lambda path: {})
    processed = []
    monkeypatch.setattr(colliderml_v23, "run_stage", lambda args, manifest: processed.append(args.config))

    with (tmp_path / ".config-1.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        monkeypatch.setattr(sys, "argv", ["v23", str(tmp_path), "1"])
        with pytest.raises(SystemExit, match="2"):
            colliderml_v23.main()
        monkeypatch.setattr(sys, "argv", ["v23", str(tmp_path), "2"])
        colliderml_v23.main()

    assert processed == [2]


def test_download_resumes_after_interruption_and_504(tmp_path, monkeypatch):
    table_name = TABLES["particles"]
    table = pa.table({"event_id": np.arange(colliderml_v23.EVENTS_PER_RANGE)})
    table = table.replace_schema_metadata({b"table": table_name.encode(), b"schema_version": SOURCE_SCHEMA})
    buffer = pa.BufferOutputStream()
    pq.write_table(table, buffer)
    payload = buffer.getvalue().to_pybytes()
    offset = len(payload) // 2
    ranges = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            ranges.append(self.headers.get("Range"))
            if len(ranges) == 1:
                status, length, body = 200, len(payload), payload[:offset]
            elif len(ranges) == 2:
                status, length, body = 504, 0, b""
            else:
                status, length, body = 206, len(payload) - offset, payload[offset:]
            self.send_response(status)
            self.send_header("Content-Length", str(length))
            if status == 206:
                self.send_header("Content-Range", f"bytes {offset}-{len(payload) - 1}/{len(payload)}")
            self.end_headers()
            self.wfile.write(body)

    delays = []
    monkeypatch.setattr(colliderml_v23, "sleep", delays.append)
    destination = tmp_path / "particles.parquet"
    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            colliderml_v23.download(f"http://127.0.0.1:{server.server_port}/particles.parquet", destination, table_name)
        finally:
            server.shutdown()
            thread.join()

    assert ranges == [None, f"bytes={offset}-", f"bytes={offset}-"]
    assert delays == [5, 10]
    assert destination.read_bytes() == payload
    assert not destination.with_suffix(".part").exists()


@pytest.mark.parametrize(("status", "expected_delays"), [("504", [5, 10]), ("404", [])])
def test_download_failure_keeps_partial(tmp_path, monkeypatch, status, expected_delays):
    destination = tmp_path / "particles.parquet"
    partial = destination.with_suffix(".part")
    partial.write_bytes(b"partial Parquet file")
    delays = []
    monkeypatch.setattr(colliderml_v23, "DOWNLOAD_ATTEMPTS", 3)
    monkeypatch.setattr(colliderml_v23, "sleep", delays.append)
    monkeypatch.setattr(subprocess, "run", lambda command, **kwargs: subprocess.CompletedProcess(command, 22, stdout=status))

    with pytest.raises(RuntimeError, match=f"HTTP {status}"):
        colliderml_v23.download("https://example.test/particles.parquet", destination, TABLES["particles"])

    assert delays == expected_delays
    assert partial.read_bytes() == b"partial Parquet file"
    assert not destination.exists()


@pytest.mark.parametrize("use_scratch", [False, True])
def test_v23_conversion_builds_identical_event_baselines_in_both_views(tmp_path, use_scratch):
    from mlpf.model.PFDataset import Collater, PFDataset

    keys = {"train": [range_name(0)], "test": [range_name(1152)]}
    output_dir = tmp_path / "parquet"
    metadata = {b"mlpf.v23_manifest": b"v23-test-manifest", b"mlpf.v23_calo_cell_energy": CALO_CELL_ENERGY.encode()}
    for split, shards in keys.items():
        key = shards[0]
        first = int(key.split("-")[0])
        paths = make_v23_shard(tmp_path / split, first)
        output = converted_path(output_dir, key)
        convert(f"{first:07d}-{first + 1:07d}", paths, output, 2, metadata)
        input_cells = ak.from_parquet(paths["calo_hits"], columns=["energy"])
        converted = ak.from_parquet(output, columns=["X_hit_calo", "X_cluster", "hit_to_cluster"])
        for source, event in zip(input_cells, converted, strict=True):
            energies = ak.to_numpy(source["energy"])
            np.testing.assert_allclose(ak.to_numpy(event["X_hit_calo"])[:, 5], energies)
            clusters = ak.to_numpy(event["X_cluster"])
            assignments = ak.to_numpy(event["hit_to_cluster"])
            clustered = assignments >= 0
            expected = np.bincount(assignments[clustered], weights=energies[clustered], minlength=len(clusters))
            np.testing.assert_allclose(clusters[:, 5], expected, rtol=1e-6, atol=1e-6)
        with pytest.raises(ValueError, match="event_id column disagrees"):
            next(iter_events(paths, first + 1, first + 2))

    scratch = None
    if use_scratch:
        scratch = tmp_path / "scratch"
        scratch.mkdir()
    receipt = build_views(tmp_path, output_dir, 1, keys, 2, metadata, scratch)
    if use_scratch:
        assert not list(scratch.iterdir())
        assert build_views(tmp_path, output_dir, 1, keys, 2, metadata, scratch) == receipt
    assert receipt["events"] == {"train": 2, "test": 2}
    assert TFDS_VERSION == "2.0.0"
    assert set(receipt["outputs"]) == {"colliderml_ttbar_full", "colliderml_ttbar_nopu_pf"}
    examples = []
    for name in receipt["outputs"]:
        assert Path(receipt["outputs"][name]) == tmp_path / "tfds" / name / "1" / TFDS_VERSION
        dataset = PFDataset(tmp_path / "tfds", f"{name}/1:{TFDS_VERSION}", "test", sort=True, pad_to_multiple=32)
        samples = sorted((dataset.ds[index] for index in range(len(dataset))), key=lambda sample: sample["event_id"])
        assert [len(sample["ycand"]) for sample in samples] == [0, 2]
        batch = Collater(["X", "ycand"], [])(samples)
        assert list(batch.ycand.shape) == [2, 2, 14]
        assert batch.ycand_event_particles.all()
        examples.append(samples)
    np.testing.assert_array_equal(examples[0][1]["ycand"], examples[1][1]["ycand"])
    np.testing.assert_array_equal(examples[1][1]["ycand"][:, 0], [4, 3])


def test_v23_inference_keeps_more_pfos_than_inputs(tmp_path):
    import torch

    from mlpf.conf import Dataset, OutputMode
    from mlpf.jet_utils import get_jet_config
    from mlpf.model.inference import predict_one_batch
    from mlpf.model.PFDataset import PFBatch
    from mlpf.model.utils import unpack_target

    particles = torch.zeros(1, 2, 14)
    particles[0, :, 0] = torch.tensor([1, 3])
    particles[0, :, 2] = torch.tensor([10.0, 20.0])
    particles[0, :, 6] = particles[0, :, 2]
    particles[0, 0, 5] = particles[0, 1, 4] = 1.0
    target = particles[:, :1].clone()
    target[..., [2, 6]] = target[..., [2, 6]].log()
    model = SimpleNamespace(output_mode=OutputMode.SET, predict_particles=lambda *args, **kwargs: unpack_target(particles[:, :1], None))
    batch = PFBatch(
        X=torch.ones(1, 1, 15),
        ytarget_set=target,
        ycand=particles,
        ycand_event_particles=torch.tensor([True]),
        genmet=torch.zeros(1),
        genjets=torch.zeros(1, 0, 4),
    )
    name = "colliderml_ttbar_full"
    output = tmp_path / "preds" / name
    output.mkdir(parents=True)
    predict_one_batch(None, model, 0, batch, "cpu", *get_jet_config(Dataset.COLLIDERML), tmp_path, "", name)
    result = ak.from_parquet(next(output.glob("*.parquet")))
    assert ak.to_list(result["particles"]["cand"]["pt"]) == [[10.0, 20.0]]


def test_migrate_v23_preserves_shards_and_existing_versions(tmp_path, monkeypatch):
    import tensorflow_datasets as tfds

    from mlpf.data.colliderml.release_v23 import SOURCE_URL
    from scripts.flatiron import migrate_colliderml_v23 as migration

    # One two-event range per split exercises the production manifest and receipt checks.
    for module in (colliderml_v23, migration):
        monkeypatch.setattr(module, "CONFIGS", 1)
        monkeypatch.setattr(module, "EVENTS_PER_RANGE", 2)
    monkeypatch.setattr(colliderml_v23, "N_RANGES", 2)
    manifest = {"source": SOURCE_URL, "ranges": {range_name(i): dict(TABLES) for i in range(2)}}
    colliderml_v23.write_json(tmp_path / "manifest.json", manifest)

    def make_inputs(args, root, selected, manifest, output_dir, event_limit, metadata):
        for split, keys in selected.items():
            first = int(keys[0].split("-")[0])
            convert(keys[0], make_v23_shard(root / split, first), converted_path(output_dir, keys[0]), event_limit, metadata)

    destination = tmp_path / "shared"
    with monkeypatch.context() as legacy:
        legacy.setattr(colliderml_v23, "TFDS_VERSION", "1.1.0")
        legacy.setattr(colliderml_v23, "run_batches", make_inputs)
        for builder in migration.BUILDERS:
            (destination / builder.name / "1" / "1.1.0").mkdir(parents=True)
            legacy.setattr(builder, "name", builder.name + "_v23")
            legacy.setattr(builder, "VERSION", tfds.core.Version("1.1.0"))
        legacy.setattr(sys, "argv", ["v23", str(tmp_path), "1", "--pilot-events", "2"])
        colliderml_v23.main()

    migration.migrate(tmp_path, destination, workers=2)
    for builder in migration.BUILDERS:
        source = tmp_path / "tfds" / (builder.name + "_v23") / "1" / "1.1.0"
        target = destination / builder.name / "1" / "2.0.0"
        assert (target.parent / "1.1.0").is_dir()
        assert (source / "metadata.json").read_bytes() == (target / "metadata.json").read_bytes()
        for shard in source.glob("*.array_record-*"):
            copy = target / shard.name.replace("_v23-", "-")
            assert not shard.samefile(copy)
            assert shard.read_bytes() == copy.read_bytes()
    with pytest.raises(FileExistsError):
        migration.migrate(tmp_path, destination, workers=2)
