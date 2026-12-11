import hashlib
import json
import subprocess
from contextlib import contextmanager
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace

import numpy as np
import pytest
import tensorflow_datasets as tfds

from mlpf.heptfds import key4hep_direct as direct
from mlpf.heptfds import key4hep_webdav
from mlpf.snakemake import key4hep_tfds as workflow
from scripts.tfds_webdav_client import WebDAVError
from tests.test_full_dataset import parquet_event


def test_paired_publish_trims_and_preserves_legacy_split(tmp_path, monkeypatch):
    root = tmp_path / "input"
    root.touch()
    full = direct.convert_event(parquet_event(), "cld")
    x = np.zeros((1, 19), dtype=np.float32)
    labels = np.zeros((1, 14), dtype=np.float32)
    jets = np.empty((0, 4), dtype=np.float32)
    pf = {"X": x, "ytarget": labels, "ycand": labels, "genmet": 1.0, "genjets": jets, "targetjets": jets}

    def examples(source, detector, count):
        assert detector == "cld" and count == 10
        if source == "broken":
            raise direct.InvalidRoot("bad ROOT")
        for index in range(10):
            yield index, {**pf, "genmet": float(index)}, {**full, "genmet": float(index)}

    monkeypatch.setattr(direct, "paired_examples", examples)
    monkeypatch.setattr(direct, "legacy_splits", lambda plan, view: {1: "test"})
    plan = {
        "detector": "cld",
        "events": 23,
        "events_per_seed": 10,
        "run_id": "test-run",
        "datasets": {
            "pf": {"builder_path": "mlpf/heptfds/cld_pf_edm4hep/ttbar", "version": "3.5.0", "config_ids": [1]},
            "full": {"builder_path": "mlpf/heptfds/cld_full/ttbar", "version": "1.1.0", "config_ids": [1]},
        },
    }
    chunks = [tmp_path / "chunk1", tmp_path / "chunk2"]
    direct.encode_chunk(plan, {"roots": [[1, str(root)], [2, "broken"]], "failed": []}, chunks[0])
    direct.encode_chunk(plan, {"roots": [[3, str(root)], [4, str(root)]], "failed": []}, chunks[1])
    result = direct.publish_sample(plan, chunks, tmp_path / "tfds")
    assert result["failed_seeds"] == [2]
    assert result["events"][-3:] == [(4, i) for i in range(3)]
    assert direct.publish_sample(plan, chunks, tmp_path / "tfds") == result
    for path, counts in result["datasets"].items():
        assert counts == {"train": 13, "test": 10}
        builder = tfds.builder_from_directory(path)
        source = builder.as_data_source(split="test")
        assert [source[index]["genmet"] for index in range(len(source))] == list(range(10))
    for name in ("cld_edm_ttbar_pf/1:3.5.0", "cld_edm_ttbar_full/1:1.1.0"):
        assert tfds.builder(name, data_dir=tmp_path / "tfds").info.splits["train"].num_examples == 13
    assert not list(tmp_path.rglob("*.parquet"))


def test_resume_and_replace_failed_allocation(tmp_path, monkeypatch):
    work = tmp_path / "work"
    output = tmp_path / "tfds"
    detector = "cld"
    plan = {
        "detector": detector,
        "sample": "ttbar",
        "events": 30,
        "events_per_seed": 10,
        "seed_range": [1, 3],
        "legacy_only": False,
        "seeds_per_job": 1,
    }
    args = SimpleNamespace(dry_run=False, wave_seeds=None)
    requested = []

    def run_snakemake(args, plan, plan_path, config, target):
        requested.append(target)
        if target == "published.json":
            committed = json.loads(Path(config["committed"]).read_text())
            assert committed["failed_seeds"] == [2]
            assert [Path(path).name for path in committed["chunks"]] == ["1", "3", "4", "5"]
            output.mkdir()
            (output / "dataset_info.json").touch()
            workflow.write_json(work / target, {"datasets": {str(output): {"train": 20, "test": 10}}})
            return
        for seed in config["chunks"]:
            if seed == "2":
                continue
            chunk = work / "chunks" / seed
            chunk.mkdir(parents=True)
            workflow.write_json(chunk / "receipt.json", {"events": [[int(seed), i] for i in range(10)], "failed": []})
        if "2" in config["chunks"]:
            raise subprocess.CalledProcessError(1, ["snakemake"])

    monkeypatch.setattr(workflow, "snakemake", run_snakemake)
    workflow.run_sample(args, plan, work)
    workflow.run_sample(args, plan.copy(), work)
    assert requested == ["wave", "wave", "published.json"]
    assert not (work / "chunks").exists()


def test_wave_with_no_success_stops(tmp_path, monkeypatch):
    def fail(*args):
        raise subprocess.CalledProcessError(1, ["snakemake"])

    monkeypatch.setattr(workflow, "snakemake", fail)
    with pytest.raises(subprocess.CalledProcessError):
        workflow.run_wave(None, None, tmp_path / "plan.json", {"1": 2}, {})
    assert not (tmp_path / "retired.json").exists()


def test_exhausted_nominal_block_uses_disjoint_reserve(tmp_path, monkeypatch):
    plan = {
        "detector": "cld",
        "sample": "ttbar",
        "events": 30,
        "events_per_seed": 10,
        "seed_range": [300000, 300001],
        "legacy_only": False,
        "seeds_per_job": 1,
    }
    waves = []

    def run_snakemake(args, plan, plan_path, config, target):
        if target == "published.json":
            return
        waves.append(list(config["chunks"]))
        for seed in config["chunks"]:
            chunk = tmp_path / "chunks" / seed
            chunk.mkdir(parents=True)
            events = [] if seed == "300001" else [[int(seed), i] for i in range(10)]
            workflow.write_json(chunk / "receipt.json", {"events": events, "failed": [] if events else [int(seed)]})

    monkeypatch.setattr(workflow, "SEEDS_PER_BLOCK", 3)
    monkeypatch.setattr(workflow, "snakemake", run_snakemake)
    workflow.run_sample(SimpleNamespace(dry_run=False, wave_seeds=None), plan, tmp_path)
    assert waves == [["300000", "300001", "300002"], ["1300000", "1300001"]]


def test_generation_retries_the_seed_and_uses_scratch(tmp_path, monkeypatch):
    plan = {
        "process": "p8_ee_ttbar_ecm365",
        "events_per_seed": 10,
        "gen_image": "generation.sif",
        "gen_script": "run_sim.sh",
        "gen_environment": {"KEY4HEP_RELEASE": "2026-04-08"},
    }
    calls = []

    def run(command, **kwargs):
        variables = dict(item.split("=", 1) for item in command if "=" in item)
        assert variables["NEV"] == "10"
        assert command[-2:] == [plan["process"], "42"]
        work = Path(variables["WORKDIR"])
        assert work.parent == tmp_path and not any(work.iterdir())
        (work / "intermediate").touch()
        calls.append(command)
        if len(calls) == 1:
            raise subprocess.CalledProcessError(1, command)
        destination = Path(variables["OUTDIR"]) / plan["process"] / "root"
        destination.mkdir(parents=True)
        (destination / "seed.root").touch()

    monkeypatch.setattr(workflow, "apptainer", lambda *args: ["apptainer"])
    monkeypatch.setattr(workflow.subprocess, "run", run)
    result = workflow.generate_seed(plan, 42, tmp_path, "seed.root")
    assert result.is_file() and result.is_relative_to(tmp_path)
    assert len(calls) == 2 and not (tmp_path / "gen-42").exists()


def test_lumi_generation_uses_the_offline_entry_point(tmp_path, monkeypatch):
    plan = {"lumi": True, "detector": "cld", "process": "p8_ee_WW_fullhad_ecm365", "events_per_seed": 10, "gen_image": "offline.sif"}

    def run(command, **kwargs):
        assert command[:2] == ["singularity", "run"]
        assert f"{tmp_path}:/job" in command
        assert command[-7:] == ["offline.sif", "generate", "cld", plan["process"], "42", "/job/root", "10"]
        destination = tmp_path / "root" / plan["process"] / "root"
        destination.mkdir(parents=True)
        (destination / "seed.root").touch()

    monkeypatch.setattr(workflow.subprocess, "run", run)
    assert workflow.generate_seed(plan, 42, tmp_path, "seed.root").is_file()
    assert set(tmp_path.iterdir()) == {tmp_path / "root"}


def test_lumi_packs_the_chunk_jobs_below_the_worker_cap(tmp_path, monkeypatch):
    jobs = []
    monkeypatch.setattr(workflow.subprocess, "run", lambda command, **kwargs: jobs.append(command))
    args = SimpleNamespace(snakemake="snakemake", jobs=256, detector="cld", executor="slurm", dry_run=True)
    plan = {"lumi": True, "slurm_partition": "standard"}
    chunks = {str(seed): seed + 10 for seed in range(400000, 402510, 10)}
    workflow.snakemake(args, plan, tmp_path / "plan.json", {"chunks": chunks}, "wave")
    command = jobs[0]
    assert command.count("--jobs") == 1
    assert command[command.index("--jobs") + 1] == "5"
    packs = json.loads((tmp_path / "snakemake.json").read_text())["packs"]
    assert [len(pack) for pack in packs.values()] == [50, 50, 50, 50, 50, 1]
    assert [tuple(member) for pack in packs.values() for member in pack] == list(chunks.items())


def test_webdav_packs_fit_small_and_use_a_minute_between_status_checks(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(workflow.subprocess, "run", lambda command, **kwargs: calls.append(command))
    args = SimpleNamespace(snakemake="snakemake", jobs=200, detector="cld", executor="slurm", dry_run=True)
    plan = {"lumi": True, "slurm_partition": "small", "webdav": {}}
    chunks = {str(seed): seed + 10 for seed in range(400000, 402510, 10)}
    workflow.snakemake(args, plan, tmp_path / "plan.json", {"chunks": chunks}, "wave")
    command = calls[0]
    assert command[command.index("--jobs") + 1] == "8"
    assert command[command.index("--seconds-between-status-checks") + 1] == "60"
    assert "--keep-going" not in command
    packs = json.loads((tmp_path / "snakemake.json").read_text())["packs"]
    assert max(map(len, packs.values())) == 25


def test_failed_upload_stops_new_generation_and_preserves_pending_chunk(tmp_path, monkeypatch):
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"webdav": {}}))
    generated = []
    records = {view: {"size": 6} for view in key4hep_webdav.RECORD_VIEWS}

    def generate(_, plan_path, start, stop, output):
        generated.append(start)
        output.mkdir(parents=True)
        (output / "receipt.json").write_text(json.dumps({"events": [[start, 0]], "failed": []}))
        for view in records:
            (output / f"{view}.array_record").write_bytes(b"record")

    def upload(*args):
        raise WebDAVError("endpoint unavailable")

    monkeypatch.setattr(workflow, "generate_chunk", generate)
    monkeypatch.setattr(key4hep_webdav, "upload_chunk", upload)
    output = tmp_path / "chunks" / "400000"
    with pytest.raises(WebDAVError, match="unavailable"):
        workflow.run_chunk(plan, 400000, 400010, output)
    assert not output.exists()
    assert len(list((tmp_path / "webdav-pending").glob("*/*.array_record"))) == 2
    with pytest.raises(RuntimeError, match="uploads stopped"):
        workflow.run_chunk(plan, 400010, 400020, output.with_name("400010"))

    key4hep_webdav.upload_failure(tmp_path, reset=True)
    monkeypatch.setattr(key4hep_webdav, "upload_chunk", lambda *args: records)
    workflow.run_chunk(plan, 400000, 400010, output)
    assert generated == [400000]
    assert list(output.iterdir()) == [output / "receipt.json"]
    assert json.loads((output / "receipt.json").read_text())["webdav_records"] == records


def test_readback_verifies_sha256_and_cleans_local_cache(tmp_path):
    chunk = Path("400000")
    plan = {"run_id": "test-run"}
    body = b"ArrayRecord bytes"
    receipt = {"webdav_records": {"pf": {"size": len(body), "sha256": hashlib.sha256(body).hexdigest()}}}

    @contextmanager
    def request(method, url, expected, *, stream):
        assert method == "GET" and expected == (200,) and stream
        assert url.endswith("/test-run/400/400000-pf.array_record")
        yield object()

    client = SimpleNamespace(root="https://example.test", attempts=1, request=request, blocks=lambda *_: [body])
    with key4hep_webdav.cached_record(client, tmp_path, plan, chunk, "pf", receipt) as path:
        assert path.read_bytes() == body
    assert not list(tmp_path.iterdir())
    client.blocks = lambda *_: [b"!" * len(body)]
    with (
        pytest.raises(WebDAVError, match="verification failed"),
        key4hep_webdav.cached_record(client, tmp_path, plan, chunk, "pf", receipt),
    ):
        pytest.fail("A corrupt ArrayRecord must never be exposed to the publisher")
    assert not list(tmp_path.iterdir())


def test_webdav_starts_with_one_pack_before_the_main_waves(tmp_path, monkeypatch):
    observed = []
    monkeypatch.setattr(workflow, "snakemake", lambda args, plan, path, config, target: observed.extend(config["chunks"]))
    args = SimpleNamespace(dry_run=True, wave_seeds=25000)
    plan = {
        "detector": "cld",
        "sample": "ww_fullhad",
        "events": 1_000_000,
        "events_per_seed": 10,
        "seed_range": [400000, 450000],
        "legacy_only": False,
        "seeds_per_job": 10,
        "webdav": {"initial_wave_seeds": 250},
    }
    workflow.run_sample(args, plan, tmp_path)
    assert observed == [str(seed) for seed in range(400000, 400250, 10)]


def test_local_final_eviction_requires_verified_webdav_and_run_ownership(tmp_path):
    output = tmp_path / "tfds" / "dataset" / "1" / "1.1.0"
    output.mkdir(parents=True)
    metadata = output / "metadata.json"
    plan = {"output_root": str(tmp_path / "tfds"), "run_id": "test-run", "webdav": {"evict_local_tfds": True}}
    counts = {"train": 10, "test": 10}
    receipt = {"datasets": {str(output): counts}}
    with pytest.raises(ValueError, match="verified WebDAV"):
        workflow.finish_publication(plan, tmp_path, receipt)
    receipt["webdav_datasets"] = {"https://example.test/tfds/1/1.1.0": counts}
    metadata.write_text(json.dumps({"key4hep_run_id": "other-run"}))
    with pytest.raises(ValueError, match="not owned"):
        workflow.finish_publication(plan, tmp_path, receipt)
    assert output.exists()
    metadata.write_text(json.dumps({"key4hep_run_id": "test-run"}))
    assert workflow.finish_publication(plan, tmp_path, receipt) == receipt["webdav_datasets"]
    assert not output.exists()
    workflow.finish_publication(plan, tmp_path, receipt)


def test_lumi_pack_runs_missing_chunks_concurrently(tmp_path, monkeypatch):
    completed = tmp_path / "chunks/400000"
    completed.mkdir(parents=True)
    (completed / "receipt.json").write_text("{}")
    barrier = Barrier(2, timeout=5)

    def run_chunk(plan_path, start, stop, output):
        assert start in (400010, 400020)
        barrier.wait()
        output.mkdir()
        (output / "receipt.json").write_text("{}")

    monkeypatch.setattr(workflow, "run_chunk", run_chunk)
    chunks = [["400000", 400010], ["400010", 400020], ["400020", 400030]]
    output = tmp_path / "packs/400000-400020.json"
    workflow.run_pack(tmp_path / "plan.json", chunks, output, 2)
    assert [path.parent.name for path in sorted(tmp_path.glob("chunks/*/receipt.json"))] == ["400000", "400010", "400020"]
    assert json.loads(output.read_text())["chunks"] == ["400000", "400010", "400020"]


def test_one_wave_covers_the_target_and_resumes_a_plan_with_a_wave_size(tmp_path, monkeypatch):
    plan = {"detector": "cld", "sample": "ttbar", "events": 40, "events_per_seed": 10, "seed_range": [1, 3], "legacy_only": False, "seeds_per_job": 1}
    workflow.write_json(tmp_path / "plan.json", {**plan, "wave_seeds": 2, "run_id": "saved"})
    saved = (tmp_path / "plan.json").read_text()
    waves = []

    def run_snakemake(args, plan, plan_path, config, target):
        if target == "published.json":
            return
        waves.append(list(config["chunks"]))
        for seed in config["chunks"]:
            chunk = tmp_path / "chunks" / seed
            chunk.mkdir(parents=True)
            workflow.write_json(chunk / "receipt.json", {"events": [[int(seed), i] for i in range(10)], "failed": []})

    monkeypatch.setattr(workflow, "snakemake", run_snakemake)
    workflow.run_sample(SimpleNamespace(dry_run=False, wave_seeds=None), plan, tmp_path)
    assert waves == [["1", "2", "3", "4"]]
    assert (tmp_path / "plan.json").read_text() == saved
