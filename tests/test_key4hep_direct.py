import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
import tensorflow_datasets as tfds

from mlpf.heptfds import key4hep_direct as direct
from mlpf.snakemake import key4hep_tfds as workflow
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
