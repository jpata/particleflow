import hashlib
import json
import subprocess
import tarfile
from contextlib import contextmanager
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace

import awkward as ak
import numpy as np
import pytest
import tensorflow_datasets as tfds
import uproot
from tensorflow_datasets.core.example_parser import ExampleParserNp

from mlpf.heptfds import key4hep_direct as direct
from mlpf.heptfds import key4hep_webdav
from mlpf.heptfds.edm4hep_utils import utils_idea
from mlpf.snakemake import key4hep_tfds as workflow
from scripts.tfds_webdav_client import WebDAVError
from tests.test_full_dataset import parquet_event


@pytest.mark.parametrize("full_version", ["1.1.0", "1.2.0"])
def test_paired_publish_trims_and_preserves_legacy_split(tmp_path, monkeypatch, full_version):
    root = tmp_path / "input"
    root.touch()
    full = direct.convert_event(parquet_event(), "cld")
    n_pandora_rows = len(full["X_track"]) + len(full["X_cluster"])
    x = np.zeros((n_pandora_rows, 19), dtype=np.float32)
    labels = np.zeros((n_pandora_rows, 14), dtype=np.float32)
    candidate = labels.copy()
    candidate[:, 0] = 2
    jets = np.empty((0, 4), dtype=np.float32)
    pf = {"X": x, "ytarget": labels, "ycand": candidate, "genmet": 1.0, "genjets": jets, "targetjets": jets}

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
            "full": {"builder_path": "mlpf/heptfds/cld_full/ttbar", "version": full_version, "config_ids": [1]},
        },
    }
    chunks = [tmp_path / "chunk1", tmp_path / "chunk2"]
    direct.encode_chunk(plan, {"roots": [[1, str(root)], [2, "broken"]], "failed": []}, chunks[0])
    direct.encode_chunk(plan, {"roots": [[3, str(root)], [4, str(root)]], "failed": []}, chunks[1])
    schema = direct.builder_for(plan["datasets"]["full"], 1, tmp_path).info.features
    with direct.record_reader(chunks[0] / "full.array_record") as reader:
        encoded = ExampleParserNp(schema.get_serialized_info()).parse_example(reader.read([0])[0])
    if full_version == "1.2.0":
        np.testing.assert_array_equal(encoded["ycand"], candidate)
    else:
        assert "ycand" not in encoded
    result = direct.publish_sample(plan, chunks, tmp_path / "tfds")
    assert result["failed_seeds"] == [2]
    assert result["events"][-3:] == [(4, i) for i in range(3)]
    assert result["seed_routing"] == {view: {"1": (1, "test"), "3": (1, "train"), "4": (1, "train")} for view in plan["datasets"]}
    assert direct.publish_sample(plan, chunks, tmp_path / "tfds") == result
    for path, counts in result["datasets"].items():
        assert counts == {"train": 13, "test": 10}
        builder = tfds.builder_from_directory(path)
        source = builder.as_data_source(split="test")
        assert [source[index]["genmet"] for index in range(len(source))] == list(range(10))
        if builder.name.endswith("_full") and full_version == "1.2.0":
            np.testing.assert_array_equal(source[0]["ycand"], candidate)
    for name in ("cld_edm_ttbar_pf/1:3.5.0", f"cld_edm_ttbar_full/1:{full_version}"):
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
    with tarfile.open(work / workflow.CHUNK_RECEIPTS_ARCHIVE) as archive:
        assert archive.getnames() == [f"chunks/{seed}/receipt.json" for seed in (1, 3, 4, 5)]
        assert json.load(archive.extractfile("chunks/5/receipt.json"))["events"][-1] == [5, 9]


def test_wave_with_no_success_stops(tmp_path, monkeypatch):
    def fail(*args):
        raise subprocess.CalledProcessError(1, ["snakemake"])

    monkeypatch.setattr(workflow, "snakemake", fail)
    with pytest.raises(subprocess.CalledProcessError):
        workflow.run_wave(None, None, tmp_path / "plan.json", {"1": 2}, {})
    assert not (tmp_path / "retired.json").exists()


def test_publish_preserves_receipts_before_starting_the_worker(tmp_path, monkeypatch):
    plan_path = tmp_path / "plan.json"
    settings = {"output_root": str(tmp_path / "tfds"), "scratch": str(tmp_path), "local_python": "python"}
    workflow.write_json(plan_path, settings)
    chunk = tmp_path / "chunks" / "1"
    chunk.mkdir(parents=True)
    receipt = {"events": [[1, 0]], "failed": []}
    workflow.write_json(chunk / "receipt.json", receipt)
    committed = tmp_path / "committed.json"
    workflow.write_json(committed, {"chunks": [str(chunk)], "failed_seeds": []})

    def run(*args, **kwargs):
        with tarfile.open(tmp_path / workflow.CHUNK_RECEIPTS_ARCHIVE) as archive:
            assert json.load(archive.extractfile("chunks/1/receipt.json")) == receipt
        raise subprocess.CalledProcessError(1, ["publish"])

    monkeypatch.setattr(workflow.subprocess, "run", run)
    with pytest.raises(subprocess.CalledProcessError):
        workflow.publish(plan_path, str(committed), tmp_path / "published.json")
    assert (chunk / "receipt.json").is_file()
    assert (tmp_path / workflow.CHUNK_RECEIPTS_ARCHIVE).is_file()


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


def direct_plan_args(detector, sample, **options):
    defaults = dict(
        events=1_000_000,
        configs=None,
        legacy_dir=None,
        legacy_only=False,
        scratch_dir=None,
        output_root=None,
        generation_image=None,
        local_python=None,
        chunk_runtime=480,
        seeds_per_job=None,
    )
    return SimpleNamespace(detector=detector, sample=sample, **{**defaults, **options})


@pytest.mark.parametrize("detector", ["cld", "clic", "ild", "idea"])
def test_saved_full_chunk_schema_is_reused_on_resume(tmp_path, monkeypatch, detector):
    spec = workflow.load_spec(workflow.REPO / "particleflow_spec.yaml")
    plan = workflow.make_plan(direct_plan_args(detector, "ttbar", clic_365=detector == "clic"), spec)
    assert plan["datasets"]["full"]["version"] == "1.2.0"
    saved = {
        **plan,
        "run_id": "original-campaign",
        "datasets": {**plan["datasets"], "full": {**plan["datasets"]["full"], "version": "1.1.0"}},
    }
    if detector == "ild":
        saved["datasets"]["pf"] = {**plan["datasets"]["pf"], "version": "0.3.0", "config_ids": [1]}
    workflow.write_json(tmp_path / "plan.json", saved)
    observed = []
    monkeypatch.setattr(workflow, "run_wave", lambda args, plan, *other: observed.append(plan["datasets"]["full"]["version"]))
    workflow.run_sample(SimpleNamespace(dry_run=True, wave_seeds=None), plan, tmp_path)
    assert observed == ["1.1.0"]
    if detector == "ild":
        assert plan["datasets"]["pf"] == saved["datasets"]["pf"]
    assert json.loads((tmp_path / "plan.json").read_text()) == saved


def test_fresh_campaign_allocates_disjoint_seeds_per_detector_and_sample(tmp_path):
    spec = workflow.load_spec(workflow.REPO / "particleflow_spec.yaml")
    allocations = []
    campaigns = [direct_plan_args(d, s) for d in workflow.DETECTORS for s in workflow.SAMPLES]
    campaigns += [direct_plan_args("clic", s, clic_365=True) for s in workflow.CLIC_365_SAMPLES]
    for args in campaigns:
        plan = workflow.make_plan(args, spec)
        assert plan["datasets"]["full"]["version"] == "1.2.0"
        full = direct.builder_for(plan["datasets"]["full"], 1, tmp_path)
        assert full.info.features["ycand"].shape == (None, 14)
        if args.detector == "ild":
            assert plan["datasets"]["pf"]["version"] == "0.4.0"
            assert plan["datasets"]["pf"]["config_ids"] == plan["datasets"]["full"]["config_ids"] == list(range(1, 11))
        start = workflow.seed_start(args.detector, args.sample, plan.get("cms_energy_gev"))
        assert plan["seed_range"] == [start, start]
        assert plan["legacy_post"] == {}
        assert plan["seed_scheme"] == workflow.INDEPENDENT_SEED_SCHEME
        blocks = [
            (start, start + workflow.SEEDS_PER_BLOCK),
            (start + workflow.RESERVE_SEED_OFFSET, start + workflow.RESERVE_SEED_OFFSET + workflow.SEEDS_PER_BLOCK),
            (start + workflow.CANARY_SEED_OFFSET, start + workflow.CANARY_SEED_OFFSET + 1),
        ]
        for block in blocks:
            workflow.check_chunk_seeds(plan, *block)
        allocations.extend(blocks)
        with pytest.raises(ValueError, match="outside the seed allocation"):
            workflow.check_chunk_seeds(plan, 300_000, 300_010)
        with pytest.raises(ValueError, match="outside the seed allocation"):
            workflow.check_chunk_seeds(plan, start + workflow.SEEDS_PER_BLOCK - 1, start + workflow.SEEDS_PER_BLOCK + 1)
    allocations.sort()
    assert all(left[1] <= right[0] for left, right in zip(allocations, allocations[1:]))


@pytest.mark.parametrize("sample,seed", [("ttbar", 20_500_000), ("ww_fullhad", 20_600_000), ("qq", 20_700_000)])
def test_clic_365_plan_uses_shared_365_cards_and_energy_qualified_builders(tmp_path, sample, seed):
    spec = workflow.load_spec(workflow.REPO / "particleflow_spec.yaml")
    plan = workflow.make_plan(direct_plan_args("clic", sample, clic_365=True), spec)
    old = workflow.make_plan(direct_plan_args("clic", sample), spec)
    assert plan["events"] == 1_000_000 and plan["events_per_seed"] == 10
    assert plan["process"] == spec["productions"]["cld"]["samples"][sample]["process_name"]
    assert plan["seed_range"] == [seed, seed]
    assert old["process"].endswith("_ecm380")
    assert plan["output_root"].endswith("events_1000000_ecm365/tfds")
    for view, version in (("pf", "3.5.0"), ("full", "1.2.0")):
        builder = direct.builder_for(plan["datasets"][view], 1, tmp_path)
        old_builder = direct.builder_for(old["datasets"][view], 1, tmp_path)
        assert builder.name.endswith(f"365_{view}") and builder.name != old_builder.name
        assert str(builder.version) == version and builder.info.metadata["cms_energy_gev"] == 365
        assert "365 GeV" in builder.info.description
        assert builder.info.features.get_serialized_info() == old_builder.info.features.get_serialized_info()


def test_old_campaign_requires_explicit_legacy_mode_to_resume(tmp_path, monkeypatch):
    spec = workflow.load_spec(workflow.REPO / "particleflow_spec.yaml")
    old = workflow.make_plan(direct_plan_args("ild", "qq", reuse_legacy_seeds=True), spec)
    assert old["seed_range"] == [500_000, 505_000]
    assert "seed_scheme" not in old and old["legacy_post"]
    for opts in ({"legacy_only": True}, {"legacy_dir": tmp_path / "old-root"}):
        explicit = workflow.make_plan(direct_plan_args("ild", "qq", **opts), spec)
        assert explicit["seed_range"] == old["seed_range"]

    workflow.write_json(tmp_path / "plan.json", {**old, "run_id": "old-run"})
    args = direct_plan_args("ild", "qq", dry_run=True, wave_seeds=10)
    fresh = workflow.make_plan(args, spec)
    with pytest.raises(ValueError, match="differ from the saved plan"):
        workflow.run_sample(args, fresh, tmp_path)
    assert json.loads((tmp_path / "plan.json").read_text())["run_id"] == "old-run"

    observed = []
    monkeypatch.setattr(workflow, "snakemake", lambda args, plan, path, config, target: observed.extend(config["chunks"]))
    workflow.run_sample(args, fresh, tmp_path / "new")
    assert observed == ["30200000", "30200010"]


@pytest.mark.parametrize("sample", workflow.SAMPLES)
def test_idea_200k_plans_use_candidate_full_schema_and_fresh_seeds(tmp_path, sample):
    spec = workflow.load_spec(workflow.REPO / "particleflow_spec.yaml")
    plan = workflow.make_plan(direct_plan_args("idea", sample, events=200_000), spec)
    assert plan["events"] == 200_000
    assert plan["events_per_seed"] == 10 and plan["seeds_per_job"] == 2
    assert plan["chunk_memory"] == 36_000 and plan["slurm_partition"] == "main"
    assert plan["seed_range"] == [workflow.seed_start("idea", sample)] * 2 and not plan["legacy_post"]
    assert plan["output_root"].endswith("/idea/v1.4.0/events_200000/tfds")
    for view, version in (("pf", "0.6.0"), ("full", "1.2.0")):
        builder = direct.builder_for(plan["datasets"][view], 1, tmp_path)
        assert str(builder.version) == version
        assert version in builder.RELEASE_NOTES
        assert "ycand" in builder.info.features
        assert builder.info.metadata["candidate_source"] == "target_oracle"


def test_idea_writes_oracle_candidates_from_the_same_event(tmp_path, monkeypatch):
    plan = workflow.make_plan(direct_plan_args("idea", "ttbar", configs=1), workflow.load_spec(workflow.REPO / "particleflow_spec.yaml"))
    plan.update(events=2, events_per_seed=1, run_id="native-idea")
    event = parquet_event()
    event.update(
        metadata_track_source=utils_idea.TRACK_SOURCE,
        metadata_track_collection=utils_idea.TRACK_COLLECTION,
        metadata_track_quality_policy=utils_idea.TRACK_QUALITY_POLICY,
        metadata_track_truth_policy=utils_idea.TRACK_TRUTH_POLICY,
        metadata_track_truth_min_purity=utils_idea.TRACK_TRUTH_MIN_PURITY,
        targetjet=np.empty((0, 4), dtype=np.float32),
    )
    for kind in ("track", "cluster"):
        event[f"ytarget_{kind}"] = np.zeros((len(event[f"X_{kind}"]), utils_idea.N_Y_FEATURES), dtype=np.float32)
        event[f"ytarget_{kind}"][:, 0] = 211 if kind == "track" else 22
    second_track = event["ytarget_track"].copy()
    second_track[:, 0] = 13
    rows = [event, {**event, "genmet": 2.0, "ytarget_track": second_track}]
    parquet = tmp_path / "idea.parquet"
    ak.to_parquet(direct.events_to_record(rows), parquet)
    full_builder = direct.builder_for(plan["datasets"]["full"], 1, tmp_path)
    expected = {float(event["genmet"]): event["ycand"] for _, event in full_builder._generate_examples([parquet])}
    np.testing.assert_array_equal(expected[1.0][:, 0], [1, 1, 3])
    np.testing.assert_array_equal(expected[2.0][:, 0], [5, 5, 3])

    sources = [tmp_path / f"{index}.root" for index in range(len(rows))]
    for source in sources:
        with uproot.recreate(source) as root:
            root["events"] = {"placeholder": np.zeros(1, dtype=np.int32)}
    monkeypatch.setattr(direct, "read_events", lambda source, detector: [(0, rows[int(Path(source).stem)])])
    chunk = tmp_path / "chunks" / "40000000"
    direct.encode_chunk(plan, {"roots": list(zip((40000000, 40000001), sources)), "failed": []}, chunk)
    publication = direct.publish_sample(plan, [chunk], tmp_path / "tfds")
    assert publication["events"] == [(40000000, 0), (40000001, 0)]
    for path in publication["datasets"]:
        dataset = tfds.builder_from_directory(path)
        assert dataset.info.metadata["candidate_source"] == "target_oracle"
        seen = set()
        for split in ("train", "test"):
            source = dataset.as_data_source(split=split)
            assert len(source) == 1
            event = source[0]
            met = float(event["genmet"])
            np.testing.assert_array_equal(event["ycand"], expected[met])
            seen.add(met)
        assert seen == set(expected)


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


def test_unlimited_resume_uses_frozen_array_manifest(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(workflow.subprocess, "run", lambda command, **kwargs: calls.append(command))
    args = SimpleNamespace(snakemake="snakemake", jobs="unlimited", detector="ild", executor="slurm", dry_run=False)
    plan_path = tmp_path / "plan.json"
    plan_path.touch()
    args.frozen_wave = tmp_path / "original-wave.json"
    workflow.write_json(args.frozen_wave, {"plan": str(plan_path), "chunks": {"1": 2, "2": 3, "3": 4}})
    with pytest.raises(ValueError, match="seed ranges"):
        workflow.frozen_chunks(args, plan_path, {"1": 2, "2": 4})
    chunks = workflow.frozen_chunks(args, plan_path, {"1": 2, "2": 3, "3": 4})
    receipt = tmp_path / "chunks" / "1" / "receipt.json"
    receipt.parent.mkdir(parents=True)
    receipt.touch()
    assert workflow.run_wave(args, {}, plan_path, chunks, {})
    command = calls[0]
    assert command[command.index("--jobs") + 1] == "unlimited"
    assert command[command.index("--scheduler") + 1] == "greedy"
    assert command[command.index("--slurm-array-jobs") + 1] == "produce_chunk"
    assert "--max-jobs-per-timespan" not in command
    config = Path(command[command.index("--configfile") + 1])
    assert config.parent == tmp_path / "wave-configs"
    assert json.loads(config.read_text())["chunks"] == {"2": 3, "3": 4}

    # Reuse the exact manifest on restart, then leave it intact for older
    # workers when some of those chunks are complete or a top-up is needed.
    mtime = config.stat().st_mtime_ns
    assert workflow.run_wave(args, {}, plan_path, chunks, {})
    assert calls[-1] == command and config.stat().st_mtime_ns == mtime
    assert workflow.run_wave(args, {}, plan_path, {"5": 6, "6": 7}, {})
    assert calls[-1] != command
    assert json.loads(config.read_text())["chunks"] == {"2": 3, "3": 4}


@pytest.mark.parametrize("jobs", [20, "unlimited"])
def test_individual_slurm_jobs_can_freeze_their_manifest_and_skip_receipts(tmp_path, monkeypatch, jobs):
    calls = []
    monkeypatch.setattr(workflow.subprocess, "run", lambda command, **kwargs: calls.append(command))
    args = SimpleNamespace(
        snakemake="snakemake", jobs=jobs, freeze_waves=True, no_slurm_arrays=True, detector="idea", executor="slurm", dry_run=False
    )
    plan_path = tmp_path / "plan.json"
    plan_path.touch()
    done = tmp_path / "chunks" / "40000000"
    done.mkdir(parents=True)
    (done / "receipt.json").touch()
    chunks = {"40000000": 40000002, "40000002": 40000004}
    assert workflow.run_wave(args, {}, plan_path, chunks, {})
    command = calls[0]
    assert command[command.index("--jobs") + 1] == str(jobs)
    assert command[command.index("--scheduler") + 1] == "greedy"
    assert "--slurm-array-jobs" not in command
    assert command[command.index("--max-jobs-per-timespan") + 1] == "5/1s"
    manifest = Path(command[command.index("--configfile") + 1])
    assert manifest.parent == tmp_path / "wave-configs"
    assert json.loads(manifest.read_text())["chunks"] == {"40000002": 40000004}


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


def test_buffered_generation_continues_through_failed_stageout(tmp_path, monkeypatch):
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

    def failing_upload(*args, ignore_pause=False):
        assert ignore_pause
        raise WebDAVError("endpoint unavailable")

    monkeypatch.setattr(workflow, "generate_chunk", generate)
    monkeypatch.setattr(key4hep_webdav, "upload_chunk", failing_upload)
    key4hep_webdav.upload_failure(tmp_path)
    first = tmp_path / "chunks" / "400000"
    second = first.with_name("400001")
    workflow.run_chunk(plan, 400000, 400001, first, mode="buffer")
    with pytest.raises(WebDAVError, match="unavailable"):
        workflow.run_chunk(plan, 400000, 400001, first, mode="stageout")
    workflow.run_chunk(plan, 400001, 400002, second, mode="buffer")
    assert generated == [400000, 400001]
    assert not first.exists()
    assert len(list((tmp_path / "webdav-pending").glob("*/*.array_record"))) == 4

    def successful_upload(*args, ignore_pause=False):
        assert ignore_pause
        return records

    monkeypatch.setattr(key4hep_webdav, "upload_chunk", successful_upload)
    workflow.run_chunk(plan, 400000, 400001, first, mode="stageout")
    workflow.run_chunk(plan, 400001, 400002, second, mode="stageout")
    assert generated == [400000, 400001]
    assert not list((tmp_path / "webdav-pending").glob("*/*.array_record"))
    assert json.loads((first / "receipt.json").read_text())["webdav_records"] == records
    assert json.loads((second / "receipt.json").read_text())["webdav_records"] == records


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
