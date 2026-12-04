import hashlib
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def topup(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "lumi-gen"))
    import topup_100k

    monkeypatch.setattr(topup_100k, "scratch_root", lambda workspace, account: tmp_path)
    return topup_100k


@pytest.fixture
def image(tmp_path):
    image = tmp_path / "key4hep.sif"
    image.write_bytes(b"image")
    image.with_suffix(".sif.sha256").write_text(f"{hashlib.sha256(b'image').hexdigest()}  {image.name}\n")
    return image


def test_topup_plan_is_disjoint_from_baseline(topup, image, tmp_path):
    workspace = tmp_path / "run-100k"
    topup.main(["plan", str(workspace), "--image", str(image)])
    manifest = topup.load_run(workspace)
    assert manifest["baseline_events_per_sample_assumed"] == 50_000
    assert manifest["target_events_per_sample"] == 100_000
    assert len(manifest["waves"]) == 1_500
    assert sum(wave["shards"] for wave in manifest["waves"].values()) == 75_000
    by_sample = {}
    for name, wave in manifest["waves"].items():
        rows = topup.read_json(workspace / "waves" / f"{name}.json")
        assert len(rows) == 50 and all(events == 10 for _, _, events in rows)
        key = (wave["detector"], wave["sample"])
        by_sample.setdefault(key, []).extend(seed for _, seed, _ in rows)
    assert set(by_sample) == {(detector, sample) for detector in topup.DETECTORS for sample in topup.SAMPLES}
    for (_, sample), seeds in by_sample.items():
        start = (topup.SAMPLES.index(sample) + 3) * 100_000 + 5_000
        assert seeds == list(range(start, start + 5_000))
    image.write_bytes(b"changed image")
    with pytest.raises(ValueError, match="image changed"):
        topup.check_image(manifest)


@pytest.fixture
def planned_run(topup, image, tmp_path):
    workspace = tmp_path / "run"
    stat = image.stat()
    waves = {
        name: {"detector": "cld", "sample": "ttbar", "memory_mib": 2800, "shards": 4} for name in ("wave1", "wave2")
    }
    manifest = {
        "mode": "topup-100k",
        "run_id": "test",
        "account": topup.ACCOUNT,
        "image": str(image),
        "image_stat": [stat.st_size, stat.st_mtime_ns],
        "waves": waves,
        "shards_per_task": 2,
    }
    topup.write_json(workspace / "manifest.json", manifest)
    for offset, name in enumerate(waves):
        rows = [["process", 305000 + 10 * offset + seed, 10] for seed in range(4)]
        topup.write_json(workspace / "waves" / f"{name}.json", rows)
    args = SimpleNamespace(
        workspace=workspace,
        execute=False,
        max_active_tasks=2,
        max_open_waves=1,
        max_attempts=2,
        min_free_gib=256,
        min_free_files=100_000,
    )
    return args, manifest


def test_submission_checks_global_slots_quota_and_open_waves(topup, planned_run, monkeypatch, capsys):
    args, manifest = planned_run
    active = [("1", "N/A", "RUNNING", "other-project-task")]
    monkeypatch.setattr(topup, "queue", lambda account: active)
    monkeypatch.setattr(topup, "quota_remaining", lambda workspace: (1024**4, 500_000))
    observed = []

    def command(*argv):
        observed.append(argv)
        intent = topup.read_json(args.workspace / "dispatch" / "wave1.json")[-1]
        assert set(intent) == {"name", "since", "tasks"}
        return "42;cluster\n"

    monkeypatch.setattr(topup, "command", command)
    topup.submit(args, manifest)
    assert "No wave eligible" in capsys.readouterr().out
    active.clear()
    topup.submit(args, manifest)
    preview = capsys.readouterr().out
    assert "--array=0,1" in preview and "--partition=small" in preview
    assert not observed and not (args.workspace / "dispatch").exists()

    args.execute = True
    with monkeypatch.context() as quota:
        quota.setattr(topup, "quota_remaining", lambda workspace: (1024**4, 20_000))
        with pytest.raises(ValueError, match="scratch admission paused"):
            topup.submit(args, manifest)
        assert not observed
    topup.submit(args, manifest)
    attempt = topup.read_json(args.workspace / "dispatch" / "wave1.json")[0]
    assert attempt["job_id"] == "42"
    assert observed[0][0] == "sbatch"
    active.append(("42", "0", "RUNNING", attempt["name"]))
    topup.submit(args, manifest)
    assert len(observed) == 1
    capsys.readouterr()
    active.clear()
    topup.write_json(args.workspace / "staging" / "wave1" / "manifest-receipt.json", {"verified": True})
    args.execute = False
    topup.submit(args, manifest)
    assert "--job-name=k4100-test-wave2-1" in capsys.readouterr().out


def test_retries_only_missing_groups_after_terminal_accounting(topup, planned_run, monkeypatch, capsys):
    args, manifest = planned_run
    attempt = {"name": "old-name", "since": "2026-11-30T09:00:00", "tasks": [0, 1], "job_id": "42"}
    topup.write_json(args.workspace / "dispatch" / "wave1.json", [attempt])
    _, _, shards = topup.load_wave(args.workspace, "wave1")
    for shard in shards[:2]:
        shard.ready_dir(args.workspace).mkdir(parents=True)
    monkeypatch.setattr(topup, "queue", lambda account: [])
    monkeypatch.setattr(topup, "quota_remaining", lambda workspace: (1024**4, 500_000))
    records = ["42_0|COMPLETED|old-name\n"]
    monkeypatch.setattr(topup, "command", lambda *argv: "".join(records))
    args.max_open_waves = 2
    topup.submit(args, manifest)
    assert "task slots are reserved" in capsys.readouterr().out
    records.append("42_1|CANCELLED by 123|old-name\n")
    topup.submit(args, manifest)
    assert "--array=1 " in capsys.readouterr().out
    args.max_attempts = 1
    with pytest.raises(ValueError, match="unfinished shards"):
        topup.submit(args, manifest)

    del attempt["job_id"]
    topup.write_json(args.workspace / "dispatch" / "wave1.json", [attempt])
    records.clear()
    with pytest.raises(ValueError, match="unconfirmed submission"):
        topup.submit(args, manifest)


def test_worker_requires_matching_allocation_and_continues_after_shard_failure(topup, planned_run, monkeypatch):
    args, manifest = planned_run
    args.wave, args.index = "wave1", 1
    attempt = {"name": "test-job", "tasks": [1]}
    topup.write_json(args.workspace / "dispatch" / "wave1.json", [attempt])
    monkeypatch.delenv("SLURM_JOB_PARTITION", raising=False)
    with pytest.raises(ValueError, match="must execute as a Slurm array"):
        topup.run_task(args, manifest)
    monkeypatch.setenv("SLURM_JOB_PARTITION", "small")
    monkeypatch.setenv("SLURM_ARRAY_JOB_ID", "42")
    monkeypatch.setenv("SLURM_JOB_NAME", "test-job")
    called = []

    def run_shard(shard_args):
        called.append(shard_args.index)
        if shard_args.index == 2:
            raise subprocess.CalledProcessError(1, "singularity")

    monkeypatch.setattr(topup, "run_shard", run_shard)
    assert topup.run_task(args, manifest) == 1
    assert called == [2, 3]


def test_lustre_quota_uses_the_more_conservative_limit(topup, tmp_path, monkeypatch):
    report = ["3465001293 P /workspace\n", "/workspace\n 100* 1000 1500 - 10 110 120 -\n"]
    monkeypatch.setattr(topup, "command", lambda *argv: report.pop(0))
    monkeypatch.setattr(topup.os, "statvfs", lambda path: SimpleNamespace(f_bavail=2000, f_frsize=1024, f_favail=60))
    assert topup.quota_remaining(tmp_path) == (900 * 1024, 60)
