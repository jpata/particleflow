"""Plan, submit, monitor, and stage the CLD, CLIC, and ILD 100k ROOT top-up."""

import argparse
import datetime
import getpass
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
import uuid
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from lumi_key4hep import (
    DEFAULT_IMAGE,
    DEFAULT_REMOTE,
    HERE,
    absolute_path,
    digest_file,
    load_wave,
    lock,
    positive_int,
    read_image_checksum,
    read_json,
    run_shard,
    write_json,
)

DETECTORS = ("cld", "clic", "ild")
SAMPLES = ("ttbar", "ww_fullhad", "qq", "z_qq", "z_tautau")
BASELINE_EVENTS = 50_000
TARGET_EVENTS = 100_000
EVENTS_PER_SHARD = 10
ACCOUNT = "project_465001293"
PARTITION = "small"
TERMINAL = {
    "BOOT_FAIL",
    "CANCELLED",
    "COMPLETED",
    "DEADLINE",
    "FAILED",
    "NODE_FAIL",
    "OUT_OF_MEMORY",
    "PREEMPTED",
    "REVOKED",
    "TIMEOUT",
}


def command(*args):
    env = (
        {key: value for key, value in os.environ.items() if not key.startswith("SBATCH_")}
        if args[0] == "sbatch"
        else None
    )
    return subprocess.run(args, check=True, capture_output=True, text=True, timeout=60, env=env).stdout


def scratch_root(workspace, account):
    if not re.fullmatch(r"project_[0-9]+", account):
        raise ValueError(f"invalid LUMI project account: {account}")
    root = Path("/scratch", account).resolve(strict=True)
    if not workspace.is_relative_to(root) or workspace == root:
        raise ValueError(f"the run directory must be under /scratch/{account}")
    return root


def check_image(manifest):
    image = Path(manifest["image"])
    stat = image.stat()
    if [stat.st_size, stat.st_mtime_ns] != manifest["image_stat"]:
        raise ValueError(f"image changed since planning: {image}")


def plan(args):
    import yaml

    workspace = args.workspace
    scratch_root(workspace, args.account)
    if workspace.exists() or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", workspace.name):
        raise ValueError(f"use a fresh run directory with a URL-safe name: {workspace}")
    if args.wave_size > 100 or not 1 <= args.shards_per_task <= min(args.wave_size, 5):
        raise ValueError("use at most 100 shards per wave and at most 5 shards per two-hour Slurm task")
    image = args.image.resolve(strict=True)
    stat = image.stat()
    checksum = read_image_checksum(image)
    if digest_file(image) != (stat.st_size, checksum):
        raise ValueError(f"image SHA-256 mismatch: {image}")
    config = yaml.safe_load((HERE.parent / "particleflow_spec.yaml").read_text())
    manifest = {
        "mode": "topup-100k",
        "run_id": uuid.uuid4().hex[:12],
        "account": args.account,
        "image": str(image),
        "image_stat": [stat.st_size, stat.st_mtime_ns],
        "image_sha256": checksum,
        "remote": f"{DEFAULT_REMOTE}/{workspace.name}",
        "shards_per_task": args.shards_per_task,
        "baseline_events_per_sample_assumed": BASELINE_EVENTS,
        "target_events_per_sample": TARGET_EVENTS,
        "waves": {},
    }
    check_image(manifest)
    workspace.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=workspace.parent, prefix=".key4hep-plan-") as scratch:
        pending = Path(scratch) / "run"
        for detector in DETECTORS:
            production = config["productions"][detector]
            seen = set()
            for sample in SAMPLES:
                settings = production["samples"][sample]
                process = settings["process_name"]
                first, old_stop = settings["seed_range"]
                events = settings["events_per_job"]
                if events != EVENTS_PER_SHARD or (old_stop - first) * events != BASELINE_EVENTS:
                    raise ValueError(f"{detector}/{sample} no longer matches the assumed 50k baseline")
                new_stop = first + TARGET_EVENTS // events
                seeds = set(range(first, new_stop))
                if seen.intersection(seeds):
                    raise ValueError(f"{detector}/{sample} overlaps another sample's seeds")
                seen.update(seeds)
                for offset, start in enumerate(range(old_stop, new_stop, args.wave_size)):
                    wave = f"{offset:04d}-{detector}-{sample}"
                    batch = [[process, seed, events] for seed in range(start, min(start + args.wave_size, new_stop))]
                    write_json(pending / "waves" / f"{wave}.json", batch)
                    manifest["waves"][wave] = {
                        "detector": detector,
                        "sample": sample,
                        "memory_mib": production["memory"]["gen"],
                        "shards": len(batch),
                    }
        write_json(pending / "manifest.json", manifest)
        pending.rename(workspace)
    print(f"Planned 75,000 new ROOT shards in {len(manifest['waves']):,} waves at {workspace}")


def load_run(workspace):
    manifest = read_json(workspace / "manifest.json")
    if manifest["mode"] != "topup-100k":
        raise ValueError(f"not a 100k top-up workspace: {workspace}")
    return manifest


def quota_remaining(workspace):
    project = command("lfs", "project", "-d", str(workspace)).split()
    if len(project) < 3 or not project[0].isdecimal() or project[0] == "0" or project[1] != "P":
        raise ValueError("could not identify an inherited Lustre project quota")
    output = command("lfs", "quota", "-q", "-p", project[0], str(workspace))
    match = re.search(r"(\d+)\*?\s+(\d+)\s+(\d+)\s+\S+\s+(\d+)\*?\s+(\d+)\s+(\d+)\s+\S+\s*$", output)
    if match is None:
        raise ValueError("could not read the Lustre project block and file quotas")
    used_kib, soft_kib, hard_kib, used_files, soft_files, hard_files = map(int, match.groups())
    if not (soft_kib or hard_kib) or not (soft_files or hard_files):
        raise ValueError("finite Lustre project block and file quotas are required")
    fs = os.statvfs(workspace)
    free_bytes = min((min(v for v in (soft_kib, hard_kib) if v) - used_kib) * 1024, fs.f_bavail * fs.f_frsize)
    free_files = min(min(v for v in (soft_files, hard_files) if v) - used_files, fs.f_favail)
    return free_bytes, free_files


def queue(account):
    output = command(
        "squeue",
        "--noheader",
        "--array",
        "--states=all",
        f"--account={account}",
        f"--partition={PARTITION}",
        "--format=%F|%K|%T|%j",
    )
    rows = [tuple(line.strip().split("|", 3)) for line in output.splitlines() if line.strip()]
    return [row for row in rows if row[2] not in TERMINAL]


def attempt_finished(attempt):
    selector = f"--jobs={attempt['job_id']}" if attempt.get("job_id") else f"--name={attempt['name']}"
    output = command(
        "sacct",
        "--noheader",
        "--allocations",
        "--parsable2",
        selector,
        f"--starttime={attempt['since']}",
        "--format=JobID,State,JobName%100",
    )
    records = {}
    for row in output.splitlines():
        job, state, name = row.split("|")
        if name == attempt["name"] and re.fullmatch(r"\d+_\d+", job):
            records.setdefault(job.split("_")[0], {})[int(job.split("_")[1])] = state.split()[0].rstrip("+")
    # A lost sbatch acknowledgement stays unresolved until Slurm can account for the whole array.
    if len(records) != 1:
        return False
    tasks = next(iter(records.values()))
    return all(tasks.get(index) in TERMINAL for index in attempt["tasks"])


@dataclass
class OpenWave:
    name: str
    attempts: list
    ready: int
    verified: int
    missing_tasks: list[int]


def receipt_verified(path):
    return path.is_file() and read_json(path).get("verified") is True


def progress(workspace, manifest):
    """Inspect shard paths only for dispatched waves without a verified manifest."""
    dispatched = workspace / "dispatch"
    size = manifest["shards_per_task"]
    finished, opened = set(), []
    for path in sorted(dispatched.glob("*.json")):
        wave = path.stem
        receipts = workspace / "staging" / wave
        if receipt_verified(receipts / "manifest-receipt.json"):
            finished.add(wave)
            continue
        _, _, shards = load_wave(workspace, wave)
        ready = [shard.ready_dir(workspace).is_dir() for shard in shards]
        verified = sum(receipt_verified(receipts / "files" / shard.process / f"{shard.seed}.json") for shard in shards)
        missing = sorted({i // size for i, present in enumerate(ready) if not present})
        opened.append(OpenWave(wave, read_json(path), sum(ready), verified, missing))
    return finished, opened


def submit_command(workspace, manifest, wave, attempt):
    worker = shlex.join(["python3.11", str(HERE / "topup_100k.py"), "run-task", str(workspace), wave])
    return [
        "sbatch",
        "--parsable",
        f"--account={manifest['account']}",
        f"--partition={PARTITION}",
        f"--job-name={attempt['name']}",
        "--nodes=1",
        "--ntasks=1",
        "--cpus-per-task=1",
        f"--mem={manifest['waves'][wave]['memory_mib']}M",
        "--time=02:00:00",
        "--no-requeue",
        f"--array={','.join(map(str, attempt['tasks']))}",
        f"--chdir={workspace}",
        f"--output={workspace / 'slurm'}/%A_%a.log",
        f'--wrap=exec {worker} "$SLURM_ARRAY_TASK_ID"',
    ]


def submit(args, manifest):
    workspace = args.workspace
    root = scratch_root(workspace, manifest["account"])
    check_image(manifest)
    lease = lock(root / getpass.getuser() / ".key4hep-topup-submit.lock") if args.execute else nullcontext()
    with lease:
        finished, opened = progress(workspace, manifest)
        active = queue(manifest["account"])
        slots = args.max_active_tasks - len(active)
        if slots <= 0:
            print(f"Admission paused: {len(active)} live project tasks on {PARTITION} (limit {args.max_active_tasks})")
            return
        names = set(manifest["waves"]).difference(finished, (wave.name for wave in opened))
        active_names = {job[3] for job in active}
        retries = []
        for wave in opened:
            attempt = wave.attempts[-1]
            if not wave.missing_tasks or attempt["name"] in active_names:
                continue
            if not attempt_finished(attempt):
                if "job_id" not in attempt:
                    raise ValueError(f"unconfirmed submission {attempt['name']}; waiting for Slurm accounting")
                # An array may briefly disappear from the queue before its accounting records arrive.
                slots -= len(attempt["tasks"])
                continue
            if len(wave.attempts) >= args.max_attempts:
                raise ValueError(
                    f"{wave.name} has unfinished shards after {len(wave.attempts)} attempts; inspect slurm/ and logs/"
                )
            retries.append((wave.name, wave.attempts, wave.missing_tasks))
        if slots <= 0:
            print("Admission paused: task slots are reserved while Slurm accounting catches up")
            return
        candidate = next((retry for retry in retries if len(retry[2]) <= slots), None)
        if candidate is None and names and len(opened) < args.max_open_waves:
            wave = min(names)
            total = manifest["waves"][wave]["shards"]
            tasks = list(range((total + manifest["shards_per_task"] - 1) // manifest["shards_per_task"]))
            if len(tasks) > args.max_active_tasks:
                raise ValueError(
                    f"{wave} needs {len(tasks)} task slots; use a smaller wave or increase --max-active-tasks"
                )
            if len(tasks) <= slots:
                candidate = (wave, [], tasks)
        if candidate is None:
            print("No wave eligible for submission; run status for the queue and staging backlog")
            return
        free_bytes, free_files = quota_remaining(workspace)
        if free_bytes < args.min_free_gib * 1024**3 or free_files < args.min_free_files:
            raise ValueError(
                f"scratch admission paused: {free_bytes / 1024**3:.1f} GiB and {free_files:,} file slots free"
            )
        wave, attempts, tasks = candidate
        attempt = {
            "name": f"k4100-{manifest['run_id']}-{wave}-{len(attempts) + 1}",
            "since": (datetime.datetime.now() - datetime.timedelta(minutes=1)).isoformat(timespec="seconds"),
            "tasks": tasks,
        }
        argv = submit_command(workspace, manifest, wave, attempt)
        if not args.execute:
            print(shlex.join(argv))
            return
        (workspace / "slurm").mkdir(exist_ok=True)
        ledger = workspace / "dispatch" / f"{wave}.json"
        attempts.append(attempt)
        write_json(ledger, attempts)
        result = command(*argv).strip().split(";", 1)[0]
        if not result.isdecimal():
            raise ValueError(f"could not confirm sbatch for {attempt['name']}; the dispatch intent is retained")
        attempt["job_id"] = result
        write_json(ledger, attempts)
        print(f"Submitted {wave} as {result} ({len(tasks)} tasks, attempt {len(attempts)})")


def run_task(args, manifest):
    if os.environ.get("SLURM_JOB_PARTITION") != PARTITION or not os.environ.get("SLURM_ARRAY_JOB_ID"):
        raise ValueError(f"run-task must execute as a Slurm array on {PARTITION}")
    check_image(manifest)
    _, _, shards = load_wave(args.workspace, args.wave)
    attempt = read_json(args.workspace / "dispatch" / f"{args.wave}.json")[-1]
    if os.environ.get("SLURM_JOB_NAME") != attempt["name"] or args.index not in attempt["tasks"]:
        raise ValueError(f"array task is outside the current dispatch for {args.wave}")
    size = manifest["shards_per_task"]
    start = args.index * size
    if not 0 <= start < len(shards):
        raise ValueError(f"array index {args.index} is outside {args.wave}")
    failures = 0
    for index in range(start, min(start + size, len(shards))):
        try:
            run_shard(SimpleNamespace(workspace=args.workspace, wave=args.wave, index=index, runtime="singularity"))
        except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
            failures += 1
            print(f"{shards[index].key}: {exc}", file=sys.stderr, flush=True)
    return int(failures > 0)


def status(args, manifest):
    finished, opened = progress(args.workspace, manifest)
    project_jobs = queue(manifest["account"])
    jobs = Counter(state for _, _, state, name in project_jobs if name.startswith(f"k4100-{manifest['run_id']}-"))
    print(f"Project {PARTITION}: {len(project_jobs)} live tasks. This run: {dict(sorted(jobs.items()))}")
    waves = manifest["waves"]
    totals = Counter()
    for wave in finished:
        row = waves[wave]
        totals[row["detector"], row["sample"]] += row["shards"]
    for wave in opened:
        row = waves[wave.name]
        totals[row["detector"], row["sample"]] += wave.verified
    print("Verified new ROOT shards, out of 5,000 per detector/sample")
    for detector in DETECTORS:
        counts = " ".join(f"{sample}={totals[detector, sample]:,}" for sample in SAMPLES)
        print(f"{detector}: {counts}")
    for wave in opened:
        attempt = wave.attempts[-1]
        wave_jobs = Counter(state for _, _, state, name in project_jobs if name == attempt["name"])
        label = dict(sorted(wave_jobs.items())) or (
            "waiting for stage" if not wave.missing_tasks else "accounting/retry"
        )
        print(
            f"  {wave.name}: ready {wave.ready}, verified {wave.verified}, attempt {len(wave.attempts)}, Slurm {attempt.get('job_id', attempt['name'])} {label}"
        )
    return len(finished) == len(manifest["waves"])


def stage(args, manifest):
    from stage_root import stage_wave

    _, opened = progress(args.workspace, manifest)
    for wave in opened:
        if wave.ready > wave.verified or wave.ready == manifest["waves"][wave.name]["shards"]:
            stage_wave(SimpleNamespace(**(vars(args) | {"wave": wave.name, "attempts": 5})))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    planning = sub.add_parser("plan", help="create an immutable plan for the 75,000 new shards")
    planning.add_argument("workspace", type=absolute_path)
    planning.add_argument("--account", default=ACCOUNT)
    planning.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    planning.add_argument("--wave-size", type=positive_int, default=50)
    planning.add_argument("--shards-per-task", type=positive_int, default=5)
    for action, help_text in (
        ("submit", "preview or submit at most one array"),
        ("status", "report generation, Slurm, and verification progress"),
        ("stage", "upload ready shards without submitting jobs"),
        ("drive", "stage and submit one array per cycle"),
    ):
        action_parser = sub.add_parser(action, help=help_text)
        action_parser.add_argument("workspace", type=absolute_path)
        if action in ("submit", "drive"):
            action_parser.add_argument("--execute", action="store_true", help="allow submission (and upload for drive)")
            action_parser.add_argument("--max-active-tasks", type=positive_int, default=20)
            action_parser.add_argument("--max-open-waves", type=positive_int, default=4)
            action_parser.add_argument("--max-attempts", type=positive_int, default=2)
            action_parser.add_argument("--min-free-gib", type=positive_int, default=256)
            action_parser.add_argument("--min-free-files", type=positive_int, default=100_000)
        if action in ("status", "drive"):
            action_parser.add_argument("--watch", action="store_true")
            action_parser.add_argument("--interval", type=positive_int, default=120)
        if action in ("stage", "drive"):
            action_parser.add_argument("--proxy", type=Path)
            action_parser.add_argument("--capath", type=Path)
            action_parser.add_argument("--redirect-host", action="append", default=[])
            action_parser.add_argument("--verify-mode", choices=("sha256-readback", "md5-server"), default="md5-server")
    worker = sub.add_parser("run-task", help="internal Slurm array worker")
    worker.add_argument("workspace", type=absolute_path)
    worker.add_argument("wave")
    worker.add_argument("index", type=int)
    args = parser.parse_args(argv)
    try:
        if args.action == "plan":
            return plan(args)
        manifest = load_run(args.workspace)
        if args.action in ("submit", "drive") and args.max_active_tasks > 200:
            raise ValueError("max-active-tasks must be at most 200 on LUMI small")
        if args.action == "run-task":
            return run_task(args, manifest)
        if args.action == "submit":
            return submit(args, manifest)
        if args.action == "stage":
            return stage(args, manifest)
        if args.interval < 60:
            raise ValueError("polling interval must be at least 60 seconds")
        while True:
            if args.action == "drive":
                if args.execute:
                    stage(args, manifest)
                submit(args, manifest)
            complete = status(args, manifest)
            if complete or not args.watch:
                return
            time.sleep(args.interval)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        detail = getattr(exc, "stderr", None) or str(exc)
        parser.exit(1, f"{str(detail).strip()}\n")
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
