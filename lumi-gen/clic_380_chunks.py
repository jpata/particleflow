"""Plan and submit independent 380 GeV CLIC ArrayRecord production on LUMI."""

import argparse
import getpass
import json
import math
import os
import shlex
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic, sleep
from types import SimpleNamespace
from uuid import uuid4

from lumi_key4hep import digest_file, read_image_checksum

from mlpf.heptfds.key4hep_webdav import RECORD_VIEWS, put_verified, upload_failure
from mlpf.snakemake.key4hep_tfds import (
    REPO,
    RESERVE_SEED_OFFSET,
    SEEDS_PER_BLOCK,
    campaign_lock,
    load_spec,
    make_plan,
    run_chunk,
    run_pack,
    seed_start,
    write_json,
)
from scripts.tfds_webdav_client import WebDAV, child_url, https_url

SAMPLES = ("ttbar", "ww_fullhad", "qq")
PROCESSES = ("p8_ee_ttbar_ecm380", "p8_ee_WW_fullhad_ecm380", "p8_ee_qq_ecm380")
TARGET = 1_000_000
WORKERS = 16
EVENTS_PER_SEED = 100
EVENTS_PER_CHUNK = 100
CHUNKS_PER_PACK = 64
GIB = 1024**3
ACCOUNT = "project_465001293"
DEFAULT_ENDPOINT = "https://xrootd.hep.kbfi.ee:1094/store/user/jpata/mlpf/key4hep-chunks/clic-380-1m"


def read(path):
    return json.loads(path.read_text())


def snapshot(source):
    source.mkdir()
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=REPO).decode().split("\0")
    tracked.extend(("lumi-gen/clic_380_chunks.py", "scripts/lumi/clic_chunks.sh", "scripts/lumi/clic_group.sh"))
    for name in sorted(set(filter(None, tracked))):
        original = REPO / name
        if original.is_file() or original.is_symlink():
            destination = source / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(original, destination, follow_symlinks=False)


def write_seed_plan(work, plan, events_per_seed):
    primary = seed_start("clic", plan["sample"])
    width = EVENTS_PER_CHUNK // events_per_seed
    stop = primary + math.ceil(plan["events"] / events_per_seed)
    if stop > primary + SEEDS_PER_BLOCK or width < 1:
        raise ValueError("The requested event count does not fit the primary seed block")
    plan.update(events_per_seed=events_per_seed, seeds_per_job=width)
    intervals = [(str(seed), min(seed + width, stop)) for seed in range(primary, stop, width)]
    batches = [intervals[i : i + CHUNKS_PER_PACK] for i in range(0, len(intervals), CHUNKS_PER_PACK)]
    write_json(work / "plan.json", plan)
    write_json(work / "batches.json", batches)
    reserve = primary + RESERVE_SEED_OFFSET
    return {
        "process": plan["process"],
        "events_per_seed": events_per_seed,
        "seeds_per_chunk": width,
        "seed_range": [primary, stop],
        "reserve_range": [reserve, reserve + SEEDS_PER_BLOCK],
        "chunks": len(intervals),
        "packs": len(batches),
        "pilot_pack": 0,
        "remote": child_url(plan["webdav"]["chunks"], plan["run_id"]),
    }


def prepare(args):
    run = args.run.resolve()
    image = args.image.resolve(strict=True)
    checksum = read_image_checksum(image)
    stat = image.stat()
    if digest_file(image) != (stat.st_size, checksum):
        raise ValueError(f"Image checksum mismatch: {image}")
    endpoint = https_url(args.endpoint)
    run.mkdir(parents=True)
    snapshot(run / "source")
    spec = load_spec(run / "source" / "particleflow_spec.yaml")
    manifest = {
        "campaign_id": uuid4().hex[:12],
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        "image": str(image),
        "image_sha256": checksum,
        "image_stat": [stat.st_size, stat.st_mtime_ns],
        "account": args.account,
        "samples": {},
    }
    for sample, process in zip(SAMPLES, PROCESSES):
        work = run / sample
        work.mkdir()
        (work / "logs").mkdir()
        settings = SimpleNamespace(
            detector="clic",
            sample=sample,
            events=TARGET,
            configs=None,
            legacy_dir=None,
            legacy_only=False,
            reuse_legacy_seeds=False,
            clic_365=False,
            scratch_dir=work / "scratch",
            output_root=work / "tfds",
            generation_image=image,
            chunk_runtime=480,
            seeds_per_job=EVENTS_PER_CHUNK // args.events_per_seed,
            local_python=None,
            lumi=True,
            wave_seeds=None,
            work_root=work,
            account=args.account,
            partition="small",
        )
        plan = make_plan(settings, spec)
        primary = seed_start("clic", sample)
        if plan["process"] != process or plan["seed_range"] != [primary, primary]:
            raise ValueError(f"{sample}: configuration does not match the independent 380 GeV campaign")
        plan.update(
            run_id=str(uuid4()),
            cms_energy_gev=380,
            webdav={"chunks": child_url(endpoint, sample), "upload_slots": 2, "put_rate": "16M", "buffered": True},
        )
        manifest["samples"][sample] = write_seed_plan(work, plan, args.events_per_seed)
    write_json(run / "campaign.json", manifest)
    print(json.dumps(manifest, indent=2))


def check_image(manifest):
    stat = Path(manifest["image"]).stat()
    if [stat.st_size, stat.st_mtime_ns] != manifest["image_stat"]:
        raise ValueError("The generation image changed since planning")


def receipt_path(work, seed):
    return work / "chunks" / seed / "receipt.json"


def buffered_receipt_path(work, seed):
    return work / "webdav-pending" / seed / "receipt.json"


def ready_seeds(work, *, buffered=False):
    paths = [work / "chunks"]
    if buffered:
        paths.append(work / "webdav-pending")
    return {entry.name for path in paths if path.is_dir() for entry in path.iterdir() if entry.name.isdigit()}


def job_names(manifest, sample):
    prefix = f"clic380-{manifest['campaign_id']}-{sample}"
    return {action: f"{prefix}-{action}" for action in ("pilot", "production", "finish", "stageout")}


def scheduler(*args):
    return subprocess.check_output(args, text=True).strip()


def active_jobs(manifest, names=None):
    command = ["squeue", "-h", "-r", "-u", getpass.getuser(), "-A", manifest["account"], "-p", "small,largemem" if names else "small", "-o", "%i"]
    if names:
        command.extend(("-n", ",".join(names)))
    return scheduler(*command).splitlines()


def submit_job(args, manifest, work, action, array, memory, throttle=None, *, cores=WORKERS):
    names = job_names(manifest, work.name)
    source = work.parent / "source"
    command = [
        "sbatch",
        "--parsable",
        f"--account={manifest['account']}",
        "--partition=small",
        "--nodes=1",
        "--ntasks=1",
        f"--cpus-per-task={cores}",
        "--hint=nomultithread",
        f"--mem={memory}G",
        f"--time={args.time}",
        f"--job-name={names[action]}",
        f"--output={work}/logs/slurm-%A_%a.log",
    ]
    if array is not None:
        indices = ",".join(map(str, array))
        command.append(f"--array={indices}" + (f"%{throttle}" if throttle else ""))
    command.extend((str(source / "scripts/lumi/clic_chunks.sh"), str(source), str(work), str(Path(args.driver).absolute()), action))
    print(shlex.join(command), flush=True)
    if args.execute:
        # Keep environment options from silently changing the requested allocation.
        environment = {name: value for name, value in os.environ.items() if not name.startswith("SBATCH_")}
        job = subprocess.check_output(command, env=environment, text=True).strip()
        with (work / "submissions.jsonl").open("a") as stream:
            stream.write(json.dumps({"action": action, "indices": array, "job": job, "memory_gib": memory}) + "\n")
        print(f"Submitted {work.name} {action}: {job}", flush=True)


def pilot_memory(work):
    metrics = read(work / "pilot-metrics.json")
    if metrics["workers"] != WORKERS or metrics["peak_bytes"] <= 0 or metrics["paired_events"] <= 0:
        raise ValueError(f"Invalid pilot measurements for {work.name}")
    return math.ceil(1.5 * metrics["peak_bytes"] / GIB)


def submit(args):
    run = args.run.resolve()
    manifest = read(run / "campaign.json")
    check_image(manifest)
    if not Path(args.driver).is_file():
        raise ValueError("Use the existing LUMI direct driver Python with --driver")
    with campaign_lock(run):
        slots = max(0, (220 if args.stageout else 200) - len(active_jobs(manifest)))
        for sample in args.sample or SAMPLES:
            work = run / sample
            names = job_names(manifest, sample)
            plan = read(work / "plan.json")
            buffered = plan["webdav"].get("buffered", False)
            batches = read(work / "batches.json")
            verified = ready_seeds(work)
            all_verified = all(seed in verified for batch in batches for seed, _ in batch)
            combined_stageout = f"clic380-{manifest['campaign_id']}-stageout-all"
            if buffered and not args.pilot and not all_verified and slots and not active_jobs(manifest, [names["stageout"], combined_stageout]):
                stageout_args = SimpleNamespace(driver=args.driver, execute=args.execute, time="24:00:00")
                submit_job(stageout_args, manifest, work, "stageout", None, 2, cores=plan["webdav"]["upload_slots"])
                slots -= 1
            if args.stageout:
                if not buffered:
                    raise ValueError(f"{sample}: buffered stage-out is not enabled")
                continue
            if active_jobs(manifest, [names[action] for action in ("pilot", "production", "finish")]):
                print(f"{sample}: jobs already active", flush=True)
                continue
            if (args.pilot or not buffered) and (work / "webdav-upload-failed").is_file():
                print(f"{sample}: resolve the staging failure before resubmitting", flush=True)
                continue
            if args.pilot:
                if (work / "pilot-metrics.json").is_file():
                    print(f"{sample}: pilot complete, production memory {pilot_memory(work)} GiB")
                    continue
                # A partially completed pilot cannot measure 16 simultaneous fresh workers.
                index = next(
                    (
                        i
                        for i, batch in enumerate(batches)
                        if len(batch) == CHUNKS_PER_PACK and not any(receipt_path(work, seed).exists() for seed, _ in batch)
                    ),
                    None,
                )
                if index is None:
                    raise RuntimeError(f"{sample}: no untouched full pilot pack")
                if slots:
                    submit_job(args, manifest, work, "pilot", [index], args.memory_gib or 128)
                    slots -= 1
                continue
            if not (work / "pilot-metrics.json").is_file():
                print(f"{sample}: complete a 16-worker pilot before production", flush=True)
                continue
            memory = args.memory_gib or pilot_memory(work)
            generated = ready_seeds(work, buffered=buffered)
            missing = [i for i, batch in enumerate(batches) if any(seed not in generated for seed, _ in batch)]
            if missing and slots:
                indices = missing[: min(args.wave_packs, slots)]
                submit_job(args, manifest, work, "production", indices, memory, args.concurrent_packs)
                slots -= len(indices)
            elif not missing and not all_verified:
                print(f"{sample}: waiting for buffered stage-out", flush=True)
            elif not missing and not (work / "completed.json").is_file() and slots:
                submit_job(args, manifest, work, "finish", None, memory)
                slots -= 1
            else:
                print(f"{sample}: {len(missing)} unfinished packs, {slots} submission slots available")


def peak_memory(*, step=False):
    group = next(line.split(":", 2)[2] for line in Path("/proc/self/cgroup").read_text().splitlines() if line.startswith("0::"))
    path = Path("/sys/fs/cgroup") / group.lstrip("/")
    if step:
        root = next(parent for parent in (path, *path.parents) if parent.name.startswith("step_"))
    else:
        root = next(parent for parent in (path, *path.parents) if parent.name == f"job_{os.environ['SLURM_JOB_ID']}")
    return int((root / "memory.peak").read_text())


def receipts_for(work, batch, *, buffered=False):
    receipts = {}
    for seed, _ in batch:
        try:
            receipt = read(receipt_path(work, seed))
        except FileNotFoundError:
            if not buffered:
                raise
            try:
                receipt = read(buffered_receipt_path(work, seed))
            except FileNotFoundError:
                # Stage-out may have moved the receipt between the two reads.
                receipt = read(receipt_path(work, seed))
        receipts[seed] = receipt
    for seed, receipt in receipts.items():
        if not buffered and set(receipt["webdav_records"]) != set(RECORD_VIEWS):
            raise ValueError(f"{work.name}: missing verified ArrayRecord view for {seed}")
    return receipts


def drain_pending(work, required, *, error_path=None):
    """Keep attempting closed local chunks while generation proceeds independently."""
    plan = read(work / "plan.json")
    slots = plan["webdav"]["upload_slots"]
    delay = 15
    error_path = error_path or work / "stageout-error.json"
    required = set(required)
    with ThreadPoolExecutor(max_workers=slots) as pool:
        while not required.issubset(ready_seeds(work)):
            pending = sorted(required & (ready_seeds(work, buffered=True) - ready_seeds(work)), key=int)
            if not pending:
                sleep(15)
                continue
            for offset in range(0, len(pending), slots):
                seeds = pending[offset : offset + slots]
                futures = {
                    pool.submit(
                        run_chunk, work / "plan.json", int(seed), int(seed) + plan["seeds_per_job"], work / "chunks" / seed, mode="stageout"
                    ): seed
                    for seed in seeds
                }
                errors = []
                for future, seed in futures.items():
                    try:
                        future.result()
                    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
                        errors.append(f"{seed}: {error}")
                if errors:
                    write_json(error_path, {"errors": errors, "retry_seconds": delay})
                    print(f"{work.name}: stage-out will retry in {delay}s: {errors}", flush=True)
                    sleep(delay)
                    delay = min(300, delay * 2)
                    break
                delay = 15
                error_path.unlink(missing_ok=True)
                upload_failure(work, reset=True)
    error_path.unlink(missing_ok=True)
    print(f"{work.name}: all {len(required)} requested chunks verified on WebDAV", flush=True)


def finish(work, plan):
    primary = [interval for batch in read(work / "batches.json") for interval in batch]
    receipts = receipts_for(work, primary)
    reserve = int(primary[0][0]) + RESERVE_SEED_OFFSET
    reserve_stop = reserve + SEEDS_PER_BLOCK
    width = plan["seeds_per_job"]
    reserve_intervals = [(str(seed), min(seed + width, reserve_stop)) for seed in range(reserve, reserve_stop, width)]
    receipts.update(receipts_for(work, [interval for interval in reserve_intervals if receipt_path(work, interval[0]).is_file()]))
    count = sum(len(receipt["events"]) for receipt in receipts.values())
    while count < plan["events"]:
        needed = min(WORKERS, math.ceil((plan["events"] - count) / (width * plan["events_per_seed"])))
        batch = [interval for interval in reserve_intervals if interval[0] not in receipts][:needed]
        if not batch:
            raise RuntimeError(f"{work.name}: reserve seed block exhausted")
        if plan["webdav"].get("buffered"):
            run_pack(work / "plan.json", batch, work / "packs" / f"topup-{batch[0][0]}.json", WORKERS, mode="buffer")
            drain_pending(work, (seed for seed, _ in batch))
        else:
            run_pack(work / "plan.json", batch, work / "packs" / f"topup-{batch[0][0]}.json", WORKERS)
        added = receipts_for(work, batch)
        additional = sum(len(receipt["events"]) for receipt in added.values())
        if not additional:
            raise RuntimeError(f"{work.name}: reserve batch yielded no events")
        count += additional
        receipts.update(added)
    available = [tuple(event) for receipt in receipts.values() for event in receipt["events"]]
    if len(available) != len(set(available)):
        raise ValueError(f"{work.name}: duplicate event keys")
    inventory = work / "completed.json"
    pending = work / "completed.pending.json"
    write_json(pending, {"plan": plan, "available_events": count, "receipts": receipts})
    with WebDAV(plan["webdav"]["chunks"]) as client:
        root = child_url(client.root, plan["run_id"])
        client.ensure_collection(root)
        url = child_url(root, inventory.name)
        put_verified(client, url, pending, max_rate=plan["webdav"]["put_rate"])
    pending.replace(inventory)
    print(f"{work.name}: {count:,} verified paired events, inventory: {url}", flush=True)


def worker(args):
    work = args.work
    plan = read(work / "plan.json")
    if args.action == "stageout":
        batches = read(work / "batches.json")
        if args.packs is None:
            drain_pending(work, (seed for batch in batches for seed, _ in batch))
        else:
            drain_pending(
                work,
                (seed for index in args.packs for seed, _ in batches[index]),
                error_path=work / f"stageout-error-{os.environ['SLURM_JOB_ID']}.json",
            )
        return
    check_image(read(work.parent / "campaign.json"))
    if int(os.environ.get("SLURM_CPUS_PER_TASK", "0")) != WORKERS:
        raise ValueError(f"Expected {WORKERS} requested Slurm cores")
    if args.action == "finish":
        finish(work, plan)
        return
    index = args.pack if args.pack is not None else int(os.environ["SLURM_ARRAY_TASK_ID"])
    batch = read(work / "batches.json")[index]
    if args.action == "pilot" and (len(batch) != CHUNKS_PER_PACK or any(receipt_path(work, seed).exists() for seed, _ in batch)):
        raise ValueError("The pilot needs a full untouched pack")
    began = monotonic()
    buffered = args.action == "production" and plan["webdav"].get("buffered", False)
    run_pack(work / "plan.json", batch, work / "packs" / f"{index}.json", WORKERS, mode="buffer" if buffered else "inline")
    receipts = receipts_for(work, batch, buffered=buffered)
    metrics = {
        "job_id": os.environ["SLURM_JOB_ID"],
        "pack": index,
        "workers": WORKERS,
        "peak_bytes": peak_memory(step=args.pack is not None),
        "memory_scope": "step" if args.pack is not None else "job",
        "elapsed_seconds": monotonic() - began,
        "paired_events": sum(len(receipt["events"]) for receipt in receipts.values()),
        "staged_bytes": sum(record["size"] for receipt in receipts.values() for record in receipt.get("webdav_records", {}).values()),
        "buffered_chunks": sum("webdav_records" not in receipt for receipt in receipts.values()),
    }
    (work / "metrics").mkdir(exist_ok=True)
    write_json(work / "metrics" / f"{index}-{metrics['job_id']}.json", metrics)
    if args.action == "pilot":
        if not metrics["paired_events"]:
            raise RuntimeError("The pilot yielded no paired events")
        write_json(work / "pilot-metrics.json", metrics)
    print(json.dumps(metrics), flush=True)


def status(args):
    manifest = read(args.run / "campaign.json")
    for sample in SAMPLES:
        work = args.run / sample
        chunks = [read(path) for path in (work / "chunks").glob("*/receipt.json")]
        events = sum(len(receipt["events"]) for receipt in chunks if set(receipt.get("webdav_records", {})) == set(RECORD_VIEWS))
        pilot = pilot_memory(work) if (work / "pilot-metrics.json").is_file() else None
        pending = len(ready_seeds(work, buffered=True) - ready_seeds(work))
        print(
            f"{sample}: {events:,}/{TARGET:,} paired events, {len(active_jobs(manifest, job_names(manifest, sample).values()))} live allocations, "
            f"{pending} buffered chunks, pilot-derived RAM {pilot} GiB, inventory {'written' if (work / 'completed.json').is_file() else 'pending'}",
            flush=True,
        )


def stageout_all(args):
    """Drain closed chunks after the grouped production allocations have exited."""
    with ThreadPoolExecutor(max_workers=len(SAMPLES)) as pool:
        futures = []
        for sample in SAMPLES:
            work = args.run / sample
            ready = ready_seeds(work, buffered=True)
            futures.append(pool.submit(drain_pending, work, ready))
        for future in futures:
            future.result()


def positive(value):
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return result


def events_per_seed(value):
    count = positive(value)
    if not math.ceil(TARGET / SEEDS_PER_BLOCK) <= count <= EVENTS_PER_SEED:
        raise argparse.ArgumentTypeError("must be between 10 and 100 to fit the independent seed block")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("plan")
    command.add_argument("run", type=Path)
    command.add_argument("--image", type=Path, required=True)
    command.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    command.add_argument("--account", default=ACCOUNT)
    command.add_argument("--events-per-seed", type=events_per_seed, default=EVENTS_PER_SEED)
    command = commands.add_parser("submit")
    command.add_argument("run", type=Path)
    command.add_argument("--driver", required=True)
    command.add_argument("--sample", choices=SAMPLES, action="append")
    action = command.add_mutually_exclusive_group()
    action.add_argument("--pilot", action="store_true")
    action.add_argument("--stageout", action="store_true")
    command.add_argument("--execute", action="store_true")
    command.add_argument("--memory-gib", type=positive)
    command.add_argument("--time", default="08:00:00")
    command.add_argument("--wave-packs", type=positive, default=48)
    command.add_argument("--concurrent-packs", type=positive, default=16)
    command = commands.add_parser("status")
    command.add_argument("run", type=Path)
    command = commands.add_parser("stageout-all")
    command.add_argument("run", type=Path)
    command = commands.add_parser("worker")
    command.add_argument("work", type=Path)
    command.add_argument("action", choices=("pilot", "production", "finish", "stageout"))
    command.add_argument("--pack", type=int)
    command.add_argument("--packs", nargs="+", type=int)
    args = parser.parse_args()
    {"plan": prepare, "submit": submit, "status": status, "worker": worker, "stageout-all": stageout_all}[args.command](args)


if __name__ == "__main__":
    main()
