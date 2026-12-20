"""Export and resume a partially staged CLIC 380 GeV campaign at another site."""

import argparse
import getpass
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

SOURCE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOURCE))

import clic_380_chunks as controller
from mlpf.snakemake.key4hep_tfds import campaign_lock, run_pack, write_json
from scripts.tallinn.clic_380_tfds import campaign_sample, validate_inventory
from scripts.tfds_webdav_client import WebDAV, WebDAVError, child_url, file_digest, retry


def primary_chunks(settings):
    start, stop = settings["seed_range"]
    width = settings["seeds_per_chunk"]
    return [[str(seed), min(seed + width, stop)] for seed in range(start, stop, width)]


def verify_partial(bundle, manifest, sample, *, remote=False):
    settings, url, _ = campaign_sample(manifest, sample)
    metadata = settings["partial_inventory"]
    inventory_path = bundle / metadata["file"]
    size, md5 = file_digest(inventory_path, "md5")
    if size != metadata["size"] or md5.hex() != metadata["md5"]:
        raise ValueError(f"{sample}: partial inventory size or MD5 mismatch")
    if file_digest(inventory_path, "sha256")[1].hex() != metadata["sha256"]:
        raise ValueError(f"{sample}: partial inventory SHA-256 mismatch")
    if remote:
        with WebDAV(url) as client:
            if client.checksum(child_url(url, "partial.json")) != (size, md5):
                raise ValueError(f"{sample}: the remote partial inventory changed")

    inventory = controller.read(inventory_path)
    _, receipts, count = validate_inventory(inventory, manifest, sample, require_complete=False)
    primary = primary_chunks(settings)
    if not receipts.keys() <= {seed for seed, _ in primary}:
        raise ValueError(f"{sample}: the handover includes seeds outside its primary range")
    missing = [chunk for chunk in primary if chunk[0] not in receipts]
    if missing != settings["missing_primary_chunks"] or count != settings["verified_events"]:
        raise ValueError(f"{sample}: inconsistent completed/remaining seed inventory")
    if len(receipts) != settings["verified_chunks"]:
        raise ValueError(f"{sample}: inconsistent verified chunk count")
    return inventory


def fetch_partial(cache, settings):
    """Fetch the committed manifest's checksum-pinned receipt inventory."""
    metadata = settings["partial_inventory"]
    path = cache / metadata["file"]
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    expected = (metadata["size"], bytes.fromhex(metadata["md5"]))
    with WebDAV(settings["remote"]) as client:
        url = child_url(client.root, "partial.json")
        if client.checksum(url) != expected:
            raise ValueError(f"The remote partial inventory changed: {url}")
        with TemporaryDirectory(prefix="partial-", dir=path.parent) as temp:
            pending = Path(temp) / path.name

            def transfer():
                with client.request("GET", url, (200,), stream=True) as response, pending.open("wb") as stream:
                    size = 0
                    for block in client.blocks(response, url):
                        size += len(block)
                        if size > expected[0]:
                            raise WebDAVError(f"Oversized partial inventory: {url}", retryable=True)
                        stream.write(block)
                if file_digest(pending, "md5") != expected:
                    raise WebDAVError(f"Partial inventory checksum changed: {url}", retryable=True)

            retry(transfer, client.attempts)
            pending.replace(path)


def export(args):
    run = args.run.resolve()
    bundle = args.bundle.resolve()
    campaign = controller.read(run / "campaign.json")
    controller.check_image(campaign)
    if controller.active_jobs(campaign, [name for sample in controller.SAMPLES for name in controller.job_names(campaign, sample).values()]):
        raise RuntimeError("Wait for production and stage-out allocations to finish before exporting")
    bundle.mkdir(parents=True)
    (bundle / "inventories").mkdir()
    manifest = {
        "format": "clic-380-1m-handoff-v1",
        "campaign_id": campaign["campaign_id"],
        "revision": campaign["revision"],
        "cms_energy_gev": 380,
        "image": {
            "name": Path(campaign["image"]).name,
            "size": campaign["image_stat"][0],
            "sha256": campaign["image_sha256"],
        },
        "samples": {},
    }
    for sample in controller.SAMPLES:
        work = run / sample
        if controller.ready_seeds(work, buffered=True) != controller.ready_seeds(work):
            raise RuntimeError(f"{sample}: complete local stage-out before exporting")
        source = work / "partial.json"
        destination = bundle / "inventories" / f"{sample}.json"
        shutil.copy2(source, destination)
        inventory = controller.read(destination)
        settings = {**campaign["samples"][sample]}
        known = inventory["receipts"]
        missing = [chunk for chunk in primary_chunks(settings) if chunk[0] not in known]
        size, md5 = file_digest(destination, "md5")
        settings.update(
            target_events=controller.TARGET,
            verified_events=inventory["available_events"],
            verified_chunks=len(known),
            missing_primary_chunks=missing,
            missing_primary_generated_events=(sum(stop - int(seed) for seed, stop in missing) * settings["events_per_seed"]),
            partial_inventory={
                "file": str(destination.relative_to(bundle)),
                "url": child_url(settings["remote"], "partial.json"),
                "size": size,
                "md5": md5.hex(),
                "sha256": file_digest(destination, "sha256")[1].hex(),
            },
        )
        settings["remaining_target_events"] = settings["target_events"] - settings["verified_events"]
        settings["minimum_reserve_events"] = max(0, settings["remaining_target_events"] - settings["missing_primary_generated_events"])
        manifest["samples"][sample] = settings
        verify_partial(bundle, manifest, sample, remote=True)
        print(sample, settings["verified_events"], "verified events;", len(missing), "missing primary chunks", flush=True)
    write_json(bundle / "manifest.json", manifest)
    shutil.copytree(
        run / "source",
        bundle / "source",
        symlinks=True,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git", ".runs", ".pytest_cache"),
    )
    for name in (
        "lumi-gen/clic_380_handoff.py",
        "mlpf/snakemake/key4hep_tfds.py",
        "scripts/tallinn/clic_380_tfds.py",
        "scripts/tallinn/key4hep_clic_380_tfds.sh",
    ):
        dest = bundle / "source" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(SOURCE / name, dest)
    shutil.copy2(SOURCE / "lumi-gen/CLIC_HANDOFF_README.md", bundle / "README.md")
    write_json(bundle / "source/scripts/tallinn/clic_380_1m_campaign.json", manifest)
    (bundle / f"{manifest['image']['name']}.sha256").write_text(f"{manifest['image']['sha256']}  {manifest['image']['name']}\n")


def prepare(args):
    bundle = args.bundle.resolve()
    root = args.root.resolve()
    standalone = bundle.is_file()
    manifest_path = bundle if standalone else bundle / "manifest.json"
    manifest = controller.read(manifest_path)
    if manifest["format"] != "clic-380-1m-handoff-v1":
        raise ValueError("Unexpected handover format")
    image = args.image.resolve(strict=True)
    stat = image.stat()
    if file_digest(image, "sha256") != (manifest["image"]["size"], bytes.fromhex(manifest["image"]["sha256"])):
        raise ValueError("The offline image differs from the original generation image")
    runtime = shutil.which(args.runtime) if args.runtime else (shutil.which("apptainer") or shutil.which("singularity"))
    if not runtime:
        raise ValueError("Apptainer or Singularity must be available on the remote site")
    state = {
        **manifest,
        "image": str(image),
        "image_sha256": manifest["image"]["sha256"],
        "image_stat": [stat.st_size, stat.st_mtime_ns],
        "container_runtime": runtime,
        "manifest_sha256": file_digest(manifest_path, "sha256")[1].hex(),
        "chunks_per_pack": args.chunks_per_pack,
    }
    root.mkdir(parents=True, exist_ok=True)
    with campaign_lock(root):
        config = root / "campaign.json"
        if config.is_file():
            if controller.read(config) != state:
                raise ValueError("Existing continuation workspace has a different manifest, image or pack size")
        else:
            write_json(config, state)
        for sample in controller.SAMPLES:
            settings = manifest["samples"][sample]
            inventory_root = root / "handoff-input" if standalone else bundle
            if standalone and not args.offline:
                fetch_partial(inventory_root, settings)
            inventory = verify_partial(inventory_root, manifest, sample, remote=not args.offline)
            work = root / sample
            work.mkdir(exist_ok=True)
            (work / "logs").mkdir(exist_ok=True)
            plan = {
                **inventory["plan"],
                "lumi": True,
                "scratch": str(args.scratch.resolve() / sample if args.scratch else work / "scratch"),
                "output_root": str(work / "tfds"),
                "legacy_root": str(work / "legacy"),
                "legacy_post": {},
                "gen_image": str(image),
                "mlpf_image": str(image),
                "local_python": None,
                "mounts": [],
                "gen_environment": {},
                "slurm_account": None,
                "slurm_partition": None,
                "publish_partition": None,
                "webdav": {**inventory["plan"]["webdav"], "buffered": True},
            }
            plan_path = work / "plan.json"
            if plan_path.is_file() and controller.read(plan_path) != plan:
                raise ValueError(f"{sample}: existing continuation plan differs")
            write_json(plan_path, plan)
            for seed, receipt in inventory["receipts"].items():
                path = controller.receipt_path(work, seed)
                if path.is_file():
                    if controller.read(path) != receipt:
                        raise ValueError(f"{sample}: existing receipt differs for seed {seed}")
                else:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    write_json(path, receipt)
            primary = primary_chunks(settings)
            missing = settings["missing_primary_chunks"]
            pack_size = args.chunks_per_pack
            write_json(work / "batches.json", [primary[i : i + pack_size] for i in range(0, len(primary), pack_size)])
            write_json(work / "remaining-batches.json", [missing[i : i + pack_size] for i in range(0, len(missing), pack_size)])
            print(
                sample,
                len(inventory["receipts"]),
                "restored receipts;",
                len(missing),
                "missing chunks;",
                len(controller.read(work / "remaining-batches.json")),
                "packs",
                flush=True,
            )


def setup(root):
    manifest = controller.read(root / "campaign.json")
    controller.check_image(manifest)
    os.environ["KEY4HEP_CONTAINER_RUNTIME"] = manifest["container_runtime"]
    return manifest


def job_batches(work, chunks_per_job=None):
    """Return the missing chunks per job: whole packs, or smaller slices of them."""
    packs = controller.read(work / "remaining-batches.json")
    if not chunks_per_job:
        return packs
    return [pack[i : i + chunks_per_job] for pack in packs for i in range(0, len(pack), chunks_per_job)]


def active_tasks(name):
    """Array indices of the queued or running jobs with this name."""
    output = subprocess.check_output(["squeue", "-h", "-r", "-u", getpass.getuser(), "-n", name, "-o", "%K"], text=True)
    return {int(index) for index in output.split() if index.isdigit()}


def run(args):
    root = args.root.resolve()
    setup(root)
    work = root / args.sample
    index = args.index if args.index is not None else int(os.environ["SLURM_ARRAY_TASK_ID"])
    batches = job_batches(work, args.chunks_per_job)
    if not 0 <= index < len(batches):
        raise ValueError(f"Invalid remaining pack index {index}")
    batch = batches[index]
    marker = f"handoff-{args.chunks_per_job}-{index}.json" if args.chunks_per_job else f"handoff-{index}.json"
    run_pack(work / "plan.json", batch, work / "packs" / marker, args.workers, mode="buffer")
    receipts = controller.receipts_for(work, batch, buffered=True)
    print(f"{args.sample}: pack {index}, {sum(len(r['events']) for r in receipts.values()):,} paired events ready", flush=True)


def stage(args):
    root = args.root.resolve()
    setup(root)
    work = root / args.sample
    required = (
        controller.ready_seeds(work, buffered=True)
        if args.available_only
        else {seed for batch in controller.read(work / "batches.json") for seed, _ in batch}
    )
    controller.drain_pending(work, required)


def finish(args):
    root = args.root.resolve()
    setup(root)
    work = root / args.sample
    primary = {seed for batch in controller.read(work / "batches.json") for seed, _ in batch}
    if not primary.issubset(controller.ready_seeds(work, buffered=True)):
        raise RuntimeError(f"{args.sample}: primary generation is incomplete")
    controller.drain_pending(work, primary)
    # Reserve generation and final inventory use the same validated plan.
    # The original controller defaults to 16 workers.
    controller.finish(work, controller.read(work / "plan.json"))


def status(args):
    root = args.root.resolve()
    for sample in controller.SAMPLES:
        work = root / sample
        verified = controller.ready_seeds(work)
        generated = controller.ready_seeds(work, buffered=True)
        primary = {seed for batch in controller.read(work / "batches.json") for seed, _ in batch}
        missing = len(primary - generated)
        print(
            sample,
            "primary verified",
            len(primary & verified),
            "buffered",
            len(generated - verified),
            "primary missing",
            missing,
            "completed inventory",
            (work / "completed.json").is_file(),
            flush=True,
        )


def submit(args):
    root = args.root.resolve()
    manifest = setup(root)
    with campaign_lock(root):
        for sample in args.sample or controller.SAMPLES:
            work = root / sample
            phase = args.phase
            pack_name = f"clic380-handoff-{manifest['campaign_id']}-{sample}-{phase}"
            sliced = phase == "run" and args.chunks_per_job
            name = f"{pack_name}-c{args.chunks_per_job}" if sliced else pack_name
            if args.execute and subprocess.check_output(["squeue", "-h", "-r", "-u", getpass.getuser(), "-n", name], text=True).strip():
                print(f"{sample}: {phase} jobs already active", flush=True)
                continue
            if args.execute and phase == "run" and not sliced:
                queued = subprocess.check_output(["squeue", "-h", "-u", getpass.getuser(), "-o", "%j"], text=True).split()
                if any(job.startswith(f"{pack_name}-c") for job in queued):
                    print(f"{sample}: sliced {phase} jobs already active", flush=True)
                    continue
            ready = controller.ready_seeds(work, buffered=True)
            primary = {seed for batch in controller.read(work / "batches.json") for seed, _ in batch}
            if phase == "run":
                batches = job_batches(work, args.chunks_per_job)
                busy = set()
                if sliced:
                    # Whole packs that are still queued or running keep their chunks.
                    packs = controller.read(work / "remaining-batches.json")
                    busy = {seed for index in active_tasks(pack_name) if index < len(packs) for seed, _ in packs[index]}
                indices = [
                    i for i, batch in enumerate(batches) if any(seed not in ready for seed, _ in batch) and not any(seed in busy for seed, _ in batch)
                ]
                if args.max_packs is not None:
                    indices = indices[: args.max_packs]
                if not indices:
                    print(sample, "no missing generation packs", flush=True)
                    continue
            else:
                indices = None
                if phase == "finish" and not primary.issubset(ready):
                    print(sample, "primary generation is incomplete", flush=True)
                    continue
                if phase == "finish" and (work / "completed.json").is_file():
                    print(sample, "completed inventory already exists", flush=True)
                    continue
                if phase == "stage" and primary.issubset(controller.ready_seeds(work)):
                    print(sample, "primary chunks already transferred", flush=True)
                    continue
            cores = 2 if phase == "stage" else args.workers
            memory = 2 if phase == "stage" else args.memory_gib
            command = [
                "sbatch",
                "--parsable",
                f"--job-name={name}",
                f"--cpus-per-task={cores}",
                "--nodes=1",
                "--ntasks=1",
                "--hint=nomultithread",
                f"--mem={memory}G",
                f"--time={args.time or ('24:00:00' if phase == 'stage' else '08:00:00')}",
                f"--output={work}/logs/{phase}-%A_%a.log",
            ]
            if args.account:
                command.append(f"--account={args.account}")
            if args.partition:
                command.append(f"--partition={args.partition}")
            if indices is not None:
                array = ",".join(map(str, indices))
                command.append("--array=" + array + (f"%{args.concurrent_packs}" if args.concurrent_packs else ""))
            worker = [sys.executable, "-u", str(Path(__file__).resolve()), phase, str(root), sample]
            if phase == "run":
                worker.extend(("--workers", str(args.workers)))
                if sliced:
                    worker.extend(("--chunks-per-job", str(args.chunks_per_job)))
            command.append("--wrap=" + shlex.join(worker))
            print(shlex.join(command), flush=True)
            if args.execute:
                env = {key: value for key, value in os.environ.items() if not key.startswith("SBATCH_")}
                job = subprocess.check_output(command, text=True, env=env).strip()
                with (work / "submissions.jsonl").open("a") as stream:
                    stream.write(json.dumps({"phase": phase, "job": job, "indices": indices, "cores": cores, "memory_gib": memory}) + "\n")
                print("Submitted", sample, phase, job, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("export")
    command.add_argument("run", type=Path)
    command.add_argument("bundle", type=Path)
    command = commands.add_parser("prepare")
    command.add_argument("bundle", type=Path, help="Handover directory or standalone manifest JSON")
    command.add_argument("root", type=Path)
    command.add_argument("--image", type=Path, required=True)
    command.add_argument("--runtime")
    command.add_argument("--chunks-per-pack", type=controller.positive, default=64)
    command.add_argument("--scratch", type=Path, help="Generation scratch root, e.g. node-local disk; created on each node as needed")
    command.add_argument("--offline", action="store_true", help="Skip authenticated remote inventory verification")
    for phase in ("run", "stage", "finish"):
        command = commands.add_parser(phase)
        command.add_argument("root", type=Path)
        command.add_argument("sample", choices=controller.SAMPLES)
        if phase == "run":
            command.add_argument("index", type=int, nargs="?")
            command.add_argument("--chunks-per-job", type=controller.positive)
            command.add_argument("--workers", type=controller.positive, default=controller.WORKERS)
        if phase == "stage":
            command.add_argument("--available-only", action="store_true")
    command = commands.add_parser("status")
    command.add_argument("root", type=Path)
    command = commands.add_parser("submit")
    command.add_argument("root", type=Path)
    command.add_argument("--phase", choices=("run", "stage", "finish"), default="run")
    command.add_argument("--sample", choices=controller.SAMPLES, action="append")
    command.add_argument("--account")
    command.add_argument("--partition")
    command.add_argument("--workers", type=controller.positive, default=controller.WORKERS)
    command.add_argument("--memory-gib", type=controller.positive, default=96)
    command.add_argument("--time")
    command.add_argument("--concurrent-packs", type=controller.positive)
    command.add_argument("--max-packs", type=controller.positive)
    command.add_argument("--chunks-per-job", type=controller.positive, help="Submit small jobs of this many chunks instead of whole packs")
    command.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.command == "submit" and args.phase == "finish" and args.workers != controller.WORKERS:
        parser.error("The finalizer requires 16 workers")
    {"export": export, "prepare": prepare, "run": run, "stage": stage, "finish": finish, "status": status, "submit": submit}[args.command](args)


if __name__ == "__main__":
    main()
