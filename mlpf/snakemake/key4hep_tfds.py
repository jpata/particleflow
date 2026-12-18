"""Run one detector/sample of the direct Key4hep TFDS production."""

import argparse
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from uuid import uuid4

from mlpf.heptfds.full_utils import CANDIDATE_FULL_VERSION
from mlpf.heptfds.ild_pf_edm4hep import PAIRED_VERSION as ILD_PF_VERSION
from mlpf.utils import load_spec, resolve_path

REPO = Path(__file__).resolve().parents[2]
DETECTORS = ("cld", "clic", "ild", "idea")
SAMPLES = ("ttbar", "ww_fullhad", "qq", "z_qq", "z_tautau")
SEEDS_PER_BLOCK = 100_000
RESERVE_SEED_OFFSET = 1_000_000
CANARY_SEED_OFFSET = 2_000_000
INDEPENDENT_SEED_SCHEME = "detector-disjoint-v1"
# Keep these allocations stable. Each sample has a primary and a reserve block
# of 100,000 seeds, plus a separate canary seed. The historical ranges stay
# below these allocations so fresh campaigns cannot reuse their events.
DETECTOR_SEED_BASES = {"cld": 10_000_000, "clic": 20_000_000, "ild": 30_000_000, "idea": 40_000_000}
SAMPLE_SEED_OFFSETS = {"ttbar": 0, "ww_fullhad": 100_000, "qq": 200_000, "z_qq": 300_000, "z_tautau": 400_000}
CLIC_365_SEED_OFFSET = 500_000
CLIC_365_SAMPLES = ("ttbar", "ww_fullhad", "qq")
VERSIONS = {
    "cld": "3.5.0",
    "clic": "3.5.0",
    "ild": ILD_PF_VERSION,
    "idea": "0.6.0",
}
LUMI_ACCOUNT = "project_465001293"
LUMI_CHUNKS_PER_NODE = 50
LUMI_SHARED_PACK_SIZE = 25
CHUNK_RECEIPTS_ARCHIVE = "chunk-receipts.tar.gz"


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


@contextmanager
def campaign_lock(work_root):
    work_root.mkdir(parents=True, exist_ok=True)
    with (work_root / "production.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"A detector/sample is already running under {work_root}") from error
        yield


def seed_start(detector, sample, cms_energy_gev=None):
    energy_offset = CLIC_365_SEED_OFFSET if detector == "clic" and cms_energy_gev == 365 else 0
    return DETECTOR_SEED_BASES[detector] + energy_offset + SAMPLE_SEED_OFFSETS[sample]


def make_plan(args, spec):
    project = spec["project"]
    production = spec["productions"][args.detector]
    sample = production["samples"][args.sample]
    workspace = Path(resolve_path(production["workspace_dir"], spec))
    tag = "100k" if args.events == 100_000 else f"events_{args.events}"
    clic_365 = getattr(args, "clic_365", False)
    process = sample["process_name"]
    gen_script = sample["gen_script"]
    if clic_365:
        process = process.removesuffix("_ecm380") + "_ecm365"
        gen_script = "scripts/tallinn/key4hep_clic_365.sh"
        tag += "_ecm365"
    datasets = {}
    for view, key in (("pf", "tfds_mapping"), ("full", "tfds_full_mapping")):
        mapping = production[key][args.sample]
        configs = production["tfds_full_mapping"][args.sample]["config_ids"] if args.detector == "ild" else mapping["config_ids"]
        datasets[view] = {
            **mapping,
            "version": VERSIONS[args.detector] if view == "pf" else CANDIDATE_FULL_VERSION,
            "config_ids": configs[: args.configs] if args.configs else configs,
        }
        if clic_365:
            datasets[view]["builder_path"] += "_365"
    plan = {
        "detector": args.detector,
        "sample": args.sample,
        "process": process,
        "events": args.events,
        "events_per_seed": sample["events_per_job"],
        "seed_range": sample["seed_range"],
        "datasets": datasets,
        "legacy_root": str((args.legacy_dir or workspace / "gen" / process / "root").resolve()),
        "legacy_post": (
            {}
            if args.legacy_dir
            else {
                "pf": str(workspace / "post" / process),
                "full": str(workspace.with_name(workspace.name + "_full") / "post" / process),
            }
        ),
        "legacy_only": args.legacy_only,
        "scratch": str((args.scratch_dir or Path(resolve_path(project["paths"]["scratch_root"], spec))).resolve()),
        "output_root": str((args.output_root or workspace.with_name(tag) / "tfds").resolve()),
        "gen_image": str(args.generation_image.resolve() if args.generation_image else resolve_path(production["gen_container"], spec)),
        "mlpf_image": resolve_path(project["container"], spec),
        "mounts": project["bind_mounts"],
        "gen_script": gen_script,
        "gen_environment": {**production["gen_environment"], "CONFIG_DIR": resolve_path(production["config_dir"], spec)},
        "slurm_account": project.get("slurm_account"),
        "slurm_partition": production["slurm_partition"],
        "chunk_memory": max(production["memory"]["gen"], production["memory"]["post"], 4000),
        "chunk_runtime": args.chunk_runtime,
        "publish_memory": production["memory"]["tfds"],
        "seeds_per_job": args.seeds_per_job or (2 if args.detector == "idea" else 10),
        "local_python": str(Path(args.local_python).absolute()) if args.local_python else None,
    }
    if clic_365:
        plan["cms_energy_gev"] = 365
    if not (args.legacy_only or args.legacy_dir or getattr(args, "reuse_legacy_seeds", False)):
        start = seed_start(args.detector, args.sample, plan.get("cms_energy_gev"))
        # seed_range spans reusable ROOT inputs. An empty interval starts the
        # generator at the first new seed and leaves no legacy split members.
        plan.update(seed_range=[start, start], legacy_post={}, seed_scheme=INDEPENDENT_SEED_SCHEME)
    if getattr(args, "lumi", False):
        plan.update(
            lumi=True,
            lumi_wave_seeds=args.wave_seeds,
            mlpf_image=plan["gen_image"],
            mounts=[],
            slurm_account=args.account,
            slurm_partition=args.partition,
            publish_partition="small",
            publish_runtime=720,
            legacy_root=str((args.legacy_dir or args.work_root / "legacy").resolve()),
            legacy_post={},
        )
    if getattr(args, "webdav_chunks", None):
        plan["publish_runtime"] = 1440
        pack_size = LUMI_CHUNKS_PER_NODE if args.partition == "standard" else LUMI_SHARED_PACK_SIZE
        plan["webdav"] = {
            "chunks": args.webdav_chunks,
            "tfds": args.webdav_tfds,
            "upload_slots": 4,
            "put_rate": "16M",
            "initial_wave_seeds": pack_size * plan["seeds_per_job"],
            "evict_local_tfds": args.evict_local_tfds,
        }
    if getattr(args, "import_grid_run", None):
        plan["grid_import"] = args.import_grid_run
    return plan


def apptainer(plan, image, *extra_binds):
    binds = dict.fromkeys([*plan["mounts"], str(REPO), *map(str, extra_binds)])
    return ["apptainer", "exec", *[argument for path in binds for argument in ("--bind", path)], image]


def worker_command(plan, *paths, webdav=False, module="mlpf.heptfds.key4hep_direct"):
    if plan["local_python"]:
        prefix = [plan["local_python"]]
    elif plan.get("lumi"):
        binds = [f"{REPO}:/repo:ro"]
        binds.extend(str(path) for path in dict.fromkeys(map(Path, paths)) if path.exists())
        environment = ["PYTHONPATH=/repo"]
        if webdav:
            from scripts.tfds_webdav_client import default_proxy

            binds.append(f"{default_proxy().resolve()}:/key4hep-proxy.pem:ro")
            environment.append("X509_USER_PROXY=/key4hep-proxy.pem")
        prefix = [
            *lumi_container("exec", "/repo", binds, *environment),
            plan["mlpf_image"],
            "/opt/pf-python/bin/python3.11",
        ]
    else:
        prefix = [*apptainer(plan, plan["mlpf_image"], *paths), "python3"]
    return [*prefix, "-m", module]


def run_worker(plan, plan_path, command, inputs, output):
    return subprocess.run(
        [*worker_command(plan, plan_path.parent), command, str(plan_path), str(inputs), str(output)],
        cwd=REPO,
        check=True,
    )


def lumi_container(action, cwd, binds, *extra_env):
    env = [
        "PYTHONDONTWRITEBYTECODE=1",
        "PYTHONUNBUFFERED=1",
        "OMP_NUM_THREADS=1",
        "OPENBLAS_NUM_THREADS=1",
        "MKL_NUM_THREADS=1",
        "NUMEXPR_NUM_THREADS=1",
        "TF_NUM_INTRAOP_THREADS=1",
        "TF_NUM_INTEROP_THREADS=1",
    ]
    return [
        os.environ.get("KEY4HEP_CONTAINER_RUNTIME", "singularity"),
        action,
        "--cleanenv",
        "--containall",
        "--no-mount",
        "hostfs,bind-paths,cwd",
        "--pwd",
        cwd,
        *[arg for bind in binds for arg in ("--bind", bind)],
        "--env",
        ",".join([*env, *extra_env]),
    ]


def generate_seed(plan, seed, scratch, name):
    work = scratch / f"gen-{seed}"
    out = scratch / "root"
    root = out / plan["process"] / "root" / name
    for attempt in range(2):
        if plan.get("lumi"):
            command = [
                *lumi_container("run", "/", [f"{scratch}:/job"], "WORK_ROOT=/job/work"),
                plan["gen_image"],
                "generate",
                plan["detector"],
                plan["process"],
                str(seed),
                "/job/root",
                str(plan["events_per_seed"]),
            ]
        else:
            work.mkdir()
            environment = {
                **plan["gen_environment"],
                "NEV": str(plan["events_per_seed"]),
                "WORKDIR": str(work),
                "OUTDIR": str(out),
            }
            command = apptainer(plan, plan["gen_image"], scratch)
            command.extend(["env", *(f"{key}={value}" for key, value in environment.items()), "bash", plan["gen_script"], plan["process"], str(seed)])
        try:
            subprocess.run(command, cwd=REPO, check=True)
            if root.is_file():
                return root
            print(f"Seed {seed} attempt {attempt + 1} produced no ROOT file", flush=True)
        except subprocess.CalledProcessError as error:
            print(f"Seed {seed} attempt {attempt + 1} exited with status {error.returncode}", flush=True)
        finally:
            if work.exists():
                shutil.rmtree(work)
        root.unlink(missing_ok=True)
    return None


def generate_chunk(plan, plan_path, start, stop, output):
    scratch = Path(plan["scratch"] if plan.get("lumi") else os.environ.get("SLURM_TMPDIR") or plan["scratch"])
    scratch.mkdir(parents=True, exist_ok=True)
    failed = []
    roots = []
    began = monotonic()
    legacy_start, legacy_stop = plan["seed_range"]
    with TemporaryDirectory(prefix="mlpf-key4hep-", dir=scratch) as temporary:
        for seed in range(start, stop):
            name = f"reco_{plan['process']}_{seed}.root"
            legacy = Path(plan["legacy_root"]) / name
            if legacy_start <= seed < legacy_stop and legacy.is_file():
                source = legacy
            elif plan["legacy_only"]:
                source = None
            else:
                source = generate_seed(plan, seed, Path(temporary), name)
            if source is None:
                failed.append(seed)
            else:
                roots.append([seed, str(source)])
        inputs = Path(temporary) / "inputs.json"
        write_json(inputs, {"roots": roots, "failed": failed})
        legacy_binds = [Path(plan["legacy_root"]).parent] if legacy_start < legacy_stop else []
        command = worker_command(plan, plan_path.parent, temporary, *legacy_binds)
        encode_start = monotonic()
        subprocess.run([*command, "encode", str(plan_path), str(inputs), str(output)], cwd=REPO, check=True)
        if plan.get("lumi"):
            receipt = json.loads((output / "receipt.json").read_text())
            print(
                f"Chunk {start}:{stop}: {len(receipt['events'])} paired events, "
                f"generation/input {encode_start - began:.1f}s, encoding {monotonic() - encode_start:.1f}s, "
                f"ROOT {sum(Path(path).stat().st_size for _, path in roots)} bytes, "
                f"ArrayRecord {sum(path.stat().st_size for path in output.glob('*.array_record'))} bytes",
                flush=True,
            )


def check_chunk_seeds(plan, start, stop):
    if plan.get("seed_scheme") != INDEPENDENT_SEED_SCHEME:
        return
    primary = seed_start(plan["detector"], plan["sample"], plan.get("cms_energy_gev"))
    reserve = primary + RESERVE_SEED_OFFSET
    canary = primary + CANARY_SEED_OFFSET
    blocks = ((primary, primary + SEEDS_PER_BLOCK), (reserve, reserve + SEEDS_PER_BLOCK), (canary, canary + 1))
    if plan["seed_range"] != [primary, primary] or not any(low <= start < stop <= high for low, high in blocks):
        raise ValueError(f"Chunk [{start}, {stop}) is outside the seed allocation for {plan['detector']}/{plan['sample']}")


def run_chunk(plan_path, start, stop, output, *, mode="inline"):
    plan = json.loads(plan_path.read_text())
    check_chunk_seeds(plan, start, stop)
    if "webdav" not in plan:
        if mode != "inline":
            raise ValueError("Buffering requires WebDAV chunk output")
        generate_chunk(plan, plan_path, start, stop, output)
        return

    from mlpf.heptfds.key4hep_webdav import (
        RECORD_VIEWS,
        check_uploads,
        upload_chunk,
        upload_failure,
    )

    workspace = plan_path.parent
    locks = workspace / "webdav-chunk-locks"
    locks.mkdir(exist_ok=True)
    with (locks / str(start)).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (output / "receipt.json").is_file():
            return
        if mode == "inline":
            check_uploads(workspace)
        pending = workspace / "webdav-pending" / str(start)
        receipt_path = pending / "receipt.json"
        if not receipt_path.is_file():
            if mode == "stageout":
                return
            generate_chunk(plan, plan_path, start, stop, pending)
        if mode == "buffer":
            return
        receipt = json.loads(receipt_path.read_text())
        if "webdav_records" not in receipt:
            try:
                if mode == "stageout":
                    receipt["webdav_records"] = upload_chunk(plan, workspace, pending, start, ignore_pause=True)
                else:
                    receipt["webdav_records"] = upload_chunk(plan, workspace, pending, start)
                write_json(receipt_path, receipt)
            except (OSError, RuntimeError, ValueError):
                if mode == "inline":
                    upload_failure(workspace)
                raise
        for view in RECORD_VIEWS:
            (pending / f"{view}.array_record").unlink(missing_ok=True)
        output.parent.mkdir(exist_ok=True)
        pending.rename(output)
        print(f"Chunk {start}:{stop} uploaded and verified; local ArrayRecords released", flush=True)


def run_pack(plan_path, chunks, output, workers, *, mode="inline"):
    """Use the cores of a single Slurm job step for independent chunk workers."""
    workspace = plan_path.parent
    pending = [
        (int(start), stop, workspace / "chunks" / start) for start, stop in chunks if not (workspace / "chunks" / start / "receipt.json").is_file()
    ]
    failed = []
    chunk_worker = run_chunk if mode == "inline" else partial(run_chunk, mode=mode)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = [pool.submit(chunk_worker, plan_path, start, stop, path) for start, stop, path in pending]
        for (start, _, _), task in zip(pending, tasks):
            try:
                task.result()
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
                print(f"Chunk {start} failed: {error}", file=sys.stderr, flush=True)
                failed.append(start)
    if failed:
        raise RuntimeError(f"Incomplete chunks in pack: {failed}")
    output.parent.mkdir(exist_ok=True)
    write_json(output, {"chunks": [start for start, _ in chunks]})


def run_canary(plan):
    scratch = Path(plan["scratch"] if plan.get("lumi") else os.environ.get("SLURM_TMPDIR") or plan["scratch"])
    scratch.mkdir(parents=True, exist_ok=True)
    seed = plan["seed_range"][0] + CANARY_SEED_OFFSET
    with TemporaryDirectory(prefix="mlpf-key4hep-canary-", dir=scratch) as temporary:
        work = Path(temporary)
        plan_path = work / "plan.json"
        write_json(plan_path, plan)
        run_chunk(plan_path, seed, seed + 1, work / "chunk")
        receipt = json.loads((work / "chunk" / "receipt.json").read_text())
        if not receipt["events"] or receipt["failed"]:
            raise RuntimeError(f"Generation canary failed for seed {seed}: {receipt}")
        print(f"Generation canary passed with {len(receipt['events'])} paired records for seed {seed}", flush=True)


def wave_config(plan_path, config, frozen=False):
    settings = {"plan": str(plan_path), "python": sys.executable, **config}
    path = plan_path.parent / "snakemake.json"
    if frozen:
        # Workers may start days after submission. Keep each wave's task list
        # at a stable path so neither a restart nor a top-up can change it.
        directory = plan_path.parent / "wave-configs"
        directory.mkdir(exist_ok=True)
        digest = sha256(json.dumps(settings).encode()).hexdigest()
        path = directory / f"{digest}.json"
        if path.exists():
            if json.loads(path.read_text()) != settings:
                raise ValueError(f"Frozen Snakemake config was modified: {path}")
            return path
    write_json(path, settings)
    return path


def freeze_waves(args):
    return getattr(args, "freeze_waves", False) or getattr(args, "jobs", None) == "unlimited"


def snakemake(args, plan, plan_path, config, target):
    jobs = args.jobs or (20 if args.detector == "idea" else 300)
    bulk_wave = jobs == "unlimited" and target == "wave"
    array_wave = bulk_wave and not getattr(args, "no_slurm_arrays", False)
    frozen = freeze_waves(args) and target == "wave"
    packed = plan.get("lumi") and args.executor == "slurm" and target == "wave" and (plan["slurm_partition"] == "standard" or "webdav" in plan)
    if packed:
        node_width = LUMI_CHUNKS_PER_NODE if plan["slurm_partition"] == "standard" else LUMI_SHARED_PACK_SIZE
        width = min(jobs, node_width)
        jobs //= width
        chunks = list(config["chunks"].items())
        packs = [chunks[offset : offset + width] for offset in range(0, len(chunks), width)]
        config = {**config, "packs": {f"{pack[0][0]}-{pack[-1][0]}": pack for pack in packs}}
    configuration = wave_config(plan_path, config, frozen=frozen)
    command = [
        args.snakemake,
        "--snakefile",
        str(REPO / "mlpf/snakemake/key4hep_tfds.smk"),
        "--directory",
        str(plan_path.parent),
        "--configfile",
        str(configuration),
        "--executor",
        args.executor,
        "--cores" if args.executor == "local" else "--jobs",
        str(jobs),
        "--rerun-incomplete",
        "--retries",
        "0" if "webdav" in plan else "1",
    ]
    if "webdav" not in plan:
        command.append("--keep-going")
    if frozen:
        command.extend(["--scheduler", "greedy"])
    if array_wave:
        # Keep the arrays small to bound the encoded per-task commands passed to sbatch.
        command.extend(["--slurm-array-jobs", "produce_chunk", "--slurm-array-limit", "16"])
    if bulk_wave:
        command.extend(["--slurm-init-seconds-before-status-checks", "60", "--seconds-between-status-checks", "60"])
    if args.executor == "slurm" and not array_wave:
        command.extend(["--max-jobs-per-timespan", "5/1s"])
        if plan.get("lumi"):
            command.extend(["--latency-wait", "60", "--seconds-between-status-checks", "60"])
    if args.dry_run:
        command.append("--dry-run")
    env = {
        **os.environ,
        "PYTHONPATH": str(REPO),
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "KERAS_BACKEND": "torch",
    }
    subprocess.run([*command, target], cwd=REPO, env=env, check=True)


def run_wave(args, plan, plan_path, chunks, retired):
    remaining = {start: stop for start, stop in chunks.items() if start not in retired}
    work = plan_path.parent
    missing = {start for start in remaining if not (work / "chunks" / start / "receipt.json").is_file()}
    if not missing:
        return False
    try:
        prune_completed = (plan and plan.get("lumi")) or freeze_waves(args)
        runnable = {start: stop for start, stop in remaining.items() if start in missing} if prune_completed else remaining
        snakemake(args, plan, plan_path, {"chunks": runnable}, "wave")
    except subprocess.CalledProcessError:
        if plan and "webdav" in plan:
            raise
        failed = {start for start in missing if not (work / "chunks" / start / "receipt.json").is_file()}
        if not failed or failed == missing:
            raise
        # A Slurm timeout or OOM can kill a whole allocation before its task
        # has a chance to write a receipt. Keep the successful chunks.
        retired.update({start: remaining[start] for start in failed})
        write_json(work / "retired.json", retired)
        print(f"Retired {len(failed)} incomplete chunks after Snakemake retries. See the Slurm logs for their failures.", flush=True)
    return True


def archive_chunk_receipts(work, receipts):
    with TemporaryDirectory(prefix=".chunk-receipts-", dir=work) as temporary:
        staged = Path(temporary) / CHUNK_RECEIPTS_ARCHIVE
        with tarfile.open(staged, "w:gz", compresslevel=3) as archive:
            for receipt in receipts:
                archive.add(receipt, arcname=f"chunks/{receipt.parent.name}/receipt.json", recursive=False)
        staged.replace(work / CHUNK_RECEIPTS_ARCHIVE)


def cleanup_chunks(work, webdav):
    # A resumed run may have been published before receipt archiving was added.
    if not (work / CHUNK_RECEIPTS_ARCHIVE).is_file():
        receipts = sorted((work / "chunks").glob("*/receipt.json"))
        if receipts:
            archive_chunk_receipts(work, receipts)
    directories = ["chunks"]
    if webdav:
        directories.extend(("webdav-chunk-locks", "webdav-pending", "webdav-upload-slots"))
    for name in directories:
        directory = work / name
        if directory.exists():
            shutil.rmtree(directory)


def finish_publication(plan, work, receipt):
    outputs = receipt["datasets"]
    if plan.get("webdav", {}).get("evict_local_tfds"):
        if not outputs or len(receipt.get("webdav_datasets", {})) != len(outputs):
            raise ValueError("A verified WebDAV publication receipt is required to release local TFDS")
        root = Path(plan["output_root"])
        for path in map(Path, outputs):
            resolved = path.resolve()
            if path.is_symlink() or not resolved.is_relative_to(root) or resolved == root:
                raise ValueError(f"TFDS path is outside this run's output directory: {path}")
            evicted = path.with_name(f".{path.name}-evicted-{plan['run_id']}")
            if path.exists():
                metadata = json.loads((path / "metadata.json").read_text())
                if metadata.get("key4hep_run_id") != plan["run_id"]:
                    raise ValueError(f"Local TFDS directory is not owned by this run: {path}")
                path.rename(evicted)
            if evicted.exists():
                shutil.rmtree(evicted)
    elif not all((Path(path) / "dataset_info.json").is_file() for path in outputs):
        raise ValueError("A published TFDS directory is missing")
    cleanup_chunks(work, "webdav" in plan)
    return receipt.get("webdav_datasets", outputs)


def frozen_chunks(args, plan_path, chunks):
    frozen_path = getattr(args, "frozen_wave", None)
    if not frozen_path:
        return chunks
    settings = json.loads(frozen_path.read_text())
    if settings.get("plan") != str(plan_path) or settings.get("chunks") != chunks:
        raise ValueError(f"Frozen first wave does not match the saved plan and seed ranges: {frozen_path}")
    return settings["chunks"]


def run_sample(args, plan, work):
    work.mkdir(parents=True, exist_ok=True)
    plan_path = work / "plan.json"
    if plan_path.exists():
        existing = json.loads(plan_path.read_text())
        # Earlier plans recorded the wave size, which only schedules the work.
        existing.pop("wave_seeds", None)
        if plan.get("lumi"):
            existing.setdefault("lumi_wave_seeds", plan["lumi_wave_seeds"])
            existing.setdefault("publish_partition", plan["publish_partition"])
            existing.setdefault("publish_runtime", plan["publish_runtime"])
        if "chunk_runtime" in plan:
            existing.setdefault("chunk_runtime", 2880)
        if (
            plan.get("datasets", {}).get("full", {}).get("version") == CANDIDATE_FULL_VERSION
            and existing.get("datasets", {}).get("full", {}).get("version") == "1.1.0"
        ):
            # Committed chunks use the schema from the original generation plan.
            plan["datasets"]["full"]["version"] = "1.1.0"
        pf = plan.get("datasets", {}).get("pf", {})
        saved_pf = existing.get("datasets", {}).get("pf", {})
        if pf.get("version") == ILD_PF_VERSION and saved_pf.get("version") == "0.3.0" and saved_pf.get("config_ids") == [1]:
            pf.update(version="0.3.0", config_ids=[1])
        plan["run_id"] = existing["run_id"]
        if existing != plan:
            raise ValueError(f"Production parameters differ from the saved plan in {plan_path}")
    else:
        if getattr(args, "frozen_wave", None):
            raise ValueError(f"Cannot resume a frozen wave without its saved plan: {plan_path}")
        plan["run_id"] = str(uuid4())
        write_json(plan_path, plan)

    if "webdav" in plan:
        from mlpf.heptfds.key4hep_webdav import upload_failure

        upload_failure(work, reset=True)

    published = work / "published.json"
    if published.exists():
        outputs = finish_publication(plan, work, json.loads(published.read_text()))
        print(json.dumps(outputs, indent=2))
        return

    if "grid_import" in plan and not args.dry_run and not (work / "grid_import.json").exists():
        from scripts.tfds_webdav_client import default_proxy

        proxy = default_proxy().resolve()
        if not proxy.is_file():
            raise ValueError("Set X509_USER_PROXY to a readable Grid proxy before the job starts")
        command = worker_command(plan, work, proxy, module="mlpf.heptfds.key4hep_import")
        subprocess.run([*command, str(plan_path)], cwd=REPO, check=True)

    seed, legacy_stop = plan["seed_range"]
    stop = legacy_stop if plan["legacy_only"] else seed + SEEDS_PER_BLOCK
    reserve = seed + RESERVE_SEED_OFFSET
    done = []
    all_chunks = {}
    accepted = failed = 0
    empty_waves = 0
    retired_path = work / "retired.json"
    retired = json.loads(retired_path.read_text()) if retired_path.exists() else {}
    # A wave covers every seed still needed, so Snakemake keeps --jobs tasks
    # in the queue until the last ones drain; later waves only top up failures.
    # Keep two independent allocations in short top-up waves when generating.
    # A single failed allocation can then be distinguished from a failed wave.
    minimum_seeds = (1 if plan["legacy_only"] else 2) * plan["seeds_per_job"]
    while accepted < plan["events"] and seed < stop:
        needed = (plan["events"] - accepted + plan["events_per_seed"] - 1) // plan["events_per_seed"]
        wave_size = min(args.wave_seeds or needed, needed)
        first_wave = seed == plan["seed_range"][0]
        if first_wave and "webdav" in plan:
            wave_size = min(wave_size, plan["webdav"].get("initial_wave_seeds", wave_size))
        wave_size = max(minimum_seeds, wave_size)
        wave_stop = min(seed + wave_size, stop)
        chunks = {str(start): min(start + plan["seeds_per_job"], wave_stop) for start in range(seed, wave_stop, plan["seeds_per_job"])}
        if first_wave:
            chunks = frozen_chunks(args, plan_path, chunks)
        is_new_wave = run_wave(args, plan, plan_path, chunks, retired)
        if args.dry_run:
            print(f"First wave: seeds [{seed}, {wave_stop}); target {plan['events']:,} paired events")
            return
        wave_accepted = 0
        for start, chunk_stop in chunks.items():
            if start in retired:
                failed += retired[start] - int(start)
                continue
            chunk = work / "chunks" / start
            receipt = json.loads((chunk / "receipt.json").read_text())
            wave_accepted += len(receipt["events"])
            failed += len(receipt["failed"])
            done.append(str(chunk))
            all_chunks[start] = chunk_stop
        accepted += wave_accepted
        seed = wave_stop
        print(f"{plan['detector']}/{plan['sample']}: {accepted:,}/{plan['events']:,} paired events, {failed:,} failed seeds", flush=True)
        if is_new_wave:
            empty_waves = empty_waves + 1 if wave_accepted == 0 else 0
        if first_wave and "webdav" in plan and wave_accepted == 0:
            raise RuntimeError("The initial WebDAV pack yielded no events. Inspect its logs before scaling up.")
        if empty_waves == 2 and not plan["legacy_only"]:
            raise RuntimeError("Two consecutive waves yielded no events. Check the generation logs before resuming.")
        if not plan["legacy_only"] and seed == stop and seed < reserve and accepted < plan["events"]:
            seed, stop = reserve, reserve + SEEDS_PER_BLOCK
    if accepted < plan["events"]:
        raise RuntimeError(f"Seed range exhausted with {accepted:,}/{plan['events']:,} paired events")
    committed = work / "committed.json"
    write_json(committed, {"chunks": done, "failed_seeds": [seed for start, end in retired.items() for seed in range(int(start), end)]})
    snakemake(args, plan, plan_path, {"committed": str(committed), "chunks": all_chunks}, "published.json")
    if "webdav" in plan:
        outputs = finish_publication(plan, work, json.loads(published.read_text()))
        print(json.dumps(outputs, indent=2))
    else:
        cleanup_chunks(work, False)


def publish(plan_path, committed, output_path):
    settings = json.loads(plan_path.read_text())
    chunks = json.loads(Path(committed).read_text())["chunks"]
    archive_chunk_receipts(plan_path.parent, [Path(chunk) / "receipt.json" for chunk in chunks])
    remote = "webdav" in settings
    local_receipt = plan_path.parent / "local-publication.json" if remote else output_path
    if not remote or not local_receipt.exists():
        if remote:
            Path(settings["scratch"]).mkdir(parents=True, exist_ok=True)
        command = worker_command(settings, plan_path.parent, settings["output_root"], settings["scratch"], webdav=remote)
        subprocess.run(
            [*command, "publish", str(plan_path), committed, settings["output_root"], "--receipt", str(local_receipt)],
            cwd=REPO,
            check=True,
        )
    if remote:
        from mlpf.heptfds.key4hep_webdav import upload_datasets

        published = json.loads(local_receipt.read_text())
        published["webdav_datasets"] = upload_datasets(settings, published)
        write_json(output_path, published)


def validate_grid_options(parser, args):
    if args.import_grid_run:
        from scripts.tfds_webdav_client import https_url

        if args.lumi or args.legacy_only or args.canary or args.wave_seeds:
            parser.error("--import-grid-run requires a local-site production with default waves")
        try:
            args.import_grid_run = https_url(args.import_grid_run)
        except ValueError as error:
            parser.error(str(error))
    if args.evict_local_tfds and not (args.webdav_chunks and args.webdav_tfds):
        parser.error("--evict-local-tfds requires a WebDAV production")
    if args.webdav_chunks or args.webdav_tfds:
        from scripts.tfds_webdav_client import default_proxy, https_url

        if not (args.webdav_chunks and args.webdav_tfds and args.lumi and not args.canary and args.detector == "cld"):
            parser.error("WebDAV offload requires both URLs and a CLD --lumi production")
        try:
            args.webdav_chunks = https_url(args.webdav_chunks)
            args.webdav_tfds = https_url(args.webdav_tfds)
        except ValueError as error:
            parser.error(str(error))
        if args.webdav_chunks == args.webdav_tfds:
            parser.error("Use separate WebDAV collections for intermediate and final files")
        if not args.dry_run and not default_proxy().is_file():
            parser.error("Set X509_USER_PROXY to a readable Grid proxy before the job starts")
        if not args.dry_run and not os.environ.get("SLURM_JOB_ID"):
            parser.error("Start the WebDAV production driver in a Slurm allocation")


def job_limit(value):
    return "unlimited" if value == "unlimited" else int(value)


def validate_clic_365(parser, args):
    if not args.clic_365:
        return
    if args.detector != "clic" or args.sample not in CLIC_365_SAMPLES or args.lumi:
        parser.error("--clic-365 requires the local-site CLIC ttbar, ww_fullhad or qq sample")
    if args.legacy_only or args.legacy_dir or args.reuse_legacy_seeds:
        parser.error("--clic-365 uses new 365 GeV generation, not historical CLIC inputs")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "chunk":
        _, plan, start, stop, output = argv
        run_chunk(Path(plan), int(start), int(stop), Path(output).resolve())
        return
    if argv and argv[0] == "pack":
        _, plan, chunks, output, workers = argv
        run_pack(Path(plan), json.loads(chunks), Path(output).resolve(), int(workers))
        return
    if argv and argv[0] == "publish":
        _, plan, committed, output = argv
        plan_path = Path(plan)
        with (plan_path.parent / "publication.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            publish(plan_path, committed, Path(output).resolve())
        return

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("detector", choices=DETECTORS)
    parser.add_argument("sample", choices=SAMPLES)
    parser.add_argument("--events", type=int, default=100_000, help="Paired TFDS records per sample")
    parser.add_argument("--jobs", type=job_limit, help="Slurm tasks kept queued or running at once, or 'unlimited' for local-site Slurm")
    parser.add_argument("--freeze-waves", action="store_true", help="Use immutable Snakemake wave manifests and skip receipted chunks on resume")
    parser.add_argument("--no-slurm-arrays", action="store_true", help="Submit individual Slurm jobs even when --jobs is unlimited")
    parser.add_argument("--frozen-wave", type=Path, help="Resume from an exact saved first-wave Snakemake config")
    parser.add_argument("--seeds-per-job", type=int)
    parser.add_argument("--wave-seeds", type=int, help="Cap the seeds submitted per wave; each wave drains fully before the next starts")
    parser.add_argument("--chunk-runtime", type=int, default=2880, help="Slurm time limit for one chunk in minutes")
    parser.add_argument("--configs", type=int, help="Use the first N configurations of each dataset for testing")
    parser.add_argument("--work-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--scratch-dir", type=Path)
    parser.add_argument("--generation-image", type=Path)
    parser.add_argument("--legacy-dir", type=Path, help="Override the original ROOT directory")
    parser.add_argument("--legacy-only", action="store_true", help="Use only existing ROOT files")
    parser.add_argument("--reuse-legacy-seeds", action="store_true", help="Opt in to the historical shared seed ranges and reuse original ROOT")
    parser.add_argument("--clic-365", action="store_true", help="Generate CLIC at 365 GeV with its own seeds and TFDS names")
    parser.add_argument("--local-python", help="Run the TFDS worker in this Python environment instead of Apptainer")
    parser.add_argument("--executor", choices=("slurm", "local"), default="slurm")
    parser.add_argument("--snakemake", default="snakemake")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--canary", action="store_true", help="Generate one scratch seed and verify paired ArrayRecords")
    parser.add_argument("--lumi", action="store_true", help="Use the LUMI offline SIF for generation and TFDS workers")
    parser.add_argument("--account", default=LUMI_ACCOUNT, help="LUMI Slurm project account")
    parser.add_argument("--partition", choices=("small", "standard"), default="small", help="LUMI chunk partition")
    parser.add_argument("--webdav-chunks", help="WebDAV collection for verified intermediate ArrayRecords")
    parser.add_argument("--webdav-tfds", help="WebDAV collection for the final TFDS datasets")
    parser.add_argument("--evict-local-tfds", action="store_true", help="Release local TFDS after verifying final WebDAV files")
    parser.add_argument("--import-grid-run", help="Import complete pairs from an earlier Grid ArrayRecord run before local generation")
    args = parser.parse_args(argv)
    validate_grid_options(parser, args)
    validate_clic_365(parser, args)
    for option in ("events", "jobs", "seeds_per_job", "wave_seeds", "configs", "chunk_runtime"):
        value = getattr(args, option)
        if value is not None and value != "unlimited" and value < 1:
            parser.error(f"--{option.replace('_', '-')} must be positive")
    if args.jobs == "unlimited" and (args.lumi or args.executor != "slurm"):
        parser.error("--jobs unlimited requires local-site Slurm")
    if args.frozen_wave and (args.jobs != "unlimited" or args.dry_run or args.canary):
        parser.error("--frozen-wave requires resuming a saved production with --jobs unlimited")
    if args.lumi:
        if not (args.work_root and args.scratch_dir and args.output_root and args.generation_image):
            parser.error("--lumi requires --work-root, --scratch-dir, --output-root and --generation-image")
        if args.local_python:
            parser.error("--lumi uses the analysis Python bundled in the offline SIF")
        if not re.fullmatch(r"project_[0-9]+", args.account):
            parser.error("--account must be a LUMI project_<number> account")
        root = Path("/scratch", args.account).resolve()
        for path in (args.work_root, args.scratch_dir, args.output_root):
            if not path.resolve().is_relative_to(root) or path.resolve() == root:
                parser.error(f"LUMI work and output paths must be below /scratch/{args.account}")
        worker_limit = 200 if args.partition == "small" or args.webdav_chunks else 256
        args.jobs = args.jobs or (1 if args.executor == "local" else worker_limit)
        if args.jobs > worker_limit:
            parser.error(f"This LUMI configuration permits at most {worker_limit} workers")
        if args.partition == "standard" and args.detector != "cld":
            parser.error("packed standard allocations are sized for CLD")
        if args.partition == "standard" and args.chunk_runtime > 2880:
            parser.error("LUMI standard jobs are limited to 48 hours")
        if not args.dry_run and not os.environ.get("SLURM_JOB_ID") and (args.canary or args.executor == "local"):
            parser.error("run generation or local execution in a Slurm allocation on LUMI")
        if not (args.dry_run or args.canary) and args.executor == "local" and args.jobs > int(os.environ.get("SLURM_CPUS_PER_TASK", "1")):
            parser.error("local workers exceed the CPUs requested for this Slurm task")
    spec = load_spec(REPO / "particleflow_spec.yaml")
    plan = make_plan(args, spec)
    if args.legacy_only and args.events > (plan["seed_range"][1] - plan["seed_range"][0]) * plan["events_per_seed"]:
        parser.error("--legacy-only cannot reach the requested event count")
    if args.dry_run:
        with TemporaryDirectory(prefix="key4hep-dry-run-") as temp:
            run_sample(args, plan, Path(temp))
        return
    if not args.legacy_only and not Path(plan["gen_image"]).is_file():
        parser.error(f"Generation image is missing: {plan['gen_image']}; build it or pass --generation-image")
    if args.canary:
        if args.legacy_only:
            parser.error("--canary requires generation")
        run_canary(plan)
        return
    Path(plan["output_root"]).mkdir(parents=True, exist_ok=True)
    storage = Path(resolve_path(spec["project"]["paths"]["storage_root"], spec))
    work_root = (args.work_root or storage / ".key4hep_tfds").resolve()
    with campaign_lock(work_root):
        campaign = "clic_365" if args.clic_365 else args.detector
        work = work_root / campaign / args.sample / str(args.events)
        active = work_root / "active.json"
        if active.exists() and json.loads(active.read_text()) != str(work):
            raise RuntimeError(f"Resume the unfinished sample in {json.loads(active.read_text())} first")
        write_json(active, str(work))
        run_sample(args, plan, work)
        active.unlink()


if __name__ == "__main__":
    main()
