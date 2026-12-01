"""Run one detector/sample of the direct Key4hep TFDS production."""

import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

from mlpf.utils import load_spec, resolve_path

REPO = Path(__file__).resolve().parents[2]
DETECTORS = ("cld", "clic", "ild", "idea")
SAMPLES = ("ttbar", "ww_fullhad", "qq", "z_qq", "z_tautau")
SEEDS_PER_BLOCK = 100_000
VERSIONS = {
    "cld": "3.5.0",
    "clic": "3.5.0",
    "ild": "0.3.0",
    "idea": "0.6.0",
}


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


def make_plan(args, spec):
    project = spec["project"]
    production = spec["productions"][args.detector]
    sample = production["samples"][args.sample]
    workspace = Path(resolve_path(production["workspace_dir"], spec))
    process = sample["process_name"]
    tag = "100k" if args.events == 100_000 else f"events_{args.events}"
    datasets = {}
    for view, key in (("pf", "tfds_mapping"), ("full", "tfds_full_mapping")):
        mapping = production[key][args.sample]
        datasets[view] = {
            **mapping,
            "version": VERSIONS[args.detector] if view == "pf" else "1.1.0",
            "config_ids": mapping["config_ids"][: args.configs] if args.configs else mapping["config_ids"],
        }
    return {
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
        "gen_script": sample["gen_script"],
        "gen_environment": {**production["gen_environment"], "CONFIG_DIR": resolve_path(production["config_dir"], spec)},
        "slurm_account": project.get("slurm_account"),
        "slurm_partition": production["slurm_partition"],
        "chunk_memory": max(production["memory"]["gen"], production["memory"]["post"], 4000),
        "chunk_runtime": args.chunk_runtime,
        "publish_memory": production["memory"]["tfds"],
        "seeds_per_job": args.seeds_per_job or (2 if args.detector == "idea" else 10),
        "local_python": str(Path(args.local_python).absolute()) if args.local_python else None,
    }


def apptainer(plan, image, *extra_binds):
    binds = dict.fromkeys([*plan["mounts"], str(REPO), *map(str, extra_binds)])
    return ["apptainer", "exec", *[argument for path in binds for argument in ("--bind", path)], image]


def worker_command(plan, *paths):
    if plan["local_python"]:
        prefix = [plan["local_python"]]
    else:
        prefix = [*apptainer(plan, plan["mlpf_image"], *paths), "python3"]
    return [*prefix, "-m", "mlpf.heptfds.key4hep_direct"]


def run_worker(plan, plan_path, command, inputs, output):
    return subprocess.run(
        [*worker_command(plan, plan_path.parent), command, str(plan_path), str(inputs), str(output)],
        cwd=REPO,
        check=True,
    )


def generate_seed(plan, seed, scratch, name):
    work = scratch / f"gen-{seed}"
    out = scratch / "root"
    root = out / plan["process"] / "root" / name
    for attempt in range(2):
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


def run_chunk(plan_path, start, stop, output):
    plan = json.loads(plan_path.read_text())
    scratch = Path(os.environ.get("SLURM_TMPDIR") or plan["scratch"])
    scratch.mkdir(parents=True, exist_ok=True)
    failed = []
    roots = []
    with TemporaryDirectory(prefix="mlpf-key4hep-", dir=scratch) as temporary:
        for seed in range(start, stop):
            name = f"reco_{plan['process']}_{seed}.root"
            legacy = Path(plan["legacy_root"]) / name
            if seed < plan["seed_range"][1] and legacy.is_file():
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
        command = worker_command(plan, plan_path.parent, temporary, Path(plan["legacy_root"]).parent)
        subprocess.run([*command, "encode", str(plan_path), str(inputs), str(output)], cwd=REPO, check=True)


def run_canary(plan):
    scratch = Path(os.environ.get("SLURM_TMPDIR") or plan["scratch"])
    scratch.mkdir(parents=True, exist_ok=True)
    seed = plan["seed_range"][0] + 2_000_000
    with TemporaryDirectory(prefix="mlpf-key4hep-canary-", dir=scratch) as temporary:
        work = Path(temporary)
        plan_path = work / "plan.json"
        write_json(plan_path, plan)
        run_chunk(plan_path, seed, seed + 1, work / "chunk")
        receipt = json.loads((work / "chunk" / "receipt.json").read_text())
        if not receipt["events"] or receipt["failed"]:
            raise RuntimeError(f"Generation canary failed for seed {seed}: {receipt}")
        print(f"Generation canary passed with {len(receipt['events'])} paired records for seed {seed}", flush=True)


def snakemake(args, plan, plan_path, config, target):
    configuration = plan_path.parent / "snakemake.json"
    write_json(configuration, {"plan": str(plan_path), "python": sys.executable, **config})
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
        "--jobs",
        str(args.jobs or (20 if args.detector == "idea" else 300)),
        "--keep-going",
        "--rerun-incomplete",
        "--retries",
        "1",
    ]
    if args.executor == "slurm":
        # The installed array executor can leave jobs unsubmitted if a
        # scheduling pass offers fewer tasks than its array limit.
        command.extend(["--max-jobs-per-timespan", "5/1s"])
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
        snakemake(args, plan, plan_path, {"chunks": remaining}, "wave")
    except subprocess.CalledProcessError:
        failed = {start for start in missing if not (work / "chunks" / start / "receipt.json").is_file()}
        if not failed or failed == missing:
            raise
        # A Slurm timeout or OOM can kill a whole allocation before its task
        # has a chance to write a receipt. Keep the successful chunks.
        retired.update({start: remaining[start] for start in failed})
        write_json(work / "retired.json", retired)
        print(f"Retired {len(failed)} incomplete chunks after Snakemake retries. See the Slurm logs for their failures.", flush=True)
    return True


def run_sample(args, plan, work):
    work.mkdir(parents=True, exist_ok=True)
    plan_path = work / "plan.json"
    if plan_path.exists():
        existing = json.loads(plan_path.read_text())
        # Earlier plans recorded the wave size, which only schedules the work.
        existing.pop("wave_seeds", None)
        if "chunk_runtime" in plan:
            existing.setdefault("chunk_runtime", 2880)
        plan["run_id"] = existing["run_id"]
        if existing != plan:
            raise ValueError(f"Production parameters differ from the saved plan in {plan_path}")
    else:
        plan["run_id"] = str(uuid4())
        write_json(plan_path, plan)

    published = work / "published.json"
    if published.exists():
        outputs = json.loads(published.read_text())["datasets"]
        if not all((Path(path) / "dataset_info.json").is_file() for path in outputs):
            raise ValueError("A published TFDS directory is missing")
        if (work / "chunks").exists():
            shutil.rmtree(work / "chunks")
        print(json.dumps(outputs, indent=2))
        return

    seed, legacy_stop = plan["seed_range"]
    stop = legacy_stop if plan["legacy_only"] else seed + SEEDS_PER_BLOCK
    reserve = seed + 1_000_000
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
        wave_size = max(minimum_seeds, wave_size)
        wave_stop = min(seed + wave_size, stop)
        chunks = {str(start): min(start + plan["seeds_per_job"], wave_stop) for start in range(seed, wave_stop, plan["seeds_per_job"])}
        is_new_wave = run_wave(args, plan, plan_path, chunks, retired)
        if args.dry_run:
            print(f"First wave: seeds [{seed}, {wave_stop}); target {plan['events']:,} paired events")
            return
        wave_accepted = 0
        for start in chunks:
            if start in retired:
                failed += retired[start] - int(start)
                continue
            chunk = work / "chunks" / start
            receipt = json.loads((chunk / "receipt.json").read_text())
            wave_accepted += len(receipt["events"])
            failed += len(receipt["failed"])
            done.append(str(chunk))
            all_chunks[start] = chunks[start]
        accepted += wave_accepted
        seed = wave_stop
        print(f"{plan['detector']}/{plan['sample']}: {accepted:,}/{plan['events']:,} paired events, {failed:,} failed seeds", flush=True)
        if is_new_wave:
            empty_waves = empty_waves + 1 if wave_accepted == 0 else 0
        if empty_waves == 2 and not plan["legacy_only"]:
            raise RuntimeError("Two consecutive waves yielded no events. Check the generation logs before resuming.")
        if not plan["legacy_only"] and seed == stop and seed < reserve and accepted < plan["events"]:
            seed, stop = reserve, reserve + SEEDS_PER_BLOCK
    if accepted < plan["events"]:
        raise RuntimeError(f"Seed range exhausted with {accepted:,}/{plan['events']:,} paired events")
    committed = work / "committed.json"
    write_json(committed, {"chunks": done, "failed_seeds": [seed for start, end in retired.items() for seed in range(int(start), end)]})
    snakemake(args, plan, plan_path, {"committed": str(committed), "chunks": all_chunks}, "published.json")
    shutil.rmtree(work / "chunks")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "chunk":
        _, plan, start, stop, output = argv
        run_chunk(Path(plan), int(start), int(stop), Path(output).resolve())
        return
    if argv and argv[0] == "publish":
        _, plan, committed, output = argv
        plan_path = Path(plan)
        settings = json.loads(plan_path.read_text())
        command = worker_command(settings, plan_path.parent, settings["output_root"])
        subprocess.run(
            [*command, "publish", plan, committed, settings["output_root"], "--receipt", str(Path(output).resolve())], cwd=REPO, check=True
        )
        return

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("detector", choices=DETECTORS)
    parser.add_argument("sample", choices=SAMPLES)
    parser.add_argument("--events", type=int, default=100_000, help="Paired TFDS records per sample")
    parser.add_argument("--jobs", type=int, help="Slurm tasks kept queued or running at once")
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
    parser.add_argument("--local-python", help="Run the TFDS worker in this Python environment instead of Apptainer")
    parser.add_argument("--executor", choices=("slurm", "local"), default="slurm")
    parser.add_argument("--snakemake", default="snakemake")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--canary", action="store_true", help="Generate one scratch seed and verify paired ArrayRecords")
    args = parser.parse_args(argv)
    for option in ("events", "jobs", "seeds_per_job", "wave_seeds", "configs", "chunk_runtime"):
        value = getattr(args, option)
        if value is not None and value < 1:
            parser.error(f"--{option.replace('_', '-')} must be positive")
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
        work = work_root / args.detector / args.sample / str(args.events)
        active = work_root / "active.json"
        if active.exists() and json.loads(active.read_text()) != str(work):
            raise RuntimeError(f"Resume the unfinished sample in {json.loads(active.read_text())} first")
        write_json(active, str(work))
        run_sample(args, plan, work)
        active.unlink()


if __name__ == "__main__":
    main()
