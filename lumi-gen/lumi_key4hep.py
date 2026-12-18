"""Plan, run, and stage the offline Key4hep ROOT campaign on LUMI."""

import argparse
import fcntl
import hashlib
import json
import re
import shlex
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_IMAGE = HERE / "key4hep-v1.4.0-offline.sif"
DEFAULT_REMOTE = "https://xrootd.hep.kbfi.ee:1094/store/user/jpata/mlpf/root/key4hep/v1.4.0"


@dataclass(frozen=True)
class Shard:
    detector: str
    process: str
    seed: int
    events: int

    @property
    def key(self):
        return Path(self.detector, self.process, str(self.seed))

    @property
    def stem(self):
        return f"reco_{self.process}_{self.seed}"

    def ready_dir(self, workspace):
        return workspace / "shards" / self.key


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


@contextmanager
def lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def digest_file(path, algorithm="sha256"):
    digest = hashlib.new(algorithm)
    size = 0
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            size += len(block)
            digest.update(block)
    return size, digest.hexdigest()


def read_image_checksum(image):
    checksum, name = Path(f"{image}.sha256").read_text().strip().split(maxsplit=1)
    if not re.fullmatch(r"[0-9a-fA-F]{64}", checksum) or name.lstrip(" *") != image.name:
        raise ValueError(f"invalid SHA-256 sidecar for {image}")
    return checksum.lower()


def plan(args):
    import yaml

    workspace = args.workspace
    if workspace.exists():
        raise ValueError(f"workspace already exists: {workspace}")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", workspace.name):
        raise ValueError("use a run directory name containing letters, digits, underscores, dots, or hyphens")
    image = args.image.resolve(strict=True)
    checksum = read_image_checksum(image)
    config = yaml.safe_load((HERE.parent / "particleflow_spec.yaml").read_text())
    campaign = config["campaigns"]["key4hep_50k"]
    detectors = ["cld"] if args.mode == "smoke" else campaign["productions"]
    workspace.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=workspace.parent, prefix=".key4hep-plan-") as scratch:
        pending = Path(scratch) / "run"
        waves = {}
        for detector in detectors:
            production = config["productions"][detector]
            rows = []
            for sample, settings in production["samples"].items():
                first, stop = settings["seed_range"]
                events = settings["events_per_job"]
                if args.mode == "smoke":
                    if sample != "z_qq":
                        continue
                    stop, events = first + 1, 2
                elif args.mode == "pilot":
                    stop = first + 1
                rows.extend([settings["process_name"], seed, events] for seed in range(first, stop))
            for offset in range(0, len(rows), args.wave_size):
                wave = f"{detector}-{offset // args.wave_size:04d}"
                batch = rows[offset : offset + args.wave_size]
                waves[wave] = {"detector": detector, "memory_mib": production["memory"]["gen"], "shards": len(batch)}
                write_json(pending / "waves" / f"{wave}.json", batch)
        if not waves:
            raise ValueError("campaign selected no shards")
        write_json(
            pending / "manifest.json",
            {
                "mode": args.mode,
                "image": str(image),
                "image_sha256": checksum,
                "remote": args.remote_url or f"{DEFAULT_REMOTE}/{workspace.name}",
                "waves": waves,
            },
        )
        pending.rename(workspace)
    print(f"Planned {sum(wave['shards'] for wave in waves.values())} shards in {len(waves)} waves at {workspace}")


def load_wave(workspace, name):
    manifest = read_json(workspace / "manifest.json")
    if name not in manifest["waves"]:
        raise ValueError(f"unknown wave: {name}")
    wave = manifest["waves"][name]
    rows = read_json(workspace / "waves" / f"{name}.json")
    return manifest, wave, [Shard(wave["detector"], *row) for row in rows]


def submit(args):
    workspace = args.workspace
    manifest, wave, shards = load_wave(workspace, args.wave)
    if manifest["mode"] == "topup-100k":
        raise ValueError("submit 100k top-up waves through topup_100k.py so the shared limits are enforced")
    indices = [str(index) for index, shard in enumerate(shards) if not shard.ready_dir(workspace).is_dir()]
    if not indices:
        print(f"All shards in {args.wave} are ready")
        return
    logs = workspace / "slurm"
    logs.mkdir(exist_ok=True)
    worker = shlex.join([args.python, str(HERE / "lumi_key4hep.py"), "run", str(workspace), args.wave])
    memory = args.memory_mib or wave["memory_mib"]
    command = [
        "sbatch",
        "--parsable",
        f"--account={args.account}",
        f"--partition={args.partition}",
        f"--job-name=key4hep-{args.wave}",
        "--nodes=1",
        "--ntasks=1",
        "--cpus-per-task=1",
        f"--mem={memory}M",
        f"--time={args.time}",
        f"--array={','.join(indices)}%{args.concurrency}",
        f"--chdir={workspace}",
        f"--output={logs}/%A_%a.log",
        f'--wrap=exec {worker} "$SLURM_ARRAY_TASK_ID"',
    ]
    if args.dry_run:
        print(shlex.join(command))
        return
    subprocess.run(command, check=True)


def run_shard(args):
    workspace = args.workspace
    manifest, _, shards = load_wave(workspace, args.wave)
    if not 0 <= args.index < len(shards):
        raise ValueError(f"index {args.index} is outside wave {args.wave}")
    shard = shards[args.index]
    destination = shard.ready_dir(workspace)
    with lock(destination.with_suffix(".lock")):
        if destination.is_dir():
            print(f"Already ready: {destination}")
            return
        log_parent = workspace / "logs" / shard.key
        log_parent.mkdir(parents=True, exist_ok=True)
        logs = Path(tempfile.mkdtemp(dir=log_parent, prefix="attempt-"))
        print(f"Physics-stage logs: {logs}", flush=True)
        with tempfile.TemporaryDirectory(dir=workspace, prefix=".key4hep-work-") as scratch:
            command = [
                args.runtime,
                "run",
                "--cleanenv",
                "--containall",
                "--no-mount",
                "hostfs,bind-paths,cwd",
                "--pwd",
                "/",
                "--bind",
                f"{scratch}:/job",
                "--bind",
                f"{logs}:/logs",
                "--env",
                "WORK_ROOT=/job/work,LOGDIR=/logs",
                manifest["image"],
            ]
            subprocess.run(
                command + ["generate", shard.detector, shard.process, str(shard.seed), "/job/gen", str(shard.events)],
                check=True,
            )
            output = Path(scratch) / "gen" / shard.process / "root"
            root_name = f"{shard.stem}.root"
            size, checksum = digest_file(output / root_name)
            if not size:
                raise ValueError(f"empty ROOT file: {output / root_name}")
            write_json(
                output / "shard.json",
                {
                    "file": root_name,
                    "detector": shard.detector,
                    "process": shard.process,
                    "seed": shard.seed,
                    "events": shard.events,
                    "size": size,
                    "sha256": checksum,
                    "image_sha256": manifest["image_sha256"],
                    "software": (output / f"{shard.stem}.software.txt").read_text(),
                },
            )
            output.rename(destination)
    print(f"Ready: {destination / root_name}")


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def absolute_path(value):
    return Path(value).expanduser().resolve()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="action", required=True)
    planning = subcommands.add_parser("plan", help="create a new campaign workspace")
    planning.add_argument("workspace", type=absolute_path)
    planning.add_argument("--mode", choices=("smoke", "pilot", "production"), default="smoke")
    planning.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    planning.add_argument("--remote-url", help="exact WebDAV collection for this run")
    planning.add_argument("--wave-size", type=positive_int, default=100)
    planning.set_defaults(handler=plan)

    submission = subcommands.add_parser("submit", help="submit unfinished shards of one wave")
    submission.add_argument("workspace", type=absolute_path)
    submission.add_argument("wave")
    submission.add_argument("--account", default="project_465001293")
    submission.add_argument("--partition", default="small")
    submission.add_argument("--time", default="02:00:00")
    submission.add_argument("--memory-mib", type=positive_int, help="override the planned generation memory request")
    submission.add_argument("--concurrency", type=positive_int, default=10)
    submission.add_argument("--python", default="python3.11", help="Python executable available on the compute node")
    submission.add_argument("--dry-run", action="store_true")
    submission.set_defaults(handler=submit)

    worker = subcommands.add_parser("run", help="run one indexed shard on an allocated compute node")
    worker.add_argument("workspace", type=absolute_path)
    worker.add_argument("wave")
    worker.add_argument("index", type=int)
    worker.add_argument("--runtime", default="singularity")
    worker.set_defaults(handler=run_shard)

    staging = subcommands.add_parser("stage", help="upload ready shards and publish a verified wave manifest")
    staging.add_argument("workspace", type=absolute_path)
    staging.add_argument("wave")
    staging.add_argument("--proxy", type=Path)
    staging.add_argument("--capath", type=Path)
    staging.add_argument("--redirect-host", action="append", default=[])
    staging.add_argument("--attempts", type=positive_int, default=5)
    staging.add_argument("--verify-mode", choices=("sha256-readback", "md5-server"), default="sha256-readback")

    def stage(args):
        from stage_root import stage_wave

        return stage_wave(args)

    staging.set_defaults(handler=stage)
    args = parser.parse_args(argv)
    try:
        return args.handler(args)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    sys.exit(main())
