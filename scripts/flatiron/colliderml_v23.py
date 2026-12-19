"""Build one fixed TFDS config of ColliderML v23 from bounded download batches."""

import argparse
import fcntl
import hashlib
import json
import multiprocessing
import re
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep

import numpy as np
import pyarrow.parquet as pq

from mlpf.data.colliderml.release_v23 import CALO_CELL_ENERGY, SOURCE_SCHEMA, SOURCE_URL, TABLES, TFDS_VERSION, TRACKER_TRUTH, iter_events

N_RANGES = 1280
EVENTS_PER_RANGE = 1000
CONFIGS = 10
DOWNLOAD_ATTEMPTS = 12
RETRYABLE_HTTP = {"408", "429", "500", "502", "503", "504"}
# DNS, connection, short transfer, timeout, and transport failures from curl.
RETRYABLE_CURL_ERRORS = {5, 6, 7, 16, 18, 28, 35, 52, 55, 56, 92}


def range_name(index):
    first = index * EVENTS_PER_RANGE
    return f"{first:07d}-{first + EVENTS_PER_RANGE - 1:07d}"


def remote_manifest():
    ranges = {range_name(index): {} for index in range(N_RANGES)}
    for name, table in TABLES.items():
        url = f"{SOURCE_URL}{table}/"
        listing = subprocess.check_output(
            [
                "curl",
                "--fail",
                "--location",
                "--silent",
                "--show-error",
                "--connect-timeout",
                "15",
                "--max-time",
                "45",
                "--retry",
                "4",
                "--retry-max-time",
                "180",
                "--max-filesize",
                "2000000",
                url,
            ],
            text=True,
        )
        prefix = f"hard_scatter.ttbar.v23.{table.replace('/', '.')}.events"
        pattern = re.compile(rf"{re.escape(prefix)}(\d{{7}}-\d{{7}})\.parquet")
        files = [(match[1], link) for link in re.findall(r'href="([^"]+)"', listing) if (match := pattern.fullmatch(link))]
        if len(files) != N_RANGES or {key for key, _ in files} != ranges.keys():
            raise ValueError(f"{url}: expected exactly the {N_RANGES} v23 event ranges")
        for key, filename in files:
            ranges[key][name] = url + filename
    return {"source": SOURCE_URL, "ranges": ranges}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps(value, indent=2) + "\n")
    partial.replace(path)


def read_manifest(path):
    manifest = json.loads(path.read_text())
    ranges = manifest["ranges"]
    if manifest["source"] != SOURCE_URL or set(ranges) != {range_name(index) for index in range(N_RANGES)}:
        raise ValueError(f"{path}: v23 source or event range coverage has changed")
    if any(urls.keys() != TABLES.keys() for urls in ranges.values()):
        raise ValueError(f"{path}: a v23 range is missing one or more source tables")
    return manifest


def config_ranges(ranges, config):
    ordered = sorted(ranges)
    train_end = len(ordered) * 9 // 10
    selected = {}
    for split, keys in (("train", ordered[:train_end]), ("test", ordered[train_end:])):
        size = len(keys) // CONFIGS
        start = (config - 1) * size
        selected[split] = keys[start : start + size] if config < CONFIGS else keys[start:]
    return selected


def usable_input(path, table):
    try:
        metadata = pq.read_metadata(path)
    except (FileNotFoundError, OSError, ValueError):
        return False
    tags = metadata.metadata or {}
    return metadata.num_rows == EVENTS_PER_RANGE and tags.get(b"schema_version") == SOURCE_SCHEMA and tags.get(b"table") == table.encode()


def download(url, destination, table):
    download_parquet(url, destination, lambda path: usable_input(path, table))


def download_parquet(url, destination, is_usable):
    if is_usable(destination):
        return
    partial = destination.with_suffix(".part")
    command = [
        "curl",
        "--fail",
        "--location",
        "--silent",
        "--show-error",
        "--connect-timeout",
        "20",
        "--speed-limit",
        "1024",
        "--speed-time",
        "90",
        "--limit-rate",
        "110M",
        "--continue-at",
        "-",
        "--output",
        str(partial),
        "--write-out",
        "%{http_code}",
        url,
    ]
    delay = 5
    restarted = False
    for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
        if is_usable(partial):
            partial.replace(destination)
            return

        offset = partial.stat().st_size if partial.is_file() else 0
        # A new curl invocation picks up any additional bytes written on the previous attempt.
        result = subprocess.run(command, stdout=subprocess.PIPE, text=True, check=False)
        status = result.stdout.strip()
        resume_rejected = offset > 0 and (status == "416" or (status == "200" and result.returncode in (0, 33, 36)))
        if resume_rejected and not restarted and attempt < DOWNLOAD_ATTEMPTS:
            print(f"{destination.name}: server refused the saved byte range (HTTP {status}); restarting once", flush=True)
            partial.unlink(missing_ok=True)
            restarted = True
            continue
        if not resume_rejected and result.returncode == 0 and status in ("200", "206"):
            if not is_usable(partial):
                partial.unlink(missing_ok=True)
                raise ValueError(f"{url}: download lacks the expected metadata or row count")
            partial.replace(destination)
            return

        staged = partial.stat().st_size if partial.is_file() else 0
        failure = f"attempt {attempt}/{DOWNLOAD_ATTEMPTS}, HTTP {status or 'unknown'}, curl exit {result.returncode}, {staged:,} bytes staged"
        retryable = status in RETRYABLE_HTTP or result.returncode in RETRYABLE_CURL_ERRORS
        if not retryable or attempt == DOWNLOAD_ATTEMPTS:
            raise RuntimeError(f"{url}: download failed ({failure})")
        print(f"{destination.name}: {failure}; retrying in {delay}s", flush=True)
        sleep(delay)
        delay = min(delay * 2, 120)


def converted_path(directory, key):
    return directory / f"events{key}.parquet"


def converted_ok(path, key, event_limit, metadata):
    if not path.is_file():
        return False
    try:
        parquet = pq.ParquetFile(path)
        tags = parquet.metadata.metadata or {}
        if any(tags.get(name) != value for name, value in metadata.items()) or "ycand" not in parquet.schema_arrow.names:
            return False
        first = int(key.split("-")[0])
        expected = np.arange(first, first + event_limit)
        return np.array_equal(parquet.read(columns=["event_id"])["event_id"].to_numpy(), expected)
    except (OSError, ValueError):
        return False


def convert(key, paths, output, event_limit, metadata):
    from mlpf.data.colliderml.clue import resolve_clue_config
    from mlpf.data.colliderml.postprocessing import process_one_file

    first, last = map(int, key.split("-"))
    clue_params, clue_options = resolve_clue_config("pu0")
    process_one_file(
        *[paths[name] for name in ("particles", "tracks", "calo_hits", "tracker_hits")],
        output,
        algorithm="clue",
        clue_params=clue_params,
        clue_options=clue_options,
        assignment="majority_deposit",
        merge_policy="same_origin",
        source_events=(iter_events(paths, first, last, event_limit), event_limit),
        source_metadata=metadata,
        use_digitized_calo_energy=True,
    )
    if not converted_ok(output, key, event_limit, metadata):
        raise ValueError(f"{output}: validation failed after conversion")


def clean_raw(paths):
    for path in paths.values():
        path.unlink(missing_ok=True)
        path.with_suffix(".part").unlink(missing_ok=True)
    directory = next(iter(paths.values())).parent
    if directory.is_dir() and not any(directory.iterdir()):
        directory.rmdir()


def run_batches(args, root, selected, manifest, output_dir, event_limit, metadata):
    keys = selected["train"] + selected["test"]
    for start in range(0, len(keys), args.batch_ranges):
        batch = keys[start : start + args.batch_ranges]
        print(f"Ranges {start + 1}–{start + len(batch)} of {len(keys)}", flush=True)
        jobs = []
        for key in batch:
            destination = converted_path(output_dir, key)
            urls = manifest["ranges"][key]
            paths = {name: root / "raw" / key / url.rsplit("/", 1)[-1] for name, url in urls.items()}
            if converted_ok(destination, key, event_limit, metadata):
                if not args.keep_raw:
                    clean_raw(paths)
                continue
            next(iter(paths.values())).parent.mkdir(parents=True, exist_ok=True)
            for name, path in paths.items():
                download(urls[name], path, TABLES[name])
            jobs.append((key, paths, destination))
        if not jobs:
            continue
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs)), mp_context=multiprocessing.get_context("spawn")) as pool:
            pending = [(pool.submit(convert, key, paths, output, event_limit, metadata), paths) for key, paths, output in jobs]
            for result, paths in pending:
                result.result()
                if not args.keep_raw:
                    clean_raw(paths)


def publish_view(source, destination):
    source, destination = Path(source), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".publishing-", dir=destination.parent) as directory:
        staging = Path(directory)
        staged_view = staging / destination.name
        shutil.copytree(source, staged_view)
        default_config = source.parents[1] / ".config" / "metadata.json"
        published_config = destination.parents[1] / ".config" / default_config.name
        if default_config.is_file() and not published_config.exists():
            published_config.parent.mkdir(exist_ok=True)
            shutil.copyfile(default_config, staging / default_config.name)
            (staging / default_config.name).replace(published_config)
        staged_view.rename(destination)


def build_views(root, output_dir, config, selected, event_limit, metadata, tfds_scratch=None):
    import tensorflow_datasets as tfds

    from mlpf.heptfds.colliderml_utils.v23 import SPLIT_MANIFEST, CollidermlTtbarFullV23, CollidermlTtbarNopuPfV23

    if not all(converted_ok(converted_path(output_dir, key), key, event_limit, metadata) for keys in selected.values() for key in keys):
        raise ValueError("Converted Parquet does not cover the complete config manifest")
    split_files = {split: [converted_path(output_dir, key).name for key in keys] for split, keys in selected.items()}
    write_json(output_dir / SPLIT_MANIFEST, split_files)
    expected = {split: len(keys) * event_limit for split, keys in selected.items()}
    outputs = {}
    for builder_type in (CollidermlTtbarNopuPfV23, CollidermlTtbarFullV23):
        builder = builder_type(config=str(config), data_dir=str(root / "tfds"))
        destination = builder.data_path
        existing_manifest = builder.info.metadata.get("source_manifest_sha256")
        digest = metadata[b"mlpf.v23_manifest"].decode()
        if builder.info.splits and existing_manifest != digest:
            raise ValueError(f"{builder.data_path}: prepared from a different source manifest")
        use_scratch = tfds_scratch is not None and builder_type is CollidermlTtbarFullV23 and not builder.info.splits
        scratch = TemporaryDirectory(prefix=f"colliderml-v23-{config}-", dir=tfds_scratch) if use_scratch else nullcontext()
        with scratch as directory:
            if directory is not None:
                builder = builder_type(config=str(config), data_dir=directory)
            builder.info.metadata["source_manifest_sha256"] = digest
            builder.download_and_prepare(download_config=tfds.download.DownloadConfig(manual_dir=str(output_dir)))
            actual = {split: info.num_examples for split, info in builder.info.splits.items()}
            if actual != expected:
                raise ValueError(f"{builder.data_path}: found {actual}, expected {expected}")
            for split in expected:
                dataset = builder.as_data_source(split=split)
                for index in (0, len(dataset) // 2, len(dataset) - 1):
                    sample = dataset[index]
                    key = range_name(int(sample["event_id"]) // EVENTS_PER_RANGE)
                    if key not in selected[split]:
                        raise ValueError(f"{builder.data_path}: event {sample['event_id']} outside the {split} manifest")
                    source = pq.read_table(converted_path(output_dir, key), columns=["ycand"])["ycand"]
                    source_index = int(sample["event_id"]) % EVENTS_PER_RANGE
                    expected_candidates = np.asarray(source[source_index].as_py(), dtype=np.float32).reshape(sample["ycand"].shape)
                    np.testing.assert_array_equal(sample["ycand"], expected_candidates)
            if directory is not None:
                print(f"Publishing verified {builder.name} config {config} to {destination}", flush=True)
                publish_view(builder.data_path, destination)
        outputs[builder.name] = str(destination)
    return {"outputs": outputs, "events": expected}


def run_stage(args, manifest):
    root = args.workspace / "pilot" if args.pilot else args.workspace
    build_dir = root / f"build-{TFDS_VERSION}"
    selected = config_ranges(manifest["ranges"], args.config)
    if args.pilot:
        train = selected["train"]
        selected = {"train": [train[0], train[len(train) // 2]], "test": selected["test"][-1:]}
    event_limit = args.pilot_events if args.pilot else EVENTS_PER_RANGE
    print(f"Config {args.config}: {len(selected['train'])} train and {len(selected['test'])} test ranges, {event_limit} events per range")
    print(f"Workspace {root}, build {build_dir.name}, download batch {args.batch_ranges}, conversion workers {args.workers}")
    if args.dry_run:
        print(json.dumps(selected, indent=2))
        return

    build_inputs = {"manifest": manifest, "splits": selected, "event_limit": event_limit, "calo_cell_energy": CALO_CELL_ENERGY}
    digest = hashlib.sha256(json.dumps(build_inputs, sort_keys=True).encode())
    metadata = {
        b"mlpf.v23_manifest": digest.hexdigest().encode(),
        b"mlpf.v23_source_schema": SOURCE_SCHEMA,
        b"mlpf.v23_tracker_truth": TRACKER_TRUTH.encode(),
        b"mlpf.v23_calo_cell_energy": CALO_CELL_ENERGY.encode(),
        b"mlpf.target_assignment": b"majority_deposit+same_origin-v1",
    }
    completed = build_dir / f"config-{args.config}.json"
    output_dir = build_dir / "parquet" / str(args.config)
    if completed.exists():
        receipt = json.loads(completed.read_text())
        if receipt["manifest_sha256"] != digest.hexdigest():
            raise ValueError(f"{completed}: already completed for a different set of events")
        if not all((Path(path) / "dataset_info.json").is_file() for path in receipt["outputs"].values()):
            raise ValueError(f"{completed}: one or more completed TFDS outputs are missing")
        print(f"Already verified: {completed}")
    else:
        run_batches(args, root, selected, manifest, output_dir, event_limit, metadata)
        receipt = build_views(root, output_dir, args.config, selected, event_limit, metadata, args.tfds_scratch)
        receipt["manifest_sha256"] = digest.hexdigest()
        write_json(completed, receipt)
        print(f"Verified: {completed}", flush=True)

    if args.validate_pilot:
        subprocess.run(
            [
                sys.executable,
                "tests/validate_parquet.py",
                "--input",
                str(output_dir),
                "--detector",
                "colliderml",
                "--plots-dir",
                str(build_dir / "validation"),
            ],
            check=True,
        )

    if args.prune_parquet:
        for keys in selected.values():
            for key in keys:
                converted_path(output_dir, key).unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=lambda value: Path(value).resolve(), help="Dedicated Ceph production root")
    parser.add_argument("config", type=int, choices=range(1, CONFIGS + 1), help="One fixed train/test config to produce")
    parser.add_argument("--workers", type=int, default=1, help="Parallel conversion processes")
    parser.add_argument("--batch-ranges", type=int, default=16, help="Max new raw event ranges to stage at once")
    parser.add_argument("--tfds-scratch", type=Path, help="Build the full TFDS view here before publishing it to Ceph")
    parser.add_argument("--keep-raw", action="store_true", help="Retain downloaded files after successful shard conversion")
    parser.add_argument("--prune-parquet", action="store_true", help="Remove this config's converted shards after verifying both TFDS builds")
    parser.add_argument("--pilot", action="store_true", help="Build two sample train ranges and one test range in workspace/pilot")
    parser.add_argument("--validate-pilot", action="store_true", help="Require the detector Parquet validation to pass after building the pilot")
    parser.add_argument("--pilot-events", type=int, default=20, help="Events per range in pilot mode")
    parser.add_argument("--dry-run", action="store_true", help="Print the selected ranges without downloading data or writing outputs")
    args = parser.parse_args()
    if min(args.batch_ranges, args.workers, args.pilot_events) < 1 or args.pilot_events > EVENTS_PER_RANGE:
        parser.error("batch size and workers must be positive, and pilot events must be in 1–1000")
    if args.validate_pilot and not args.pilot:
        parser.error("--validate-pilot requires --pilot")
    manifest_path = args.workspace / "manifest.json"
    if args.dry_run:
        manifest = read_manifest(manifest_path) if manifest_path.exists() else remote_manifest()
        run_stage(args, manifest)
        return
    root = args.workspace / "pilot" if args.pilot else args.workspace
    root.mkdir(parents=True, exist_ok=True)
    if args.tfds_scratch is not None and not args.tfds_scratch.is_dir():
        parser.error(f"TFDS scratch directory does not exist: {args.tfds_scratch}")
    with (args.workspace / ".stage.lock").open("a") as stage_lock:
        # Older jobs take this lock exclusively while modern jobs share it.
        fcntl.flock(stage_lock, fcntl.LOCK_SH)
        if not manifest_path.exists():
            with (args.workspace / ".manifest.lock").open("a") as manifest_lock:
                fcntl.flock(manifest_lock, fcntl.LOCK_EX)
                if not manifest_path.exists():
                    write_json(manifest_path, remote_manifest())
        with (root / f".config-{args.config}.lock").open("a") as config_lock:
            try:
                fcntl.flock(config_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                parser.error(f"config {args.config} is already running in {root}")
            run_stage(args, read_manifest(manifest_path))


if __name__ == "__main__":
    main()
