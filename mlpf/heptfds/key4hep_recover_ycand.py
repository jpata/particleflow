"""Build full TFDS 1.2.0 from committed pairs or a published CLD campaign."""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory

import numpy as np
import tensorflow_datasets as tfds
from tensorflow.core.example.example_pb2 import Example

from mlpf.heptfds.edm4hep_utils.utils_pf import labels
from mlpf.heptfds.full_utils import CANDIDATE_FULL_VERSION
from mlpf.heptfds.ild_pf_edm4hep import PAIRED_VERSION as ILD_PF_VERSION
from mlpf.heptfds.key4hep_direct import (
    Shards,
    assign_splits,
    builder_for,
    legacy_splits,
    record_reader,
)

SPLITS = ("train", "test")
VERSION = CANDIDATE_FULL_VERSION


def load(path):
    return json.loads(path.read_bytes())


def identity(path):
    return sha256(path.read_bytes()).hexdigest()


def shard_inventory(path, split):
    info = load(path / "dataset_info.json")
    lengths = [int(n) for item in info["splits"] if item["name"] == split for n in item["shardLengths"]]
    files = sorted(path.glob(f"*-{split}.array_record-*"))
    if not lengths or len(files) != len(lengths):
        raise ValueError(f"{path}/{split}: inconsistent shard inventory")
    return list(zip(map(str, files), lengths, strict=True))


def cld_recipes(plan, published, routing_path):
    published_digest = identity(published)
    receipt = load(published)
    routing = json.loads(gzip.decompress(routing_path.read_bytes()))
    if routing["run_id"] != plan["run_id"] or routing["published_json_sha256"] != published_digest:
        raise ValueError("CLD routing provenance does not match the publication")
    by_seed = routing["seed_routing"]
    if by_seed["pf"] != by_seed["full"]:
        raise ValueError("This CLD recovery requires identical published routing between the two views")
    events = [tuple(key) for key in receipt["events"]]
    if len(events) != plan["events"] or len(set(events)) != len(events):
        raise ValueError("CLD publication has missing or duplicate events")
    keys = defaultdict(list)
    for key in events:
        config, split = by_seed["full"][str(key[0])]
        keys[int(config), split].append(key)

    for config in plan["datasets"]["full"]["config_ids"]:
        sources = {split: {} for split in SPLITS}
        for view in ("pf", "full"):
            version = plan["datasets"][view]["version"]
            matches = [
                Path(name)
                for name in receipt["datasets"]
                if Path(name).parts[-3].endswith(f"_{view}") and Path(name).parts[-2:] == (str(config), version)
            ]
            if len(matches) != 1:
                raise ValueError(f"CLD {view}/{config}: ambiguous source")
            path = matches[0]
            if load(path / "metadata.json")["key4hep_run_id"] != plan["run_id"]:
                raise ValueError(f"{path}: unexpected source run")
            for split in SPLITS:
                files = shard_inventory(path, split)
                if sum(n for _, n in files) != len(keys[config, split]) or receipt["datasets"][str(path)][split] != len(keys[config, split]):
                    raise ValueError(f"{path}/{split}: routing count disagrees with the publication")
                sources[split][view] = files
        yield (
            config,
            {
                "keys": {split: keys[config, split] for split in SPLITS},
                "expected": {split: len(keys[config, split]) for split in SPLITS},
                "sources": sources,
                "source_digest": published_digest,
                "routing_digest": identity(routing_path),
            },
        )


def committed_recipes(plan, committed):
    paths = [Path(path) for path in load(committed)["chunks"]]
    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate chunks in commit manifest")
    receipts = [load(path / "receipt.json") for path in paths]
    all_keys = [tuple(key) for receipt in receipts for key in receipt["events"]]
    selected = all_keys[: plan["events"]]
    if len(set(all_keys)) != len(all_keys) or len(selected) != plan["events"]:
        raise ValueError("Commit manifest has missing or duplicate events")
    configs = plan["datasets"]["full"]["config_ids"]
    assigned = assign_splits(selected, configs, legacy_splits(plan, "full"))
    groups = defaultdict(list)
    counts = defaultdict(Counter)
    event_digests = {(config, split): sha256() for config in configs for split in SPLITS}
    for path, receipt in zip(paths, receipts, strict=True):
        by_config = defaultdict(list)
        for index, key in enumerate(receipt["events"]):
            route = assigned.get(tuple(key))
            if route is None:
                break
            config, split = route
            by_config[config].append((index, split, key))
            counts[config][split] += 1
            hash_event(event_digests[config, split], key)
        for config, rows in by_config.items():
            groups[config].append((str(path), len(receipt["events"]), rows))
    for config in configs:
        yield (
            config,
            {
                "chunks": groups[config],
                "expected": dict(counts[config]),
                "event_ids_sha256": {split: event_digests[config, split].hexdigest() for split in SPLITS},
                "source_digest": identity(committed),
            },
        )


def prepare(plan_path, manifest, routing, output):
    plan = load(plan_path)
    if plan["detector"] == "cld" and routing:
        recipes = cld_recipes(plan, manifest, routing)
    elif (plan["detector"] in {"ild", "idea"} or (plan["detector"] == "clic" and plan.get("cms_energy_gev") == 365)) and not routing:
        recipes = committed_recipes(plan, manifest)
    else:
        raise ValueError("Expected a CLD publication plus routing or a CLIC 365 GeV, ILD or IDEA commit manifest")
    output.mkdir(parents=True, exist_ok=True)
    for config, recipe in recipes:
        recipe.update(plan=plan, config=config, manifest=str(manifest), routing=str(routing) if routing else None)
        path = output / f"{config}.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(recipe, separators=(",", ":")) + "\n")
        temporary.replace(path)


def matrix(features, key, width):
    return np.asarray(features[key].float_list.value, dtype=np.float32).reshape(-1, width)


def enrich(pf_raw, full_raw, widths, context):
    track_width, cluster_width, pf_width, candidate_width = widths
    pf = Example.FromString(pf_raw).features.feature
    record = Example.FromString(full_raw)
    full = record.features.feature
    if "ycand" not in pf or "ycand" in full:
        raise ValueError(f"{context}: expected ycand only in the PF record")
    if not {"X", "genmet", "genjets"} <= pf.keys() or not {"X_track", "X_cluster", "genmet", "genjets"} <= full.keys():
        raise ValueError(f"{context}: missing columns required to match the PF/full pair")
    tracks = matrix(full, "X_track", track_width)
    clusters = matrix(full, "X_cluster", cluster_width)
    inputs = matrix(pf, "X", pf_width)
    n_tracks = len(tracks)
    candidate = matrix(pf, "ycand", candidate_width)
    if (
        len(inputs) != n_tracks + len(clusters)
        or len(candidate) != len(inputs)
        or not np.array_equal(inputs[:n_tracks, :track_width], tracks)
        or not np.array_equal(inputs[n_tracks:, :cluster_width], clusters)
        or np.any(inputs[:n_tracks, track_width:])
        or np.any(inputs[n_tracks:, cluster_width:])
        or any(pf[field] != full[field] for field in ("genmet", "genjets"))
    ):
        raise ValueError(f"{context}: PF/full event mismatch")
    if not np.isfinite(candidate).all() or not np.isin(candidate[:, 0], np.arange(len(labels))).all():
        raise ValueError(f"{context}: invalid particle-flow candidate data")
    full["ycand"].CopyFrom(pf["ycand"])
    return record.SerializeToString(deterministic=True)


def published_records(files):
    for path, count in files:
        with record_reader(path) as reader:
            if reader.num_records() != count:
                raise ValueError(f"{path}: source shard length changed")
            for start in range(0, count, 64):
                yield from reader.read(list(range(start, min(start + 64, count))))


def cld_records(recipe):
    for split in SPLITS:
        sources = recipe["sources"][split]
        streams = (published_records(sources[view]) for view in ("pf", "full"))
        for key, pf, full in zip(recipe["keys"][split], *streams, strict=True):
            yield split, key, pf, full


def committed_records(recipe):
    for path, count, rows in recipe["chunks"]:
        with ExitStack() as stack:
            readers = [stack.enter_context(record_reader(Path(path) / f"{view}.array_record", random_access=True)) for view in ("pf", "full")]
            if any(reader.num_records() != count for reader in readers):
                raise ValueError(f"{path}: record counts disagree with the receipt")
            receipt_keys = load(Path(path) / "receipt.json")["events"]
            if len(receipt_keys) != count or any(receipt_keys[index] != key for index, _, key in rows):
                raise ValueError(f"{path}: source receipt changed after routing")
            indices = [index for index, _, _ in rows]
            pf, full = (reader.read(indices) for reader in readers)
            for (_, split, key), p, f in zip(rows, pf, full, strict=True):
                yield split, key, p, f


def verify(directory, counts, payload_digests=None):
    builder = tfds.builder_from_directory(directory)
    if str(builder.version) != VERSION or "ycand" not in builder.info.features:
        raise ValueError(f"{directory}: unexpected output schema")
    for split, expected in counts.items():
        source = builder.as_data_source(split=split)
        if len(source) != expected:
            raise ValueError(f"{directory}/{split}: expected {expected} records, got {len(source)}")
        inventory = shard_inventory(directory, split)
        if payload_digests is None:
            for path, count in inventory:
                with record_reader(path, random_access=True) as reader:
                    if reader.num_records() != count:
                        raise ValueError(f"{path}: output shard length disagrees with TFDS metadata")
        else:
            verify_payload(inventory, payload_digests[split], f"{directory}/{split}")
        for index in (0, expected - 1):
            example = source[index]
            if len(example["ycand"]) != len(example["X_track"]) + len(example["X_cluster"]):
                raise ValueError(f"{directory}/{split}/{index}: invalid restored row count")


def build(recipe_path):
    recipe = load(recipe_path)
    recipe_digest = identity(recipe_path)
    if identity(Path(recipe["manifest"])) != recipe["source_digest"] or (
        recipe["routing"] and identity(Path(recipe["routing"])) != recipe["routing_digest"]
    ):
        raise ValueError("A source manifest changed after routing")
    config, plan = recipe["config"], recipe["plan"]
    mapping = {**plan["datasets"]["full"], "version": VERSION}
    output_root = Path(plan["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".ycand-{plan['sample']}-{config}-", dir=output_root) as stage:
        builder = builder_for(mapping, config, stage)
        pf_mapping = plan["datasets"]["pf"]
        pf = builder_for(pf_mapping, pf_mapping["config_ids"][0], stage).info.features
        full = builder.info.features
        widths = tuple(feature.shape[-1] for feature in (full["X_track"], full["X_cluster"], pf["X"], full["ycand"]))
        staged = Path(builder.data_dir)
        destination = output_root / staged.relative_to(stage)
        if destination.exists():
            receipt = load(destination / "ycand-recovery.json")
            if receipt["recipe_sha256"] != recipe_digest or receipt["splits"] != recipe["expected"]:
                raise FileExistsError(f"Destination belongs to another recovery: {destination}")
            if "event_ids_sha256" in recipe and receipt.get("event_ids_sha256") != recipe["event_ids_sha256"]:
                raise ValueError(f"{destination}: saved event order disagrees with the verified recipe")
            verify(destination, receipt["splits"], receipt.get("payload_sha256"))
            print(destination, receipt["splits"], flush=True)
            return
        staged.mkdir(parents=True)
        counts = Counter()
        event_digests = {split: sha256() for split in SPLITS}
        payload_digests = {split: sha256() for split in SPLITS}
        read_records = cld_records if plan["detector"] == "cld" else committed_records
        with ExitStack() as stack:
            writers = {split: Shards(staged, split) for split in SPLITS}
            for writer in writers.values():
                stack.callback(writer.close)
            for split, key, pf_record, full_record in read_records(recipe):
                payload = enrich(pf_record, full_record, widths, key)
                writers[split].add(payload)
                hash_event(event_digests[split], key)
                hash_record(payload_digests[split], payload)
                counts[split] += 1
                checked = sum(counts.values())
                if checked % 10_000 == 0:
                    print(f"{plan['detector']}/{plan['sample']} config {config}: {checked:,} events", flush=True)
            if set(counts) != set(SPLITS) or dict(counts) != recipe["expected"]:
                raise ValueError(f"Unexpected split counts: {counts}, expected {recipe['expected']}")
            split_infos = [writers[split].finish(builder.name) for split in SPLITS]

        builder.info.set_splits(tfds.core.SplitDict(split_infos))
        builder.info.metadata["key4hep_run_id"] = plan["run_id"]
        builder.info.metadata["ycand_recovery_recipe_sha256"] = recipe_digest
        if "seed_scheme" in plan:
            builder.info.metadata["key4hep_seed_scheme"] = plan["seed_scheme"]
        builder.info.write_to_directory(staged)
        events = {split: event_digests[split].hexdigest() for split in SPLITS}
        payloads = {split: payload_digests[split].hexdigest() for split in SPLITS}
        if "event_ids_sha256" in recipe and events != recipe["event_ids_sha256"]:
            raise ValueError(f"{destination}: event IDs or order disagree with the routing recipe")
        print(f"{plan['detector']}/{plan['sample']} config {config}: checking complete shard readback", flush=True)
        verify(staged, counts, payloads)
        receipt = {
            "recipe_sha256": recipe_digest,
            "source_sha256": recipe["source_digest"],
            "splits": dict(counts),
            "event_ids_sha256": events,
            "payload_sha256": payloads,
        }
        (staged / "ycand-recovery.json").write_text(json.dumps(receipt, indent=2) + "\n")
        destination.parent.mkdir(parents=True, exist_ok=True)
        staged.rename(destination)
        print(destination, receipt["splits"], flush=True)


def pf_routes(recipes, dataset, manifest, audit=None):
    paths = load(manifest)["chunks"]
    ordinal = {path: index for index, path in enumerate(paths)}
    if len(ordinal) != len(paths):
        raise ValueError("Duplicate chunks in commit manifest")
    routes = defaultdict(list)
    digests = {}
    source_digest = identity(manifest)
    if audit and audit["source_sha256"] != source_digest:
        raise ValueError("PF audit does not match the commit manifest")
    for recipe_path, recipe in recipes:
        config = recipe["config"]
        full = dataset / str(config) / VERSION
        route = audit["configs"][str(config)] if audit else load(full / "ycand-recovery.json")
        digest = identity(recipe_path)
        if (
            recipe["manifest"] != str(manifest)
            or recipe["source_digest"] != source_digest
            or route.get("source_sha256", source_digest) != source_digest
            or route["recipe_sha256"] != digest
            or route["splits"] != recipe["expected"]
            or route.get("event_ids_sha256") != recipe.get("event_ids_sha256")
        ):
            raise ValueError(f"{full}: routing does not match the paired full build")
        digests[str(config)] = digest
        previous = -1
        for path, count, rows in recipe["chunks"]:
            if ordinal[path] <= previous:
                raise ValueError(f"{recipe_path}: chunks are out of commit order")
            previous = ordinal[path]
            routes[path].extend((index, count, config, split, key) for index, split, key in rows)
    return [(path, sorted(routes[path])) for path in paths], digests


def pf_chunk(item):
    path, rows = item
    directory = Path(path)
    events = load(directory / "receipt.json")["events"]
    for expected_index, (index, count, _, _, key) in enumerate(rows):
        if index != expected_index or len(events) != count or events[index] != key:
            raise ValueError(f"{path}: PF source receipt disagrees with routed events")
    if not rows:
        return len(events), rows, []
    with record_reader(directory / "pf.array_record", random_access=True) as reader:
        if reader.num_records() != len(events):
            raise ValueError(f"{path}: PF record count disagrees with the receipt")
        payloads = reader.read(list(range(len(rows))))
    return len(events), rows, payloads


def hash_event(digest, key):
    digest.update(pack(">QI", *key))


def hash_record(digest, payload):
    digest.update(len(payload).to_bytes(8, "little"))
    digest.update(payload)


def verify_payload(inventory, expected_digest, label):
    digest = sha256()
    for payload in published_records(inventory):
        hash_record(digest, payload)
    if digest.hexdigest() != expected_digest:
        raise ValueError(f"{label}: serialized payload or record order changed")


def verify_pf(directory, version, counts, digests):
    builder = tfds.builder_from_directory(directory)
    if str(builder.version) != version or "ycand" not in builder.info.features:
        raise ValueError(f"{directory}: unexpected PF schema")
    for split, expected in counts.items():
        inventory = shard_inventory(directory, split)
        source = builder.as_data_source(split=split)
        if len(source) != expected or sum(count for _, count in inventory) != expected:
            raise ValueError(f"{directory}/{split}: wrong record count")
        for index in (0, expected - 1):
            event = source[index]
            if len(event["ycand"]) != len(event["X"]):
                raise ValueError(f"{directory}/{split}/{index}: candidate rows are misaligned")
        verify_payload(inventory, digests[split], f"{directory}/{split}")


def build_pf(recipe_directory, audit_path=None):
    first = load(recipe_directory / "1.json")
    plan = first["plan"]
    if plan["detector"] != "ild" and not (plan["detector"] == "clic" and plan.get("cms_energy_gev") == 365):
        raise ValueError("Expected ILD or CLIC 365 GeV recipes")
    mapping = plan["datasets"]["pf"]
    configs = plan["datasets"]["full"]["config_ids"]
    if plan["detector"] == "ild":
        mapping = {**mapping, "version": ILD_PF_VERSION, "config_ids": configs}
    version = mapping["version"]
    if mapping["config_ids"] != configs:
        raise ValueError("PF and full configurations disagree")
    recipes = [(recipe_directory / f"{config}.json", load(recipe_directory / f"{config}.json")) for config in configs]
    if any(recipe["plan"] != plan or recipe["config"] != config for config, (_, recipe) in zip(configs, recipes, strict=True)):
        raise ValueError("Configuration recipes disagree")

    output_root = Path(plan["output_root"])
    full_builder = builder_for({**plan["datasets"]["full"], "version": VERSION}, configs[0], output_root)
    full_directory = output_root / full_builder.name
    manifest = Path(first["manifest"])
    audit = load(audit_path) if audit_path else None
    if audit and (
        audit["run_id"] != plan["run_id"]
        or audit["sample"] != plan["sample"]
        or audit["selected_events"] != plan["events"]
        or set(audit["configs"]) != set(map(str, configs))
    ):
        raise ValueError("PF audit belongs to another production")
    chunks, recipe_digests = pf_routes(recipes, full_directory, manifest, audit)
    expected = {recipe["config"]: recipe["expected"] for _, recipe in recipes}
    expected_events = {str(recipe["config"]): recipe["event_ids_sha256"] for _, recipe in recipes if "event_ids_sha256" in recipe}
    with TemporaryDirectory(prefix=f".pf-{plan['sample']}-", dir=output_root) as stage:
        builders = {config: builder_for(mapping, config, stage) for config in configs}
        name = builders[configs[0]].name
        source = Path(stage) / name
        destination = output_root / name
        if destination.exists():
            saved = load(destination / "pf-build.json")
            if saved["paired_full_recipe_sha256"] != recipe_digests or saved["source_sha256"] != first["source_digest"]:
                raise FileExistsError(f"Destination belongs to another production: {destination}")
            if expected_events and saved.get("event_ids_sha256") != expected_events:
                raise ValueError(f"{destination}: saved PF event order disagrees with the verified recipe")
            for config in configs:
                verify_pf(destination / str(config) / version, version, expected[config], saved["payload_sha256"][str(config)])
            print(destination, saved["splits"], flush=True)
            return

        counts = defaultdict(Counter)
        digests = {(config, split): sha256() for config in configs for split in SPLITS}
        event_digests = {(config, split): sha256() for config in configs for split in SPLITS}
        remaining = plan["events"]
        with ExitStack() as stack:
            writers = {}
            for config, builder in builders.items():
                directory = Path(builder.data_dir)
                directory.mkdir(parents=True)
                for split in SPLITS:
                    writer = Shards(directory, split)
                    stack.callback(writer.close)
                    writers[config, split] = writer
            readers = stack.enter_context(ThreadPoolExecutor(max_workers=12))
            for start in range(0, len(chunks), 32):
                for available, rows, payloads in readers.map(pf_chunk, chunks[start : start + 32]):
                    if len(rows) != min(remaining, available):
                        raise ValueError("PF routing does not select exactly the committed production prefix")
                    for (_, _, config, split, key), payload in zip(rows, payloads, strict=True):
                        writers[config, split].add(payload)
                        hash_record(digests[config, split], payload)
                        hash_event(event_digests[config, split], key)
                        counts[config][split] += 1
                        remaining -= 1
                        if remaining % 100_000 == 0:
                            print(f"{name}: {plan['events'] - remaining:,} events written", flush=True)
            if remaining or counts != expected:
                raise ValueError(f"Unexpected PF split counts: {counts}, expected {expected}")
            for config, builder in builders.items():
                builder.info.set_splits(tfds.core.SplitDict([writers[config, split].finish(name) for split in SPLITS]))
                builder.info.metadata["key4hep_run_id"] = plan["run_id"]
                builder.info.metadata["key4hep_seed_scheme"] = plan["seed_scheme"]
                builder.info.metadata["key4hep_paired_full_version"] = VERSION
                builder.info.metadata["key4hep_paired_full_recipe_sha256"] = recipe_digests[str(config)]
                builder.info.write_to_directory(builder.data_dir)

        payload_digests = {str(config): {split: digests[config, split].hexdigest() for split in SPLITS} for config in configs}
        events = {str(config): {split: event_digests[config, split].hexdigest() for split in SPLITS} for config in configs}
        if expected_events and events != expected_events:
            raise ValueError(f"{destination}: PF event IDs or order disagree with the routing recipe")
        for config in configs:
            verify_pf(Path(builders[config].data_dir), version, expected[config], payload_digests[str(config)])
        receipt = {
            "source_sha256": first["source_digest"],
            "paired_full_recipe_sha256": recipe_digests,
            "payload_sha256": payload_digests,
            "event_ids_sha256": events,
            "splits": expected,
        }
        (source / "pf-build.json").write_text(json.dumps(receipt, indent=2) + "\n")
        source.rename(destination)
        print(destination, expected, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    preflight = commands.add_parser("prepare")
    preflight.add_argument("plan", type=Path)
    preflight.add_argument("manifest", type=Path)
    preflight.add_argument("output", type=Path)
    preflight.add_argument("--routing", type=Path)
    worker = commands.add_parser("build")
    worker.add_argument("recipe", type=Path)
    pf_worker = commands.add_parser("build-pf")
    pf_worker.add_argument("recipes", type=Path)
    pf_worker.add_argument("--audit", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.plan, args.manifest, args.routing, args.output)
    elif args.command == "build":
        build(args.recipe)
    else:
        build_pf(args.recipes, args.audit)


if __name__ == "__main__":
    main()
