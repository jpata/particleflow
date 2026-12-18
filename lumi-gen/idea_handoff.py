"""Generate and stage the missing IDEA chunks, then publish on the source site."""

import argparse
import hashlib
import json
from pathlib import Path

from mlpf.heptfds.key4hep_webdav import put_verified, upload_failure
from mlpf.snakemake.key4hep_tfds import RESERVE_SEED_OFFSET, run_pack, write_json
from scripts.tfds_webdav_client import WebDAV, child_url


def read(path):
    return json.loads(path.read_text())


def plan_run(bundle, root, image, endpoint):
    manifest = read(bundle / "manifest.json")
    for name, sample in manifest["samples"].items():
        plan = read(bundle / sample["source_plan"])
        wave = read(bundle / sample["source_first_wave"])["chunks"]
        completed = {str(chunk["seed_start"]): chunk["seed_stop_exclusive"] for chunk in sample["completed_chunks"]}
        missing = {str(start): stop for start, stop in sample["remaining_initial_chunks"]}
        if completed.keys() & missing.keys() or {**completed, **missing} != wave:
            raise ValueError(f"{name}: manifest does not partition the original wave")
        if sum(chunk["accepted_events"] for chunk in sample["completed_chunks"]) != sample["accepted_events"]:
            raise ValueError(f"{name}: inconsistent accepted event count")
        if plan["run_id"] != sample["source_run_id"] or plan["events"] != sample["target_events"]:
            raise ValueError(f"{name}: manifest and original plan disagree")
        work = root.resolve() / name
        work.mkdir(parents=True)
        plan.update(
            lumi=True,
            scratch=str(work / "scratch"),
            legacy_root=str(work / "legacy"),
            gen_image=str(image.resolve(strict=True)),
            mlpf_image=str(image.resolve(strict=True)),
            mounts=[],
            slurm_account="project_465001293",
            slurm_partition="small",
            webdav={"chunks": child_url(endpoint, name), "upload_slots": 2, "put_rate": "16M"},
        )
        pending = list(missing.items())
        batches = [pending[:32], *[pending[i : i + 160] for i in range(32, len(pending), 160)]]
        for filename, value in (("plan", plan), ("handoff", sample), ("batches", batches)):
            write_json(work / f"{filename}.json", value)
        print(f"{name}: {len(completed):,} completed, {len(pending):,} missing, {len(batches) - 1} array tasks")


def run(work, index, workers):
    plan_path = work / "plan.json"
    batches = read(work / "batches.json")
    if len(batches[index]) > workers and index == 0:
        raise ValueError("The first batch must fit in one worker round")
    run_pack(plan_path, batches[index], work / "packs" / f"{index}.json", workers)
    if index == 0:
        accepted = sum(len(read(work / "chunks" / start / "receipt.json")["events"]) for start, _ in batches[index])
        if not accepted:
            raise RuntimeError("The first allocation produced no paired events")
        print(f"Pilot staged {accepted:,} paired events", flush=True)


def finish(work, workers):
    plan_path = work / "plan.json"
    plan = read(plan_path)
    sample = read(work / "handoff.json")
    batches = read(work / "batches.json")
    intervals = [interval for batch in batches for interval in batch]
    receipts = {start: read(work / "chunks" / start / "receipt.json") for start, _ in intervals}
    accepted = sample["accepted_events"] + sum(len(receipt["events"]) for receipt in receipts.values())
    cursor = sample["initial_seed_range"][1]
    reserve = sample["initial_seed_range"][0] + RESERVE_SEED_OFFSET
    primary_stop = sample["initial_seed_range"][0] + 100_000
    while accepted < plan["events"]:
        if cursor == primary_stop:
            cursor = reserve
        stop = primary_stop if cursor < reserve else reserve + 100_000
        count = min(workers, (plan["events"] - accepted + 19) // 20, (stop - cursor) // 2)
        if count <= 0:
            raise RuntimeError("The allocated seed ranges were exhausted")
        intervals = [(str(seed), seed + 2) for seed in range(cursor, cursor + 2 * count, 2)]
        run_pack(plan_path, intervals, work / "packs" / f"topup-{cursor}.json", workers)
        previous = accepted
        for start, _ in intervals:
            receipts[start] = read(work / "chunks" / start / "receipt.json")
            accepted += len(receipts[start]["events"])
        if accepted == previous:
            raise RuntimeError(f"No events from top-up batch starting at {cursor}")
        cursor += 2 * count
    output = work / "completed.json"
    write_json(output, {"plan": plan, "receipts": receipts})
    with WebDAV(plan["webdav"]["chunks"]) as client:
        collection = child_url(client.root, plan["run_id"])
        client.ensure_collection(collection)
        url = child_url(collection, output.name)
        put_verified(client, url, output, max_rate=plan["webdav"]["put_rate"])
    print(f"{plan['sample']}: {accepted:,} paired events available for Tallinn publication at {url}")


def publish(handoff, inventory, source, work, output):
    from mlpf.heptfds.key4hep_direct import publish_sample

    plan = inventory["plan"]
    sample = handoff["samples"][plan["sample"]]
    if plan["run_id"] != sample["source_run_id"]:
        raise ValueError("Handoff and staged inventory have different run IDs")
    original = source / sample["work_directory"] / "chunks"
    work.mkdir(parents=True, exist_ok=True)
    by_seed = {}
    for chunk in sample["completed_chunks"]:
        start = str(chunk["seed_start"])
        path = original / start
        if hashlib.sha256((path / "receipt.json").read_bytes()).hexdigest() != chunk["receipt_sha256"]:
            raise ValueError(f"Tallinn receipt differs from the handoff: {path}")
        by_seed[int(start)] = path
    for start, receipt in inventory["receipts"].items():
        if int(start) in by_seed:
            raise ValueError(f"Staged chunk overlaps a completed Tallinn chunk: {start}")
        path = work / start
        path.mkdir(exist_ok=True)
        write_json(path / "receipt.json", receipt)
        by_seed[int(start)] = path
    plan.update(scratch=str(work.resolve()), output_root=str(output.resolve()))
    print(json.dumps(publish_sample(plan, [by_seed[seed] for seed in sorted(by_seed)], output.resolve()), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("plan")
    for name in ("bundle", "root", "image"):
        command.add_argument(name, type=Path)
    command.add_argument("endpoint")
    for name in ("run", "finish", "reset-uploads"):
        command = commands.add_parser(name)
        command.add_argument("work", type=Path)
        if name != "reset-uploads":
            command.add_argument("--workers", type=int, default=32)
        if name == "run":
            command.add_argument("index", type=int)
    command = commands.add_parser("publish")
    for name in ("manifest", "inventory", "source", "work", "output"):
        command.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.command == "plan":
        plan_run(args.bundle, args.root, args.image, args.endpoint)
    elif args.command == "run":
        run(args.work, args.index, args.workers)
    elif args.command == "finish":
        finish(args.work, args.workers)
    elif args.command == "reset-uploads":
        upload_failure(args.work, reset=True)
    else:
        publish(read(args.manifest), read(args.inventory), args.source, args.work, args.output)


if __name__ == "__main__":
    main()
