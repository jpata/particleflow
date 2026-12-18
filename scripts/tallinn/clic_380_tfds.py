"""Publish the LUMI CLIC 380 GeV PF and full chunks on Tallinn."""

import argparse
import json
import math
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID

from scripts.tfds_webdav_client import WebDAV, child_url, file_digest, https_url, retry

SAMPLES = {"ttbar": "ttbar", "ww_fullhad": "WW_fullhad", "qq": "qq"}
PRIMARY_SEEDS = {"ttbar": 20_000_000, "ww_fullhad": 20_100_000, "qq": 20_200_000}
TARGET = 1_000_000
SEEDS_PER_BLOCK = 100_000
RESERVE_SEED_OFFSET = 1_000_000
CONFIGS = list(range(1, 11))
VERSIONS = {"pf": "3.5.0", "full": "1.2.0"}
DEFAULT_CAMPAIGN = Path(__file__).with_name("clic_380_1m_campaign.json")
DEFAULT_STORAGE = Path("/local/joosep/mlpf/clic/v1.4.0/events_1000000")


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value) + "\n")
    pending.replace(path)


def campaign_sample(campaign, sample):
    settings = campaign["samples"][sample]
    remote = https_url(settings["remote"])
    run_id = str(UUID(remote.rsplit("/", 1)[-1]))
    if remote.rsplit("/", 2)[-2] != sample:
        raise ValueError(f"{sample}: unexpected remote sample collection")
    if settings["process"] != f"p8_ee_{SAMPLES[sample]}_ecm380":
        raise ValueError(f"{sample}: expected the default 380 GeV process")
    events_per_seed = settings["events_per_seed"]
    width = settings["seeds_per_chunk"]
    if not 10 <= events_per_seed <= 100 or width != 100 // events_per_seed:
        raise ValueError(f"{sample}: invalid seed or chunk size")
    primary = PRIMARY_SEEDS[sample]
    stop = primary + math.ceil(TARGET / events_per_seed)
    reserve = primary + RESERVE_SEED_OFFSET
    if settings["seed_range"] != [primary, stop] or settings["reserve_range"] != [reserve, reserve + SEEDS_PER_BLOCK]:
        raise ValueError(f"{sample}: invalid independent 380 GeV seed allocation")
    return settings, remote, run_id


def validate_inventory(inventory, campaign, sample, *, require_complete=True):
    settings, remote, run_id = campaign_sample(campaign, sample)
    plan = inventory["plan"]
    primary, stop = settings["seed_range"]
    reserve, reserve_stop = settings["reserve_range"]
    width = settings["seeds_per_chunk"]
    events_per_seed = settings["events_per_seed"]
    expected = {
        "detector": "clic",
        "sample": sample,
        "process": settings["process"],
        "cms_energy_gev": 380,
        "events": TARGET,
        "events_per_seed": events_per_seed,
        "seeds_per_job": width,
        "seed_range": [primary, primary],
        "seed_scheme": "detector-disjoint-v1",
        "legacy_only": False,
        "legacy_post": {},
        "run_id": run_id,
    }
    for key, value in expected.items():
        if plan.get(key) != value:
            raise ValueError(f"{sample}: inventory {key} is {plan.get(key)!r}, expected {value!r}")
    if child_url(https_url(plan["webdav"]["chunks"]), plan["run_id"]) != remote:
        raise ValueError(f"{sample}: inventory points to a different WebDAV run")
    for view, package in (("pf", "clic_pf_edm4hep"), ("full", "clic_full")):
        mapping = plan["datasets"][view]
        if (mapping["builder_path"], mapping["version"], mapping["config_ids"]) != (f"mlpf/heptfds/{package}/{sample}", VERSIONS[view], CONFIGS):
            raise ValueError(f"{sample}: unexpected {view} builder, version or configurations")
    if set(plan["datasets"]) != set(VERSIONS):
        raise ValueError(f"{sample}: inventory must contain both paired views")

    receipts = inventory["receipts"]
    primary_chunks = {str(seed) for seed in range(primary, stop, width)}
    if require_complete and primary_chunks - receipts.keys():
        raise ValueError(f"{sample}: missing primary chunk receipts")
    seen = set()
    for chunk, receipt in receipts.items():
        start = int(chunk)
        if str(start) != chunk:
            raise ValueError(f"{sample}: invalid chunk identifier {chunk!r}")
        if chunk in primary_chunks:
            end = min(start + width, stop)
        elif reserve <= start < reserve_stop and (start - reserve) % width == 0:
            end = min(start + width, reserve_stop)
        else:
            raise ValueError(f"{sample}: unexpected chunk seed {chunk}")
        if set(receipt["webdav_records"]) != set(VERSIONS):
            raise ValueError(f"{sample}: incomplete PF/full pair for {chunk}")
        for record in receipt["webdav_records"].values():
            if record["size"] < 0 or not re.fullmatch(r"[0-9a-f]{32}", record["md5"]) or not re.fullmatch(r"[0-9a-f]{64}", record["sha256"]):
                raise ValueError(f"{sample}: invalid file checksum receipt for {chunk}")
        for seed, entry in receipt["events"]:
            event = (seed, entry)
            if not start <= seed < end or not 0 <= entry < events_per_seed or event in seen:
                raise ValueError(f"{sample}: invalid or duplicate event key {event} in {chunk}")
            seen.add(event)
    count = len(seen)
    if count != inventory["available_events"] or (require_complete and count < TARGET):
        raise ValueError(f"{sample}: {count:,} accepted paired events, need {TARGET:,}")
    return plan, receipts, count


def fetch_inventory(remote, destination):
    from mlpf.heptfds.key4hep_import import download

    # completed.json is published by LUMI only after both views are verified.
    url = child_url(remote, "completed.json")
    with WebDAV(remote, timeout=90) as client:
        expected = retry(lambda: client.checksum(url), client.attempts)
        if destination.exists():
            if file_digest(destination, "md5") != expected:
                raise ValueError(f"The remote inventory changed after it was saved: {destination}")
        else:
            with TemporaryDirectory(prefix="inventory-", dir=destination.parent) as temporary:
                pending = Path(temporary) / "completed.json"
                download(client, url, expected[0], pending)
                if file_digest(pending, "md5") != expected:
                    raise ValueError(f"Inventory checksum changed during download: {url}")
                if destination.exists() and file_digest(destination, "md5") != expected:
                    raise ValueError(f"Conflicting local inventory: {destination}")
                pending.replace(destination)
    return read(destination), file_digest(destination, "sha256")[1].hex()


def verify_publication(result, output, sample):
    counts = {}
    for view, version in VERSIONS.items():
        dataset = output / f"clic_edm_{sample}_{view}"
        counts[view] = [result["datasets"][str(dataset / str(config) / version)] for config in CONFIGS]
        if sum(sum(splits.values()) for splits in counts[view]) != TARGET:
            raise ValueError(f"{sample}: {view} does not contain exactly {TARGET:,} examples")
    if counts["pf"] != counts["full"] or len(result["events"]) != TARGET:
        raise ValueError(f"{sample}: PF and full split or event counts differ")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", choices=SAMPLES)
    parser.add_argument("--campaign", type=Path, default=DEFAULT_CAMPAIGN)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_STORAGE / "tfds")
    parser.add_argument("--work-root", type=Path, default=DEFAULT_STORAGE / ".clic-380-build")
    parser.add_argument("--scratch-root", type=Path, default=Path(os.environ.get("SLURM_TMPDIR") or "/scratch/local/joosep"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Show the input and output paths without Grid access")
    mode.add_argument("--check", action="store_true", help="Download and verify the completed inventory without repacking")
    args = parser.parse_args()
    campaign = read(args.campaign)
    sample = args.sample
    _, remote, run_id = campaign_sample(campaign, sample)
    output = args.output_root.resolve()
    work = args.work_root.resolve() / sample / run_id
    scratch = args.scratch_root.resolve() / f"clic-380-{sample}-{run_id}"
    summary = {
        "sample": sample,
        "cms_energy_gev": 380,
        "expected_events_per_view": TARGET,
        "campaign_id": campaign["campaign_id"],
        "generation_source_revision": campaign["revision"],
        "inventory": child_url(remote, "completed.json"),
        "output_root": str(output),
        "datasets": {f"clic_edm_{sample}_{view}": version for view, version in VERSIONS.items()},
        "configs": CONFIGS,
    }
    print(json.dumps(summary, indent=2), flush=True)
    if args.dry_run:
        return
    work.mkdir(parents=True, exist_ok=True)
    inventory, checksum = fetch_inventory(remote, work / "completed.json")
    plan, receipts, count = validate_inventory(inventory, campaign, sample)
    print(f"{sample}: {count:,} verified paired events in {len(receipts):,} chunks", flush=True)
    if args.check:
        return

    from mlpf.heptfds.key4hep_direct import publish_sample
    from mlpf.snakemake.key4hep_tfds import campaign_lock

    output.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    plan = {**plan, "scratch": str(scratch), "output_root": str(output)}
    with campaign_lock(output / ".clic-380-build-locks" / sample):
        with TemporaryDirectory(prefix="clic-receipts-", dir=scratch) as temporary:
            chunks = []
            for seed in sorted(receipts, key=int):
                chunk = Path(temporary) / seed
                chunk.mkdir()
                write(chunk / "receipt.json", receipts[seed])
                chunks.append(chunk)
            result = publish_sample(plan, chunks, output)
        counts = verify_publication(result, output, sample)
        write(
            work / "published.json",
            {
                **summary,
                "run_id": run_id,
                "inventory_sha256": checksum,
                "available_events": count,
                **result,
            },
        )
    print(json.dumps({"sample": sample, "split_counts": counts, "receipt": str(work / "published.json")}, indent=2))


if __name__ == "__main__":
    main()
