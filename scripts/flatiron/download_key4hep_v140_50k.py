#!/usr/bin/env python3
"""Download the Key4hep v1.4.0_50k campaigns and ColliderML full dataset into the Flatiron H100 TFDS roots."""

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CAMPAIGNS = ("v1.4.0_50k", "v1.4.0_50k_full")
KEY4HEP_DETECTORS = ("cld", "clic", "idea", "ild")
DETECTORS = (*KEY4HEP_DETECTORS, "colliderml")
COLLIDERML_DATASET = "colliderml_ttbar_full"
DOWNLOAD_BYTES_PER_SECOND = 125_000_000  # 1 Gbps across all workers.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="list transfer plans without copying files")
    parser.add_argument("--campaign", action="append", choices=CAMPAIGNS, help="select Key4hep campaigns (default: both)")
    parser.add_argument(
        "--detector", action="append", choices=DETECTORS, help="repeat to select detectors (default: all, or Key4hep only with --campaign)"
    )
    parser.add_argument("--proxy", type=Path, help="override X509_USER_PROXY or ~/x509-cms-2048")
    parser.add_argument("--capath", type=Path, help="trusted CA bundle or OpenSSL-hashed directory")
    parser.add_argument("--jobs", type=int, default=8, help="parallel WebDAV workers per detector")
    args = parser.parse_args()

    command = [
        sys.executable,
        str(REPO_ROOT / "scripts/tfds_webdav.py"),
        "download",
        "--resume",
        "--platform=flatiron_h100",
        f"--jobs={args.jobs}",
        f"--limit-rate={DOWNLOAD_BYTES_PER_SECOND}",
    ]
    if args.proxy is not None:
        command.extend(["--proxy", str(args.proxy)])
    if args.capath is not None:
        command.extend(["--capath", str(args.capath)])
    if args.dry_run:
        command.append("--dry-run")

    def download(detector, label, *selection):
        print(f"{detector} / {label}", flush=True)
        result = subprocess.run([*command, "--detector", detector, *selection], check=False)
        if result.returncode:
            raise SystemExit(f"WebDAV command failed for {detector} / {label}. Rerun the same command to retry.")

    detectors = dict.fromkeys(args.detector or (KEY4HEP_DETECTORS if args.campaign else DETECTORS))
    for campaign in dict.fromkeys(args.campaign or CAMPAIGNS):
        for detector in detectors:
            if detector != "colliderml":
                download(detector, campaign, "--campaign", campaign, "--all")
    if "colliderml" in detectors:
        download("colliderml", COLLIDERML_DATASET, "--dataset", COLLIDERML_DATASET)


if __name__ == "__main__":
    main()
