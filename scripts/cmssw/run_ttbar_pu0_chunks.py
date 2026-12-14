#!/usr/bin/env python3
"""Generate PU0 ttbar in bounded chunks, keeping only NanoAOD and the sparse overlap sidecar.

Each chunk runs GEN-SIM, DIGI and RECO/NANO, exports the calorimeter product
overlaps from RECO, and deletes each intermediate ROOT file as soon as the next
stage has consumed it. Event numbers and seeds are unique across chunks.
"""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess

from run_ttbar_pu0_validation import REPO, prepare

OFFSET = """
# Unique event numbers across chunks.
process.source.firstEvent = cms.untracked.uint32({first})
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=int, default=1000)
    parser.add_argument("--chunk-events", type=int, default=200)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--seed-base", type=int, default=285001)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    suite = args.run_dir.resolve()
    suite.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, APPTAINER_NV="true", SITECONFIG_PATH="/cvmfs/cms.cern.ch/SITECONF/T2_EE_Estonia")
    chunks = [(i, min(args.chunk_events, args.events - start), start) for i, start in enumerate(range(0, args.events, args.chunk_events))]
    for index, events, start in chunks:
        run = suite / f"chunk{index:03d}"
        if not run.exists():
            prepare(run, events, args.threads, args.threads, args.seed_base + 100000 * index)
            with (run / "step1_cfg.py").open("a") as config:
                config.write(OFFSET.format(first=start + 1))
        status_file = run / "status.json"
        status = json.loads(status_file.read_text()) if status_file.exists() else {}
        stages = [
            (f"step{i}", [str(REPO / "env.sh"), "cmsRun", "-j", str(run / f"step{i}_FrameworkJobReport.xml"), str(run / f"step{i}_cfg.py")])
            for i in (1, 2, 3)
        ]
        stages.append(
            (
                "associations",
                [str(REPO / "env.sh"), "python3", str(REPO / "scripts/cmssw/extract_association_metrics.py"), str(run / "step3.root")]
                + ["--skip-legacy", "--sparse", "--output", str(run / "truth_postprocessing_weights.json")],
            )
        )
        consumed = dict(step2=["step1.root"], step3=["step2.root"], associations=["step3.root", "step3_inDQM.root", "step3_inMINIAODSIM.root"])
        for name, command in stages:
            if status.get(name, {}).get("exit_code") != 0:
                print(f"chunk {index}: starting {name}", flush=True)
                status[name] = dict(started=datetime.now(timezone.utc).isoformat())
                status_file.write_text(json.dumps(status, indent=2) + "\n")
                with (run / f"{name}_run.log").open("w") as log:
                    result = subprocess.run(command, cwd=REPO, env=dict(env, CMSSW_RUN_DIR=str(run)), stdout=log, stderr=subprocess.STDOUT)
                status[name].update(exit_code=result.returncode, finished=datetime.now(timezone.utc).isoformat())
                status_file.write_text(json.dumps(status, indent=2) + "\n")
                print(f"chunk {index}: {name} exit {result.returncode}", flush=True)
                if result.returncode:
                    return result.returncode
            for file in consumed.get(name, []):
                (run / file).unlink(missing_ok=True)
    (suite / "production_complete.json").write_text(json.dumps(dict(events=args.events, chunks=len(chunks)), indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
