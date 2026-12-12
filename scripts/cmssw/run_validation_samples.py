#!/usr/bin/env python3
"""Produce PU0 validation samples in bounded chunks: single-particle guns and physics processes.

Every chunk runs GEN-SIM, DIGI and RECO/NANO, exports the calorimeter product
overlaps from RECO, and deletes each intermediate ROOT file once the next stage
has consumed it. Only the NanoAOD and the overlap sidecar are kept. Completed
stages are skipped, so the same command resumes an interrupted suite.
"""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess

import run_gun_validation as guns
import run_ttbar_pu0_validation as physics

REPO = physics.REPO
# name: PDG ids, pT range [GeV], eta range. The gun adds the antiparticle back to back.
GUNS = {
    "gun_electron": dict(ids=[11], pt=[0.7, 100.0], eta=[-3.0, 3.0]),
    "gun_photon": dict(ids=[22], pt=[0.7, 100.0], eta=[-3.0, 3.0]),
    "gun_pion": dict(ids=[211], pt=[0.7, 100.0], eta=[-3.0, 3.0]),
    "gun_k0l": dict(ids=[130], pt=[0.7, 100.0], eta=[-3.0, 3.0]),
    "gun_neutron": dict(ids=[2112], pt=[0.7, 100.0], eta=[-3.0, 3.0]),
    "gun_muon": dict(ids=[13], pt=[0.7, 100.0], eta=[-3.0, 3.0]),
    "gun_hf_photon": dict(ids=[22], pt=[0.7, 30.0], eta=[3.0, 5.0]),
    "gun_hf_pion": dict(ids=[211], pt=[0.7, 30.0], eta=[3.0, 5.0]),
    "gun_hf_k0l": dict(ids=[130], pt=[0.7, 30.0], eta=[3.0, 5.0]),
}
PHYSICS = {
    "qcd_for_pf": "Configuration.Generator.QCDForPF_14TeV_TuneCP5_cfi",
    "ztt_hadronic": "Configuration.Generator.ZTT_All_hadronic_14TeV_TuneCP5_cfi",
    "photon_jet": "Configuration.Generator.PhotonJet_Pt_10_14TeV_TuneCP5_cfi",
}
CONSUMED = dict(step2=["step1.root"], step3=["step2.root"], associations=["step3.root", "step3_inDQM.root", "step3_inMINIAODSIM.root"])


def prepare(run, name, events, first_event, threads, seed):
    if name in GUNS:
        staging = run.with_name(run.name + ".staging")
        settings = dict(GUNS[name], seed=seed)
        guns.prepare(staging, events, events, samples={name: settings}, threads=threads, streams=threads, first_event=first_event)
        (staging / name).rename(run)
        shutil.rmtree(staging)
        manifest = dict(kind="gun", **settings, antiparticles=True)
    else:
        physics.FRAGMENT = PHYSICS[name]
        physics.prepare(run, events, threads, threads, seed)
        for stage in (1, 2, 3):
            config = run / f"step{stage}_cfg.py"
            text = config.read_text().replace("ttbar 14 TeV CP5 PU0 inclusive PF validation", f"{name} 14 TeV CP5 PU0 inclusive PF validation")
            if stage == 1:
                text += f"\nprocess.source.firstEvent = cms.untracked.uint32({first_event})\n"
            config.write_text(text)
        manifest = dict(kind="physics", generator=PHYSICS[name], com_energy_GeV=14000, truth_seeds=[2212, -2212])
    manifest.update(sample=name, events=events, first_event=first_event, seed=seed, threads=threads, geometry="ExtendedRun4D121", pileup=0)
    (run / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def run_chunk(run, label):
    env = dict(os.environ, APPTAINER_NV="true", SITECONFIG_PATH="/cvmfs/cms.cern.ch/SITECONF/T2_EE_Estonia", CMSSW_RUN_DIR=str(run))
    status_file = run / "status.json"
    status = json.loads(status_file.read_text()) if status_file.exists() else {}
    stages = [
        (f"step{i}", [str(REPO / "env.sh"), "cmsRun", "-j", str(run / f"step{i}_FrameworkJobReport.xml"), str(run / f"step{i}_cfg.py")])
        for i in (1, 2, 3)
    ]
    extract = [str(REPO / "env.sh"), "python3", str(REPO / "scripts/cmssw/extract_association_metrics.py"), str(run / "step3.root")]
    stages.append(("associations", extract + ["--skip-legacy", "--sparse", "--output", str(run / "truth_postprocessing_weights.json")]))
    for stage, command in stages:
        if status.get(stage, {}).get("exit_code") != 0:
            print(f"{label}: starting {stage}", flush=True)
            status[stage] = dict(started=datetime.now(timezone.utc).isoformat())
            status_file.write_text(json.dumps(status, indent=2) + "\n")
            with (run / f"{stage}_run.log").open("w") as log:
                result = subprocess.run(command, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
            status[stage].update(exit_code=result.returncode, finished=datetime.now(timezone.utc).isoformat())
            status_file.write_text(json.dumps(status, indent=2) + "\n")
            print(f"{label}: {stage} exit {result.returncode}", flush=True)
            if result.returncode:
                return False
        for file in CONSUMED.get(stage, []):
            (run / file).unlink(missing_ok=True)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--samples", nargs="+", default=[*GUNS, *PHYSICS], choices=[*GUNS, *PHYSICS])
    parser.add_argument("--gun-events", type=int, default=1000)
    parser.add_argument("--physics-events", type=int, default=500)
    parser.add_argument("--gun-chunk-events", type=int, default=500)
    parser.add_argument("--physics-chunk-events", type=int, default=125)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--seed-base", type=int, default=385001)
    args = parser.parse_args()
    suite = args.run_dir.resolve()
    suite.mkdir(parents=True, exist_ok=True)
    failed = []
    for name in args.samples:
        events, size = (args.gun_events, args.gun_chunk_events) if name in GUNS else (args.physics_events, args.physics_chunk_events)
        sample_index = [*GUNS, *PHYSICS].index(name)
        ok = True
        for index, start in enumerate(range(0, events, size)):
            run = suite / name / f"chunk{index:03d}"
            if not run.exists():
                run.parent.mkdir(exist_ok=True)
                prepare(run, name, min(size, events - start), start + 1, args.threads, args.seed_base + 1000000 * sample_index + 10000 * index)
            ok = run_chunk(run, f"{name} chunk {index}")
            if not ok:
                failed.append(name)
                break
        if ok:
            (suite / name / "production_complete.json").write_text(json.dumps(dict(events=events), indent=2) + "\n")
    (suite / "suite_status.json").write_text(
        json.dumps(dict(samples=args.samples, failed=failed, finished=datetime.now(timezone.utc).isoformat()), indent=2) + "\n"
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
