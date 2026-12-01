# Key4hep input modalities: hits, tracks + calo hits, tracks + clusters

[PDF slides](output/key4hep_input_modalities.slides.pdf) ·
[HTML slides](output/key4hep_input_modalities.slides.html) ·
[Event animation (MP4)](output/key4hep_input_modalities_events.mp4) ·
[Source notebook](key4hep_input_modalities.ipynb) ·
[Executed notebook](output/key4hep_input_modalities.executed.ipynb) ·
[Endpoint metrics (CSV)](output/endpoint_metrics.csv) ·
[Trajectories (CSV)](output/trajectories.csv)

This study compares the first CLD, CLIC, ILD and IDEA trainings on the key4hep v1.4.0 general (`*_full`) datasets introduced in
[PR #544](https://github.com/jpata/particleflow/pull/544), which was open at the time of writing. Each detector is trained
with three input selections through `full_elements`, against identical truth targets (visible status-1 generator particles):

| Label | `full_elements` | Extra override |
| --- | --- | --- |
| Tracker + calo hits | `[hit_tracker, hit_calo]` | – |
| Tracks + calo hits | `[track, hit_calo]` | `model.heptv2.track_hash_at_calo: true` |
| Tracks + clusters | `[track, cluster]` | `model.heptv2.track_hash_at_calo: true` |

The question is how the validation metrics evolve over 100k optimizer steps for each detector and input selection.
CLD, CLIC and ILD also have a Pandora PF baseline scored on all target particles.

## Runs and data

The runs come from the `key4hep_full_inputs_100k` scenario (`configs/training/scenarios/key4hep_full_inputs_100k.yaml`,
added in commit `120d94f6` on branch `jp_20261026_track_calo_datasets`). The scenario manifests record initial training
revision `120d94f6b1a466796d3f8c80e64bf39b3f962ef3`. The table covers CLD, CLIC and ILD, with the IDEA runs listed below.

| Archived run | Original run ID | GCDs | Global batch | Wall time |
| --- | --- | ---: | ---: | ---: |
| `cld_hits` | `cld_hits_seed12345_20261127_165204_390528` | 8 | 32 | 23.8 h |
| `cld_track_calohit` | `cld_track_calohit_seed12345_20261127_165204_499353` | 8 | 32 | 23.4 h |
| `cld_track_cluster` | `cld_track_cluster_seed12345_20261127_165204_601284` | 1 | 32 | 24.9 h |
| `clic_hits` | `clic_hits_seed12345_20261127_165204_518375` | 8 | 32 | 24.0 h |
| `clic_track_calohit` | `clic_track_calohit_seed12345_20261127_165204_533227` | 8 | 32 | 23.6 h |
| `clic_track_cluster` | `clic_track_cluster_seed12345_20261127_165204_617665` | 1 | 32 | 24.6 h |
| `ild_hits` | `ild_hits_seed12345_20261127_165204_575485` | 8 | 16 | 23.7 h |
| `ild_track_calohit` | `ild_track_calohit_seed12345_20261127_165204_588326` | 8 | 32 | 22.2 h |
| `ild_track_cluster` | `ild_track_cluster_seed12345_20261127_165204_642453` | 1 | 32 | 37.7 h |

All runs were started on 2026-11-27 on LUMI (AMD MI250X GCDs) and completed 100,000 steps. Common settings: seed 12345,
models `pyg-{cld,clic,ild}-hits-heptv2-set-v1` with the scenario's common overrides, LAMB, OneCycle with peak learning
rate 1e-3 and `pct_start` 0.3, bf16, validation and checkpointing every 1,000 steps. Training, validation and test samples
are `<det>_edm_{ttbar,qq,ww_fullhad}_full` TFDS 1.0.0, splits 1–10, with `nvalid = ntest = 512`.

- **Particle and event metrics** (`valid/metrics/particle/...`) use a fixed validation subsample at every checkpoint:
  128 events per rank, so 1,024 events for the 8-GCD runs and 128 for the 1-GCD track+cluster runs. Class indices are 1 charged hadron, 2 neutral hadron, 3 photon, 4 electron, 5 muon.
- **Jet metrics** (`step/<sample>/jet_ratio/...`) use the test samples (about 3,000 target jets per process). The slides
  show equal-weight means over the three processes; `trajectories.csv` keeps the per-run means, and the histories keep
  per-process values.
- **Endpoint** values are the mean of the five checkpoints from 96k to 100k. Their spread (at most 0.003 for rates) is
  checkpoint jitter on the same events, not sampling uncertainty.
- **Target sets differ by input selection.** The PR #544 loader keeps only particles that own at least one selected
  element, and a charged particle without a selected tracking element becomes neutral. Hit and track+calo-hit runs keep
  almost all targets (77 per event in validation), while track+cluster runs drop the 10–13% of particles that leave no
  track or cluster. The smaller target set is easier: the same Pandora candidates would gain 0.04–0.05 in F1 and
  0.16–0.17 in photon efficiency if scored on it.
- Curves show raw checkpoint values faintly and a causal EMA with a 3k-step half-life in bold. Each row shares a y-range
  across detectors.

### Re-evaluated jet metrics for CLD, CLIC and ILD

During training, `run_test` did not pass `full_elements` to the test loader, so the in-training jet metrics of the track
inputs were computed on the wrong element selection. Commit `ccbb9259` ("Fix full-input evaluation and replay checkpoint
metrics") fixed this and added `scripts/training/reevaluate_manifest.py`, which replayed every checkpoint and wrote
`history_reevaluated/`. The analysis uses `history_reevaluated/` where present and checks that only `step/*` (jet) keys
differ from the original history. Hit runs were not affected and have no re-evaluation. The TensorBoard writers still hold
the pre-fix jet values for the track inputs.

### Pandora PF baseline

`compute_pf_baseline.py` scores the Pandora candidates (`ycand` of the PF view `<det>_edm_<proc>_pf`, TFDS 3.4.0 for
CLD and CLIC and 0.2.0 for ILD) against the full-view targets of `<det>_edm_<proc>_full` 1.0.0. It uses the TFDS test
split of split 1 for tt̄, qq and WW→hadrons: 1,500 events for CLD and CLIC and 1,490 for ILD. The full-view test events
are a subset of the PF-view test events, in a different order. Events are paired by generator MET, generator jets and
sorted track pT, and every full-view event must map to exactly one PF event. `genmet` alone is not unique, since most qq
events share the same value.

For each input selection, the targets are rebuilt with the logic of `materialize_full_example` (PR #544), and the archived
JSON keeps the PF scores for all three. The slides use one baseline: PF scored on the most inclusive set, the raw-hits
(`[hit_tracker, hit_calo]`) targets, which hold every visible particle with any element. The track+calo-hit targets are
practically the same set (77.0 vs 77.1 per event in validation). The baseline
then reuses `compute_validation_particle_metrics` and the jet clustering, `match_jets` and `jet_matching_metrics` from the
repository: ee-genkt with R = 0.4 and p = −1, jets with pT > 5 GeV, ΔR < 0.1, and a 50% response cut. Rebuilt target
multiplicities (75.8 / 77.1 / 75.8 per event for the hit view and 68.1 / 68.7 / 65.7 for track+cluster) agree with the
validation histories. The result is archived as `inputs/pf_baseline/pf_baseline.json` with dataset directory checksums.

In the trajectory plots, the grey dash-dot line is this PF baseline. On the endpoint slides it appears as a dashed bar and
a separate table row. The PF values come from split-1 test events, while the curves use validation events from splits
1–10. Both come from the same production. Track+cluster runs are scored on fewer targets than the PF baseline, so part of
their gain over PF comes from the target set.

### GPU memory and utilization

`collect_telemetry.py` reduces each rank's benchmark `telemetry.jsonl` (device samples every ~1.3 s) and `steps.jsonl`
(one record per training step) to one-minute bins. It archives them as `benchmark/telemetry_1min.csv.gz` and
`benchmark/steps_1min.csv.gz`, with each rank's `phases.jsonl` copied as `phases_rank<r>.jsonl`. The raw files (about
4 GB in total) are not archived. VRAM is the device's `memory_used_bytes` as reported by the driver, which includes the
PyTorch caching allocator, out of 64 GiB per MI250X GCD. Training-phase values use bins where at least 90% of the samples
are in the training loop. `output/gpu_summary.csv` gives the per-run numbers.

- The 8-GCD runs (4 events per GCD; ILD hits 2) hold 14–22 GiB per GCD in training, with peaks of 17–30 GiB. They are
  89% busy in the training loop, and data-loader wait is about 1% of step time.
- The one-GCD track+cluster runs hold all 32 events in 3.8–4.0 GiB. Their 19–39 GiB peaks come from the validation and
  testing cycle every 1,000 steps, and the memory is released afterwards. CLD and CLIC stay 84% busy.
- ILD track+cluster is input-bound. Its data-loader wait rises from about 0.15 s to 0.5–0.7 s per step (37% of step time
  on average), GPU busy falls from about 70% to 45%, and the run took 37.7 h instead of about 25 h. That job ran on a
  partial `small-g` node with 2 loader workers.

### Hit positions and PCA colors

The deck shows the first split-1 tt̄ test event for each detector, in meters. The left panel is an orthographic view
with the beam axis `z` horizontal. The right panel is the transverse `x–y` view. Each detector uses the same camera and
plot limits across all three input selections. The limits enclose every plotted hit, cluster and trajectory.

`compute_hit_pca.py` runs each detector's final hit-based checkpoint on its event and takes the 256-value backbone output
for every unpadded tracker and calorimeter hit. It fits centered PCA independently on each event. PC1, PC2 and PC3
control the red, green and blue channels, respectively, with each score clipped and scaled between its 2nd and 98th
percentiles within the event. The three components explain 36.5% / 33.0% / 35.1% / 36.0% of the variance for CLD / CLIC /
ILD / IDEA. The PCA colors have an event-local meaning.

`inputs/hit_pca/` archives the hit positions, hit types, PCA scores and explained variance. Its provenance records each
checkpoint hash and the TFDS event index. The displayed embeddings use the CPU float32 inference path at revision
`120d94f6`. The slide renderer reads the archive directly.

The tracks + calorimeter hits slide uses the same four tt̄ events with the final `track_calohit` checkpoints. Its PCA
uses one vector per fitted track and one per calorimeter hit in a joint fit within each event. Each trajectory uses the
same RGB color along its length. The three components explain 38.9% / 36.3% / 38.2% / 37.4% of the variance for CLD / CLIC /
ILD / IDEA.

The curves follow the `phi0 − omega * arc` bending convention in `scripts/visualize_key4hep.py` and start at the stored
TFDS perigee `(-D0 sin(phi0), D0 cos(phi0), Z0)` as in `mlpf/model/calo_entry.py`. The fitted signed `omega` includes the
solenoid field (2 / 4 / 2 / 2 T for CLD / CLIC / ILD / IDEA). The extraction checks that
`pT * abs(omega) = 3e-4 * abs(B)` in GeV and millimeters. The displayed paths end at the model's nominal calorimeter
barrel or endcap, whichever they reach first. Curling trajectories show at most one turn.
`inputs/track_calohit_pca/` archives the curves, hit positions, PCA scores and checkpoint provenance.

The tracks + clusters slide uses the same tt̄ events, helix paths and spatial scale. Points mark the stored cluster
centroids. PCA uses one vector per track and one per cluster from the final `track_cluster` checkpoint for that detector.
PC1–3 explain 26.2% / 23.2% / 24.8% / 33.8% of the variance for CLD / CLIC / ILD / IDEA.
`inputs/track_cluster_pca/` holds the projected data and checkpoint provenance.

The animation uses tt̄ test indices 0, 2 and 3 of split 1 for each detector. Within each event it shows raw hits,
tracks + calo hits, then tracks + clusters. The camera and per-detector plot limits stay fixed throughout the
animation. The video uses short dissolves between input selections and direct cuts between events.

### Archived learned-representation analysis

`compute_representations.py` reruns the nine `checkpoint-100000.pth` models (at revision 120d94f6) on the same
300 split-1 test events per detector (the first 100 of each process). Each model reads the event with its own input
selection. For every particle, it records two 256-value vectors:

- **encoder:** the backbone output that the set decoder attends to, averaged over the elements the particle owns.
  The median is 2 elements for tracks + clusters, 67–74 for tracks + calo hits and 81–200 for hits.
- **decoder:** the final set-decoder slot after the output norm, for the slot matched to the particle by the validation
  matching (ΔR < 0.1 and relative pT error < 0.5).

Particles are paired across models by `particle_number`. The vectors (float16) and truth columns are archived in
`inputs/representations/<detector>.npz`, about 58 MB each, with the checkpoint SHA256 sums in `provenance.json`. The
notebook computes the following on the 13–16k particles per detector that all three models reconstruct:

- **Linear CKA** for each pair of models, with a 20-fold event bootstrap; the bootstrap spread is ≤ 0.006.
- **CKA beyond kinematics:** the same CKA after a least-squares fit removes the truth basis (class one-hot, charge,
  log pT, log E, η, sin φ, cos φ, and their squares and products) from both models' vectors.
- **Ridge cross-prediction:** held-out R² of a map from one model's vectors to another's, using even/odd event folds.
- **Linear probes** for the truth basis and the true class.

The archived single-event figure puts the three models in one frame. The aligned frame is built in three steps:

1. Each model's vectors are centred and scaled to unit mean squared norm.
2. The track-input models are rotated onto the hits model with orthogonal Procrustes. A rotation keeps distances, and
   it is fitted on the other events.
3. All three are projected on the two leading principal components of the aligned vectors, oriented so that charged
   hadrons are on the left and higher energy is up. PC2 correlates with log E at 0.85 for the encoder and 0.66 for the
   decoder.

The event shown is the CLD qq event with the median number of commonly reconstructed particles. In the full space, a
particle's three vectors are 0.70–0.72 apart, against 1.2–1.4 between different particles of that event.

The overlap of missed particles is computed on all particles that own an element in every selection.
`output/representation_metrics.csv` has every value.

- Encoders that share calorimeter hits are similar (CKA 0.88). After the kinematics are removed, they stay at
  0.70 / 0.72 / 0.59 (CLD / CLIC / ILD). The cluster encoder is less similar to either hit encoder: 0.75–0.78 raw and
  0.33–0.49 beyond kinematics. Cross-prediction is asymmetric: tracks + clusters predict the hits encoder with
  R² 0.72–0.75, but hits predict the cluster encoder with only 0.54–0.56. The single cluster element carries structure
  that the averaged hit encodings do not expose linearly.
- Decoder slots are similar for every pair (CKA 0.72–0.84), but only 0.14–0.36 remains beyond the kinematics. The truth
  basis explains 47–57% of the slot variance. What the decoders share is mostly the target, not the input.
- On ILD, the hits decoder is the least similar to the others (0.24 and 0.14 beyond kinematics) and has the lowest class
  probe (0.73 balanced accuracy, against 0.80 for both track inputs).
- The three models miss different particles. Of particles visible to all three selections, 4.5 / 4.0 / 7.4% are missed
  by all three and 24 / 21 / 34% by at least one. The Jaccard overlap of any two miss sets is 0.29–0.46. Only the hits model
  misses 8.3 / 4.7 / 11.4%, and just 38–41% of those are charged, so the hits deficit is not only tracking.

## Findings (endpoint, CLD / CLIC / ILD)

- Tracks + clusters give the lowest unweighted validation loss (0.314 / 0.305 / 0.413) and particle F1 0.876 / 0.887 /
  0.841. Their smoothed F1 passes 0.80 at 17k / 14k / 38k steps.
- Tracks + calo hits reach F1 0.868 / 0.867 / 0.803, with equal or lower MET error than clusters
  (4.13 / 4.26 / 4.75 GeV vs 4.17 / 4.56 / 4.88 GeV) and higher neutral-hadron efficiency.
- Tracker + calo hits reach F1 0.801 / 0.850 / 0.721 and are still improving at 100k. Their main deficit is charged-hadron
  efficiency (0.90 / 0.94 / 0.81 vs ≥ 0.96 with tracks). They have the highest neutral-hadron efficiency (0.60 / 0.60 / 0.50).
- Jet response IQR is 0.067 / 0.066 / 0.075 with clusters, 0.070 / 0.070 / 0.083 with calo hits and 0.112 / 0.093 / 0.130
  with hits. Response-qualified jet F1 is 0.93–0.97 for all nine runs.
- Against Pandora PF on all targets (F1 0.773 / 0.773 / 0.693), every model has higher particle F1:
  +0.03/+0.10/+0.10 (CLD), +0.08/+0.09/+0.11 (CLIC) and +0.03/+0.11/+0.15 (ILD) for hits/tracks+calo hits/tracks+clusters.
  Every model also has higher purity, matched PID accuracy and jet F1. PF keeps the best MET (3.8 / 3.7 / 3.5 GeV against
  4.1–6.0 GeV). Its jet IQR (0.067 / 0.066 / 0.063) is matched only by tracks+clusters on CLD and CLIC. On ILD, both
  track inputs have lower neutral-hadron efficiency than PF.

## IDEA results

These runs use the same scenario, samples and 100k-step endpoint definition. IDEA's candidate reference is built from
truth, so the slides compare the three trained models. See the [IDEA dataset guide](../../../docs/datasets/idea.md).

| Inputs | Original run ID | GCDs | Global batch | Validation events | Worker time |
| --- | --- | ---: | ---: | ---: | ---: |
| Tracker + calo hits | `idea_hits_seed12345_20261127_165204_547985` | 8 | 8 | 1,024 | 22.4 h |
| Tracks + calo hits | `idea_track_calohit_seed12345_20261127_165204_560480` | 8 | 32 | 1,024 | 34.1 h |
| Tracks + clusters | `idea_track_cluster_seed12345_20261127_165204_630350` | 1 | 32 | 128 | 67.8 h |

- Tracks + calo hits have the highest particle F1 (0.719, versus 0.692 for tracks + clusters and 0.667 for raw hits) and
  photon efficiency (0.697). The track inputs have charged-hadron efficiencies of 0.953–0.957, versus 0.713 for raw hits.
  Raw hits lead in neutral-hadron efficiency (0.490). They used one event per GCD for the drift-chamber hit sequences,
  yielding 0.8 M training events versus 3.2 M for each track-input run. The two hit selections use the same 1,024 validation
  events. The smaller track+cluster validation sample prevents a direct comparison of target counts per event.
- Tracks + calo hits have the narrowest jet response (IQR 0.143 versus 0.158 for tracks + clusters and 0.160 for raw hits).
  Response-qualified jet F1 is 0.908, 0.904 and 0.915, respectively. Jets follow the same equal-weight process average as
  the other detectors. The analysis uses replayed jet metrics at 79k for raw hits, throughout training for tracks + calo
  hits and through 69k for tracks + clusters. The cluster run resumed at step 69,001 and its checkpoints after 69k use
  the corrected test selection.
- Median training VRAM is 15.0 / 29.7 / 57.6 GiB per GCD in table order, with about 1% of step time spent waiting for
  data in all three runs. IDEA's tracks + clusters reach 64.0 GiB at peak and take 67.8 worker hours. For resumed runs,
  the GPU plots concatenate worker sessions in one-minute bins. Worker time includes any reprocessed steps and excludes
  the time between jobs. The step median omits the first 100 steps of each worker session.

## Limitations for CLD, CLIC and ILD

- One seed per configuration; OneCycle anneals to zero at 100k, so the still-rising hit curves indicate under-training.
- ILD hits used global batch 16 and saw 1.6 M events, against 3.2 M for all other runs.
- Track + cluster runs used one GCD and the others eight, with the same global batch.
- The hit recipe was used for all inputs without per-input tuning.
- The hit-grouping loss covers different elements per selection, so loss values are only indicative across inputs.
- Track+cluster runs are scored on a smaller and easier target set than the other runs and than the PF baseline.
- 1,024 (or 128 for track+cluster) validation events limit the resolution of event-level metrics such as MET. The PF
  baseline uses different events (split-1 test) from the same population.

## Archive and render

For CLD, CLIC and ILD, `inputs/<detector>_<modality>/` contains, copied unmodified: `history/` (all 100 step JSONs), `history_reevaluated/`
(track inputs only), the rank-zero log as `train.log`, the train and validation TensorBoard writers in
`tensorboard/train/` and `tensorboard/valid/`, `train-config.yaml`, `hyperparameters.json`, `scenario-manifest.json`,
`particleflow_spec.yaml`, the complete `plots_step_100000/` directory, and the rank-zero benchmark `metadata.json` and
`summary.json`. `inputs/pf_baseline/pf_baseline.json` holds the Pandora baseline. `inputs/representations/` holds the per-particle vectors of the final checkpoints. `inputs/runs.json` maps archive names to run IDs and `inputs/SHA256SUMS` covers all archived files.
The archive is about 1.3 GB, mostly TensorBoard writers (55–117 MB per run) and histories (15 MB per run, 30 MB with
re-evaluation). Checkpoints, prediction parquets, `model_kwargs.pkl`, ranks 1–7 logs and the raw benchmark traces are excluded; the
traces are kept as one-minute reductions (see above). The study does not depend on earlier archives.

The IDEA archive in `inputs/idea/` contains the original and replayed histories, rank-zero training logs, validation
TensorBoard writers, scenario manifests, run IDs, reduced benchmark telemetry and checksums. The endpoint, trajectory
and GPU CSVs cover all four detectors, as do the associated slides. The archived per-particle representations cover
CLD, CLIC and ILD. The hit PCA archive covers all four detectors.

The analysis cross-checks 2,400 history values (validation unweighted loss and particle F1) against the validation
TensorBoard writers.

The archive was created once with the following commands. The PF and representation steps need the local TFDS directories, the repository's
`mlpf` package, FastJet and TensorFlow Datasets.

```bash
.venv/bin/python notebooks/studies/20261130_key4hep_input_modalities/collect_inputs.py \
  results/experiments/key4hep_full_inputs_100k
.venv/bin/python notebooks/studies/20261130_key4hep_input_modalities/collect_inputs.py \
  results/experiments/key4hep_full_inputs_100k --idea
.venv/bin/python notebooks/studies/20261130_key4hep_input_modalities/collect_telemetry.py \
  results/experiments/key4hep_full_inputs_100k
.venv/bin/python notebooks/studies/20261130_key4hep_input_modalities/collect_telemetry.py \
  results/experiments/key4hep_full_inputs_100k --idea
.venv/bin/python notebooks/studies/20261130_key4hep_input_modalities/compute_pf_baseline.py \
  /mnt/work/mlpf/tensorflow_datasets
git worktree add --detach /path/to/pf120 120d94f6
.venv/bin/python notebooks/studies/20261130_key4hep_input_modalities/compute_representations.py \
  results/experiments/key4hep_full_inputs_100k /mnt/work/mlpf/tensorflow_datasets /path/to/pf120
.venv/bin/python notebooks/studies/20261130_key4hep_input_modalities/compute_hit_pca.py \
  results/experiments/key4hep_full_inputs_100k /mnt/work/mlpf/tensorflow_datasets /path/to/pf120
.venv/bin/python notebooks/studies/20261130_key4hep_input_modalities/compute_hit_pca.py \
  results/experiments/key4hep_full_inputs_100k /mnt/work/mlpf/tensorflow_datasets /path/to/pf120 --modality track_calohit
.venv/bin/python notebooks/studies/20261130_key4hep_input_modalities/compute_hit_pca.py \
  results/experiments/key4hep_full_inputs_100k /mnt/work/mlpf/tensorflow_datasets /path/to/pf120 --modality track_cluster
```

`compute_representations.py` needs a CUDA GPU (it ran on an RTX 5060 Ti in about 10 minutes) and the checkpoints.

To regenerate the animation from the checkpoints and local TFDS directories, with Pillow and FFmpeg installed:

```bash
.venv/bin/python notebooks/studies/20261130_key4hep_input_modalities/render_event_animation.py \
  results/experiments/key4hep_full_inputs_100k /mnt/work/mlpf/tensorflow_datasets /path/to/pf120
```

From the repository root, render with:

```bash
notebooks/studies/20261130_key4hep_input_modalities/render.sh
```

Use `--in-process` where Jupyter kernel sockets are restricted. Rendering needs NumPy, scikit-learn, threadpoolctl, Matplotlib, TensorBoard, IPython,
nbformat and nbclient, and exports the executed notebook, the standalone HTML deck, SVG/PDF figures, the CSV and JSON
summaries, and a PDF of the slides when Chrome or Chromium is available. `PYTHON_BIN` and `CHROME_BIN` override the local
executables.
