# CLD TFDS smoke test on ml.cern.ch

This two-task Kubeflow pipeline exercises download, decoding, and training on CLD
track-and-cluster TFDS data. It does not rerun detector simulation, convert ROOT
files, or build TFDS.

The CPU task downloads only partition `1`, version `3.4.0`, of the `ttbar`,
`ww_fullhad`, and `qq` samples from a [pinned Hugging Face revision](https://huggingface.co/datasets/jpata/particleflow/tree/b024304b5dd9e47e9d71d7e51ad77029e5002d8d/tensorflow_datasets/cld)
(about 150 MB). It decodes a record from each train and test split and writes
`dataset.json`. The GPU task uses a small attention model and
`--data_config 1` with the standard three-sample CLD recipe. It checks for finite
training and validation losses and reloads the final checkpoint.
It publishes the latest finite scalars as `validation_metrics` and a
self-contained `validation_plots` HTML artifact for the Kubeflow UI. The
charts show total loss, validation particle matching, and jet response and F1
from the separate test evaluation.

## Build and publish the image

From the repository root, use `uv lock` if you do not already have a compatible
`uv.lock`. The root lock file is local to the checkout and is not tracked.
The image build uses the resulting lock without updating it. Keep the lock
used for a published image if you need to rebuild it.

```bash
uv lock --check
# Replace MYPROJECT with a CERN registry project you can push to.
CLD_IMAGE_TAG="registry.cern.ch/MYPROJECT/particleflow-cld-tfds:$(git rev-parse --short HEAD)"
docker build --platform linux/amd64 -f deploy/cern-ml/Dockerfile -t "$CLD_IMAGE_TAG" .
docker push "$CLD_IMAGE_TAG"
```

The task namespace must be able to pull the image. Prefer the
`registry.cern.ch/…@sha256:…` reference reported by the push when compiling the
pipeline.

## Compile and submit

Keep the compiler in a separate environment from the training dependencies.

```bash
uv venv --python 3.11 /tmp/particleflow-kfp
uv pip install --python /tmp/particleflow-kfp/bin/python -r deploy/cern-ml/requirements-compiler.txt
/tmp/particleflow-kfp/bin/python deploy/cern-ml/compile_pipeline.py \
  --image "$CLD_IMAGE_TAG" --output /tmp/cld-tfds-smoke.yaml
```

Upload the YAML in the [Pipelines dashboard](https://ml.cern.ch/_/pipeline/) and
create a run in your personal profile. The defaults are two training steps and
a single A100. Validation runs every step by default, so the two-step smoke
produces two plotted points. Set `validation_interval` higher for longer
runs to avoid running test inference and plotting at every step. CERN assigns
CPU and RAM for the GPU task from its GPU flavor.
If needed, recompile with `--gpu-product` set to the CERN selector
for another full NVIDIA GPU. The CPU task needs outbound access to Hugging Face
and its download CDN. This pipeline does not require EOS or CVMFS mounts.

Each task stages files in its local temporary directory. The CPU task emits
the verified TFDS files and manifest as a Kubeflow `Dataset` artifact. The GPU
task reads that artifact and emits a `result` artifact with the checkpoint,
config, logs, and `smoke-result.json`, along with the same validation HTML
and scalar JSON. The dataset and result artifacts are tar archives. Once
downloaded, extract the result with `tar -xf result` and open
`smoke-result.json` or `validation.html`. The report paths are relative to
the extracted bundle.

The pipeline uses Kubeflow's configured artifact store and does not need
a writable `/shared` mount. Both tasks run afresh on each invocation.

## Run a time-bounded A100 training

Pass `--long-run` to `compile_pipeline.py` for the standard CLD
track-and-cluster attention recipe with BF16 and Flash attention. It trains on
the full published training partition. Its one GPU task measures the throughput
and peak reserved memory of several batch sizes, then trains with a fast batch
that leaves at least 18% memory headroom in calibration. When two candidates are
within 5% in throughput, it picks the smaller one.

The `budget_seconds` run parameter defaults to 1800. The GPU task spends part
of that time on calibration and reserves time for final evaluation. It stops
after a completed optimizer update, saves a final checkpoint, and performs a
final validation and jet test. Queueing and image pulls are outside that budget.
The result bundle includes the scalar metrics and plots, calibration logs, and
`performance.json` with the measured throughput, memory, and GPU activity.

## Run a fixed number of steps on an A100

```bash
/tmp/particleflow-kfp/bin/python deploy/cern-ml/compile_pipeline.py \
  --fixed-run --image "$CLD_IMAGE_TAG" --output /tmp/cld-tfds-a100-fixed.yaml
```

This mode skips batch calibration. It defaults to `batch_size=128`,
`steps=10000`, and `validation_interval=2000`. With those settings, validation
loss, particle matching, test-split inference, and jet metrics run at steps
2000, 4000, 6000, 8000, and 10000. All four report panels share an optimizer
step axis from 0 to 10000. Kubeflow sets a hard Kubernetes
deadline of 3600 seconds on the GPU pod. It does not cover dataset preparation
or time queued before the pod starts. A completed run publishes `validation_plots`
and `validation_metrics` plus a separately downloadable `final_checkpoint` model
artifact and the full result bundle.

## Compare the three CLD full input views

```bash
/tmp/particleflow-kfp/bin/python deploy/cern-ml/compile_pipeline.py \
  --full-comparison --image "$CLD_IMAGE_TAG" --output /tmp/cld-full-comparison.yaml
```

The CPU preparation task downloads all train/test shards for the published
configuration `1` of CLD `ttbar`, `ww_fullhad`, and `qq` from the pinned
[Hugging Face dataset revision](https://huggingface.co/datasets/jpata/particleflow/tree/83a2cc383204f88c4cc7a8b6db293db36c6f8494/tensorflow_datasets/cld).
The `_full` v1.0.0 files are about 4.49 GB in total. The three jobs use the same
prepared dataset artifact. Each uses `pyg-cld-hits-heptv2-set-v1`, seed 12345,
BF16 and the same batch size, switching `full_elements` between `[track,
cluster]`, `[track, hit_calo]` and `[hit_tracker, hit_calo]`.

The defaults are 10,000 optimizer steps, batch 2 per GPU, and validation, test
inference and jet metrics every 2,000 steps. Batch 2 is a conservative common
starting point for the much longer hit sequences. GPU tasks run sequentially
to fit a one-GPU quota and each has a one-hour pod deadline. A deadline can
prevent completion if a view is too slow. The final CPU task requires complete
histories from all three runs before publishing `comparison_plots` and
`comparison_history`. Each training task also publishes a final model and
metrics. Physics panels share a step axis. The GPU panels use elapsed worker
time and the same mode colors. They show 15-second bins of peak device VRAM
and mean GPU busy percentage, with per-mode overall time-weighted utilization,
sampling coverage, and peak PyTorch reserved memory in the report and scalar
metadata. Utilization includes validation and inference but excludes queuing
and dataset staging. Missing readings are not filled with zero.

By default, validation and jet inference each read up to 32 events per sample
from the TFDS test split. They are training diagnostics, not independent test
estimates. The underlying events are the same across modes, but the particle
target collection depends on the selected input elements, so the report shows
target count alongside loss and particle F1. To test the pipeline wiring use
`steps=4`, `validation_interval=2`, `validation_events=2`, `test_events=2`.

For reruns, use `--reuse-dataset-uri` with the `dataset` artifact URI from a
previous `prepare-cld-full` task. This reuses the same pinned shards without
uploading another copy. A CPU task checks that the artifact store accepts a
small write before the first GPU task starts.

To retain the final comparison in EOS, compile with `--eos-report-root`
pointing to a writable directory below `/eos`. Only the final CPU export task
needs EOS for report export. It saves `comparison.html` and `comparison.json` in
`<root>/<UTC report date>/<steps>-b<batch>-<Kubeflow run ID>/`. The export retries
twice if the mount or copy fails. It accepts identical existing files and
refuses to replace different ones. The original
Kubeflow artifacts are still published. For a Team Profile, use the team's EOS
area and follow the [CERN profile guide](https://gitlab.cern.ch/mlops/docs/-/blob/master/docs/team_profiles/index.md)
to make it writable from the profile.

### Pod deletion and recovery

In Argo 3.4, `pod deleted` means the workflow controller no longer sees a pod
whose terminal status it has not recorded. It does not identify who removed
the pod. Argo also has a separate PodGC policy for completed pods. For actual
deletion attribution, ask the platform team to match the run's pod name and
timestamp against Kubernetes audit and controller logs.
[Argo 3.4 controller source](https://github.com/argoproj/argo-workflows/blob/v3.4.17/workflow/controller/operator.go#L1065-L1095)
· [Argo pod-deletion guide](https://argo-workflows.readthedocs.io/en/release-3.4/tolerating-pod-deletion/)

For long jobs, enable segmented training in the full comparison:

```bash
/tmp/particleflow-kfp/bin/python deploy/cern-ml/compile_pipeline.py \
  --full-comparison --image "$CLD_IMAGE_TAG" \
  --checkpoint-root /eos/user/Y/YOURUSER/particleflow/checkpoints \
  --segments 5 --checkpoint-every 500 \
  --output /tmp/cld-full-resilient.yaml
```

With the default run parameters, each input view runs as five 2,000-step GPU
tasks. A task has a one-hour deadline. The learning-rate schedule still spans
all 10,000 steps, and validation, test-split inference, and jet evaluation run
at steps 2,000, 4,000, 6,000, 8,000 and 10,000. For a wiring test, compile with
`--segments 2 --checkpoint-every 1` and submit with `steps=4`,
`validation_interval=2`, `batch_size=2`, `validation_events=2`, and
`test_events=2`. Each segment must end at a validation boundary. Use
`--reuse-dataset-uri` to avoid staging another copy of the input artifact.

With an EOS checkpoint root, each GPU task requests an EOS mount and uses
`<checkpoint-root>/<Kubeflow run ID>/<input mode>/`. It keeps the two newest
committed checkpoints plus the validation history and GPU telemetry. A new
attempt restores the model, optimizer, scheduler, loader and RNG state, then
continues after the last committed optimizer step. When training already
finished, the final task can republish the outputs without retraining. The
final comparison uses one validation point per scheduled step and includes GPU
telemetry from each attempted worker. The three views remain sequential for
the one-GPU quota. A newly submitted Kubeflow run gets its own state directory.
A profile with a writable `/shared` can instead use `--checkpoint-root` below
`/shared`. Keep that separate from the optional final EOS report export.
The EOS checkpoint configuration loads data in-process and does not add a
custom `/dev/shm` mount. It requests EOS labels on every container task
because the deployed Kubeflow backend reuses the Argo executor template.

The compiled GPU tasks request two retries, but CERN's Argo policy may not
retry every failure. For longer jobs, source your CERN token into
`KFP_TOKEN` and keep this watcher running in the compiler environment:

```bash
/tmp/particleflow-kfp/bin/python deploy/cern-ml/watch_resilient.py \
  "$KFP_RUN_ID" --namespace "$CERN_NAMESPACE" --max-retries 2 \
  --resume-package /tmp/cld-full-resilient.yaml
```

For recognized failures such as pod deletion, pod deadline, eviction, and
missing storage mounts, it submits a replacement only after the previous run
has failed. Supply the original package, which preserves the image, dataset,
and training recipe. The watcher sets `resume_state_run_id` so all replacements
use the original checkpoint directory. It stops on unclassified errors.
Without `--resume-package` it asks Kubeflow to retry the existing run instead.
An accepted in-place retry does not guarantee that CERN will start a new pod.

Without `--checkpoint-root`, state is temporary. If all three final histories
were published before a pod disappeared, import them into a CPU-only
comparison workflow to recover the report without retraining.

## Run the same tasks locally

```bash
CLD_SMOKE_DIR=$(mktemp -d)
uv run --locked python deploy/cern-ml/smoke.py prepare \
  --runs-root "$CLD_SMOKE_DIR" --manifest-output "$CLD_SMOKE_DIR/manifest-path"
uv run --locked python deploy/cern-ml/smoke.py train \
  --manifest "$(cat "$CLD_SMOKE_DIR/manifest-path")" --gpus 0
```

Use `--gpus 1` on a host with CUDA to exercise the GPU path. Either case is a
software smoke test, not a check of physics quality or model convergence.

To plot the saved history of an older run without retraining, extract its
result bundle and run:

```bash
uv run --locked python deploy/cern-ml/validation_report.py /path/to/extracted/training/history \
  --html validation.html --metrics validation-metrics.json
```

[CERN pipeline guide](https://gitlab.cern.ch/mlops/docs/-/blob/master/docs/pipelines/index.md) ·
[CERN storage guide](https://gitlab.cern.ch/mlops/docs/-/blob/master/docs/getting-started.md#storage)
