#!/bin/bash
# Run from the repository root. Dry-run by default.
set -euo pipefail

mode=${1:---dry-run}
backbone=${2:-heptv2}
if [[ $# -gt 2 || ( $mode != --dry-run && $mode != --submit ) ||
      ( $backbone != heptv2 && $backbone != attention && $backbone != both ) ]]; then
  echo "Usage: $0 [--dry-run|--submit] [heptv2|attention|both]" >&2
  exit 2
fi
submit=false
if [[ $mode == --submit ]]; then submit=true; fi
backbones=("$backbone")
if [[ $backbone == both ]]; then backbones=(heptv2 attention); fi
: "${ARRHENIUS_GPU_ACCOUNT:?Set the Slurm GPU account}"
: "${ARRHENIUS_WORK_DIR:?Set the project storage directory}"
export ARRHENIUS_WORK_DIR
export MLPF_CLD_DATA_DIR="${MLPF_CLD_DATA_DIR:-$ARRHENIUS_WORK_DIR/tfds}"
export ARRHENIUS_SCENARIO=configs/training/scenarios/cld_arrhenius_equal_events.yaml
export ARRHENIUS_IMAGE="${ARRHENIUS_IMAGE:-$ARRHENIUS_WORK_DIR/images/particleflow-gh200-cu128.sif}"

if "$submit"; then
  if [[ ! -r $ARRHENIUS_IMAGE ]]; then
    echo "Missing Arrhenius training image: $ARRHENIUS_IMAGE" >&2
    exit 1
  fi
  python3 - "$MLPF_CLD_DATA_DIR" <<'PYTHON'
import json
from pathlib import Path
import sys

for suffix in ("ttbar", "qq", "ww_fullhad"):
    name = f"cld_edm_{suffix}_full"
    for config in range(1, 11):
        data = Path(sys.argv[1]) / name / str(config) / "1.0.0"
        try:
            info = json.loads((data / "dataset_info.json").read_text())
            if not (data / "features.json").stat().st_size:
                raise ValueError("features.json is empty")
            splits = {split["name"]: len(split["shardLengths"]) for split in info["splits"]}
            for split in ("train", "test"):
                num_shards = splits[split]
                if not num_shards:
                    raise ValueError(f"{split} has no shards")
                for idx in range(num_shards):
                    shard = data / f"{name}-{split}.array_record-{idx:05d}-of-{num_shards:05d}"
                    if not shard.stat().st_size:
                        raise ValueError(f"{shard.name} is empty")
            if next(data.glob("*.part"), None) is not None:
                raise ValueError("partial files are still present")
        except (OSError, ValueError, KeyError) as exc:
            sys.exit(f"Missing or incomplete TFDS data: {data} ({exc})")
PYTHON
fi

for selected_backbone in "${backbones[@]}"; do
  for gpus in 1 2 4; do
    memory_args=()
    case "$gpus" in
      1) walltime=12:00:00 ;;
      2) walltime=08:00:00; memory_args=(--mem=64G) ;;
      4) walltime=05:00:00; memory_args=(--mem=128G) ;;
    esac
    variant="gh200_$gpus"
    label="cld-bench-${gpus}gpu"
    if [[ $selected_backbone == attention ]]; then
      variant="attention_$variant"
      label="cld-bench-attention-${gpus}gpu"
    fi
    cmd=(sbatch --parsable --account="$ARRHENIUS_GPU_ACCOUNT" --gpus="$gpus"
         --cpus-per-task="$((8 * gpus))" "${memory_args[@]}" --time="$walltime"
         --job-name="$label" --output="$ARRHENIUS_WORK_DIR/$label-%j.log"
         scripts/arrhenius/train_cld.sbatch --variant "$variant")
    if "$submit"; then
      "${cmd[@]}"
    else
      printf '%q ' "${cmd[@]}"
      printf '\n'
    fi
  done
done
