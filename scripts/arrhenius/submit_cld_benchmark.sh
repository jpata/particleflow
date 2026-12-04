#!/bin/bash
# Run from the repository root. Dry-run by default.
set -euo pipefail

case "${1:---dry-run}" in
  --dry-run) submit=false ;;
  --submit) submit=true ;;
  *) echo "Usage: $0 [--dry-run|--submit]" >&2; exit 2 ;;
esac
: "${ARRHENIUS_GPU_ACCOUNT:?Set the Slurm GPU account}"
: "${ARRHENIUS_WORK_DIR:?Set the project storage directory}"
export ARRHENIUS_WORK_DIR
export MLPF_CLD_DATA_DIR="${MLPF_CLD_DATA_DIR:-$ARRHENIUS_WORK_DIR/tfds}"
export ARRHENIUS_SCENARIO=configs/training/scenarios/cld_arrhenius_equal_events.yaml

if "$submit"; then
  python3 - "$MLPF_CLD_DATA_DIR" <<'PYTHON'
import json
from pathlib import Path
import sys

for suffix in ("ttbar", "qq", "ww_fullhad"):
    name = f"cld_edm_{suffix}_full"
    data = Path(sys.argv[1]) / name / "1" / "1.0.0"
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

for gpus in 1 2 4; do
  memory_args=()
  case "$gpus" in
    2) memory_args=(--mem=64G) ;;
    4) memory_args=(--mem=128G) ;;
  esac
  cmd=(sbatch --parsable --account="$ARRHENIUS_GPU_ACCOUNT" --gpus="$gpus"
       --cpus-per-task="$((8 * gpus))" "${memory_args[@]}" --time=06:00:00
       --job-name="cld-bench-${gpus}gpu" --output="$ARRHENIUS_WORK_DIR/cld-bench-${gpus}gpu-%j.log"
       scripts/arrhenius/train_cld.sbatch --variant "gh200_$gpus")
  if "$submit"; then
    "${cmd[@]}"
  else
    printf '%q ' "${cmd[@]}"
    printf '\n'
  fi
done
