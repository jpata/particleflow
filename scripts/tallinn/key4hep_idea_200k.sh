#!/usr/bin/env bash
#SBATCH --account=hepusers
#SBATCH --partition=main
#SBATCH --time=2-00:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --job-name=idea-tfds-200k
#SBATCH --output=logs_slurm/key4hep_tfds_driver_%j.log

set -euo pipefail
sample=${1:?Usage: key4hep_idea_200k.sh SAMPLE [--dry-run|--canary] [--jobs N] [--wave-seeds N]}
shift
case "$sample" in
    ttbar|ww_fullhad|qq|z_qq|z_tautau) ;;
    *) printf 'Unknown IDEA sample: %s\n' "$sample" >&2; exit 2 ;;
esac
for opt in "$@"; do
    case "$opt" in
        --dry-run|--canary|--jobs|--jobs=*|--wave-seeds|--wave-seeds=*|--chunk-runtime|--chunk-runtime=*|--no-slurm-arrays) ;;
        --*) printf 'Unsupported IDEA 200k preset option: %s\n' "$opt" >&2; exit 2 ;;
    esac
done

# Slurm runs a spooled copy of this script. Use the submission directory then.
cd "${SLURM_SUBMIT_DIR:-$(dirname "${BASH_SOURCE[0]}")/../..}"
storage_root=$(PYTHONDONTWRITEBYTECODE=1 .pixi/envs/default/bin/python - <<'PY'
from pathlib import Path
from mlpf.utils import load_spec, resolve_path

spec = load_spec(Path("particleflow_spec.yaml"))
print(resolve_path(spec["project"]["paths"]["storage_root"], spec))
PY
)
work_root="$storage_root/.key4hep_tfds/parallel-idea-200k-independent/$sample"
exec bash scripts/tallinn/key4hep_tfds_driver.sh idea "$sample" --events 200000 \
    --jobs 20 --freeze-waves --seeds-per-job 2 --chunk-runtime 480 --work-root "$work_root" "$@"
