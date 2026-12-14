#!/bin/bash
#SBATCH --job-name=colliderml_convert
#SBATCH --partition=gen
#SBATCH -C icelake
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --cpus-per-task=1
#SBATCH --time=16:00:00
#SBATCH --output=logs_slurm/colliderml_convert_%j.out
#SBATCH --error=logs_slurm/colliderml_convert_%j.err
#SBATCH --export=NONE

# Convert a shard range on one node, one rank per shard (ntasks split the range evenly).
# Any rank failing nixes the whole submission; resume-with-skip keeps already-written
# shards, so a rerun picks up only the lost ones.
#
# Usage:
#   sbatch scripts/flatiron/colliderml_convert.sh                # full 1000 shards, ttbar_pu0
#   sbatch scripts/flatiron/colliderml_convert.sh 0 1000 pu200   # full range, ttbar_pu200
#   sbatch --ntasks=64 scripts/flatiron/colliderml_convert.sh 0 64  # single-node test
#   sbatch scripts/flatiron/colliderml_convert.sh 0 64 pu0 /path/outdir  # custom output dir
#
#   sbatch scripts/flatiron/colliderml_convert.sh 0 1000 zee_pu200   # any Release-1 sample
#   sbatch scripts/flatiron/colliderml_convert.sh 0 1000 pu200 /path/outdir majority_energy any
#                                                                # target assignment + merge policy
#
# Third arg is the sample, <process>_<pileup> (a bare pu0/pu200 means ttbar_<pileup>; default
# pu0); output goes to the policy-specific Parquet directory unless a 4th arg overrides it.
# Shards are paired across the four tables by file name; a shard missing from any table is
# skipped (dihiggs_pu200 had only 295 tracker_hits shards before HF revision f8ae2aea).
# The per-rank shard arithmetic uses SLURM_NTASKS, so override --ntasks to taste.
# pu200 events are memory-heavy (~10-20 GB/rank); if the node OOMs, give ranks a larger
# memory slice, e.g. --ntasks=32 --cpus-per-task=2.
# Walltime: the full 1000-shard ttbar_pu200 CLUE run takes ~10 h on 64 ranks (job 7210413;
# pu0 ~1.5 h), hence 16 h.
#

set -euo pipefail

S0="${1:-0}"
S1="${2:-1000}"
SAMPLE="${3:-pu0}"
# a bare pileup label is the ttbar sample (the original usage); otherwise <process>_<pileup>
case "${SAMPLE}" in
  pu0|pu200) SAMPLE="ttbar_${SAMPLE}" ;;
esac
PU="${SAMPLE##*_}"
# Optional 4th positional arg: output dir override. Note the job runs with --export=NONE, so
# COLLIDERML_OUT_DIR below never survives sbatch — it only helps direct/local runs.
OUTDIR_ARG="${4:-}"
# Optional 5th/6th positional args: the converter's --assignment and --merge-policy (defaults
# majority_deposit / same_origin, the targets of colliderml_*_pf >= 1.6.0; majority_energy / any
# gives the targets up to 1.5.0). Outputs record them in their metadata and resume reconverts a
# file written with other settings in place, so give another setting its own output dir, and move
# older outputs aside first if they should be kept.
ASSIGNMENT="${5:-majority_deposit}"
MERGE_POLICY="${6:-same_origin}"
case "${ASSIGNMENT}" in
    majority_energy|majority_deposit|greedy) ;;
    *) echo "ERROR: unknown target assignment: ${ASSIGNMENT}" >&2; exit 2 ;;
esac
case "${MERGE_POLICY}" in
    any|same_origin) ;;
    *) echo "ERROR: unknown merge policy: ${MERGE_POLICY}" >&2; exit 2 ;;
esac
PARQUET_PRODUCTION="clue_${ASSIGNMENT}_${MERGE_POLICY}"
if [ "${ASSIGNMENT}:${MERGE_POLICY}" = majority_energy:any ]; then
    PARQUET_PRODUCTION=clue
fi

if [ -z "${SLURM_NTASKS:-}" ]; then
  echo "expected to run under sbatch --ntasks" >&2
  exit 2
fi
RANGE=$(( S1 - S0 ))
N="$SLURM_NTASKS"
PER_RANK=$(( RANGE / N ))
EXTRA=$(( RANGE % N ))
if [ "$PER_RANK" -eq 0 ]; then
  echo "shard range [${S0}, ${S1}) has ${RANGE} shards, fewer than n_tasks=${N}; lower --ntasks" >&2
  exit 2
fi
echo "host $(hostname) sample=${SAMPLE} shards [${S0}, ${S1}); assignment=${ASSIGNMENT} merge_policy=${MERGE_POLICY}; ranks=${N}; ${EXTRA} rank(s) get ${PER_RANK}+1 shards, the rest ${PER_RANK}"

# allocation summary, printed before srun so it lands in the job log
for ((r=0; r<N; r++)); do
  RSTART=$(( S0 + r*PER_RANK + (r < EXTRA ? r : EXTRA) ))
  RLEN=$(( PER_RANK + (r < EXTRA ? 1 : 0) ))
  echo "  rank ${r}: shards [${RSTART}, $(( RSTART + RLEN )))"
done

PYTHON=/mnt/home/ewulff/repositories/particleflow/.venv/bin/python
export PYTHONPATH="/mnt/home/ewulff/repositories/particleflow"
export KERAS_BACKEND=torch

SOURCE_DIR="/mnt/ceph/users/ewulff/data/colliderml/CERN__ColliderML-Release-1"
# COLLIDERML_OUT_DIR overrides the output root (default: the policy-specific CLUE dir);
# the optional 4th positional arg wins over it.
OUT_DIR="${OUTDIR_ARG:-${COLLIDERML_OUT_DIR:-/mnt/ceph/users/ewulff/data/colliderml/mlpf_parquet/${PARQUET_PRODUCTION}/${SAMPLE}}}"
mkdir -p "${OUT_DIR}"
LOGDIR="/mnt/home/ewulff/repositories/particleflow/logs_slurm"
mkdir -p "$LOGDIR"

# Clustering: CLUE with the per-pileup preset of clue.CLUE_PRESETS (pu0 = the CLUE defaults,
# pu200 = the 2026-10-08 "middle setting"); see colliderml_convert_array.sh for the full comment.
case "${PU}" in
  pu0|pu200) CLUE_PRESET="${PU}" ;;
  *) echo "no CLUE preset for pileup label '${PU}' of sample ${SAMPLE} (known: pu0, pu200)" >&2; exit 2 ;;
esac

# rank r starts after r*PER_RANK shards plus the extra shards handed to ranks < r
# --export=NONE leaves PATH unset in the job environment, so srun cannot resolve `bash`;
# use the absolute path (the batch script itself runs via its shebang and is unaffected).
srun --kill-on-bad-exit=1 /bin/bash -c "
  RANK=\$SLURM_PROCID
  START=\$(( $S0 + RANK * $PER_RANK + (RANK < $EXTRA ? RANK : $EXTRA) ))
  LEN=\$(( $PER_RANK + (RANK < $EXTRA ? 1 : 0) ))
  END=\$(( START + LEN ))
  $PYTHON -m mlpf.data.colliderml.postprocessing \
    --input '$SOURCE_DIR' \
    --sample '$SAMPLE' \
    --outpath '$OUT_DIR' \
    --shards \"\$START:\$END\" \
    --algorithm clue \
    --clue-preset $CLUE_PRESET \
    --assignment $ASSIGNMENT \
    --merge-policy $MERGE_POLICY \
    > \"${LOGDIR}/colliderml_convert.${SLURM_JOB_ID}.rank\${RANK}.out\"
"
echo "done"
