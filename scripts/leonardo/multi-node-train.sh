#!/bin/bash
# Multi-node DDP training of MLPF (pyg-colliderml-pu200-v1) on ColliderML ttbar PU200 1.2.0 on CINECA Leonardo Booster.
#
# One torchrun per node (srun --ntasks-per-node=1) spawns one process per GPU (4x A100 64GB per node);
# the ranks rendezvous over c10d on the first node of the allocation and talk NCCL over InfiniBand.
#
# Submit from the repository root:
#   sbatch scripts/leonardo/multi-node-train.sh                                # 2 nodes x 4 GPUs, debug QOS
#   sbatch --nodes=4 scripts/leonardo/multi-node-train.sh --num_steps 2000     # extra args go to `pipeline.py train`
#   sbatch --qos=normal --time=08:00:00 --nodes=8 scripts/leonardo/multi-node-train.sh
#
# Outputs: logs_slurm/log_<job-name>_<jobid>.{out,err}; the experiment (checkpoints, train.log, train.log.<rank>)
# in $EXPERIMENTS_DIR/<model>_<jobid>.

#SBATCH --job-name=mlpf_multinode
#SBATCH --account=<ACCOUNT NAME>
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time=00:30:00
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:4
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --output=logs_slurm/log_%x_%j.out
#SBATCH --error=logs_slurm/log_%x_%j.err

set -euo pipefail

echo "################ Job submission script ################"
cat "$0"
echo "########################################################"

module --force purge
module load python/3.11.7 cuda

GPUS_PER_NODE=4
MODEL=${MODEL:-pyg-colliderml-pu200-v1}
PYTHON=${PYTHON:-$PWD/envs/ort-gpu/.venv/bin/python}
EXPERIMENTS_DIR=${EXPERIMENTS_DIR:-$SCRATCH/mlpf_experiments}
EXPERIMENT_DIR=$EXPERIMENTS_DIR/${MODEL}_${SLURM_JOB_ID}

DATA_DIR=${DATA_DIR:-$FAST}
mkdir -p "$EXPERIMENT_DIR"

DATA_VERSION=${DATA_VERSION:-1.2.0}
SAMPLE=colliderml_ttbar_pu200_pf

# Rendezvous on the first node of the allocation
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=29500

export PYTHONPATH=$PWD
export OMP_NUM_THREADS=1
export SRUN_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK  # srun does not inherit --cpus-per-task from sbatch
export TF_CPP_MIN_LOG_LEVEL=2                   # tensorflow_datasets is only used to read array_records
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}

echo "nodes=$SLURM_JOB_NODELIST nnodes=$SLURM_NNODES world_size=$((SLURM_NNODES * GPUS_PER_NODE)) master=$MASTER_ADDR:$MASTER_PORT"
echo "experiment dir: $EXPERIMENT_DIR"

srun --kill-on-bad-exit=1 "$PYTHON" -m torch.distributed.run \
    --nnodes="$SLURM_NNODES" \
    --nproc-per-node="$GPUS_PER_NODE" \
    --rdzv-id="$SLURM_JOB_ID" \
    --rdzv-backend=c10d \
    --rdzv-endpoint="$MASTER_ADDR:$MASTER_PORT" \
    mlpf/pipeline.py \
        --spec-file particleflow_spec.yaml \
        --model-name "$MODEL" \
        --production-name colliderml \
        --data-dir "$DATA_DIR" \
        --experiment-dir "$EXPERIMENT_DIR" \
        train \
        --gpus "$GPUS_PER_NODE" \
        --num_workers 6 \
        --num_steps 1000 \
        --val_freq 500 \
        --checkpoint_freq 500 \
        --nvalid 200 \
        --ntest 200 \
        --train_dataset.colliderml.physical.samples.$SAMPLE.version "$DATA_VERSION" \
        --valid_dataset.colliderml.physical.samples.$SAMPLE.version "$DATA_VERSION" \
        --test_dataset.$SAMPLE.version "$DATA_VERSION" \
        "$@"
