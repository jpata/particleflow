#!/bin/bash -l
#SBATCH --account=project_465001293
#SBATCH --partition=small
#SBATCH --time=3-00:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --job-name=key4hep-tfds-driver
#SBATCH --output=logs_slurm/key4hep_tfds_driver_%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
checkout=$PWD
environment=${KEY4HEP_DRIVER_ENV:-$checkout/lumi-gen/.runs/direct-driver-venv}
module load cray-python/3.11.7
cd "${KEY4HEP_DIRECT_SOURCE:-$checkout}"
export PATH="$environment/bin:$PATH"
export PYTHONPATH="$PWD"
export PYTHONDONTWRITEBYTECODE=1
exec "$environment/bin/python" -u -m mlpf.snakemake.key4hep_tfds --lumi --snakemake "$environment/bin/snakemake" "$@"
