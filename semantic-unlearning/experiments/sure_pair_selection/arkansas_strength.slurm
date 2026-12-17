#!/bin/bash
#SBATCH --job-name=ark_scale
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:10:00
# Arguments: fresh directory containing arkansas_strength.py and the Gaussian run JSON path.
set -eo pipefail
work="${1:?supply capture directory}"
rows="${2:?supply Gaussian result JSON}"
cd "$SLURM_SUBMIT_DIR"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/scripts:$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
# Inherit the active environment, or set ENV_DIR to an environment prefix.
python_bin="${ENV_DIR:+$ENV_DIR/bin/}python3"
"$python_bin" -u "$work/arkansas_strength.py" "$rows" "$work" "${@:3}"
