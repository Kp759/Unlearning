#!/bin/bash
#SBATCH --job-name=ark_both
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=00:15:00
# Arguments: work directory with arkansas_both.py, fig9-rows.json path, optional --gaussian.
set -eo pipefail
work="${1:?supply capture directory}"
rows="${2:?supply Figure 9 manifest}"
cd "$SLURM_SUBMIT_DIR"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/scripts:$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
# Inherit the active environment, or set ENV_DIR to an environment prefix.
python_bin="${ENV_DIR:+$ENV_DIR/bin/}python3"
"$python_bin" -u "$work/arkansas_both.py" "$rows" "$work" "${@:3}"
