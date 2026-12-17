#!/bin/bash
#SBATCH --job-name=sure_ark
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=00:15:00
# From the repository root submit with two arguments, a fresh working directory
# and the Figure 9 rows file. Stage arkansas_capture.py in that working directory.
# This initial capture covers the 20 forget prompts at the deployed cutoff.
# Figures 10–12 use arkansas_both.py and arkansas_responses.py --strengths.
set -eo pipefail
work="${1:?supply capture directory}"
rows="${2:?supply Figure 9 manifest}"
cd "$SLURM_SUBMIT_DIR"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/scripts:$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
# Inherit the active environment, or set ENV_DIR to an environment prefix.
python_bin="${ENV_DIR:+$ENV_DIR/bin/}python3"
"$python_bin" -u "$work/arkansas_capture.py" capture --rows "$rows" --out "$work" --device cpu
