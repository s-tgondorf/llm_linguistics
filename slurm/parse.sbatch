#!/usr/bin/env bash
#SBATCH --job-name=treesample
#SBATCH --cpus-per-task=11
#SBATCH --mem-per-cpu=4G
#SBATCH --time=01:00:00
#SBATCH --array=0-10
#SBATCH --output=slurm/logs/%x-%j_%a.out 

set -euo pipefail

module load stack/2024-06
module load stack/2024-06 python
#module load cuda

cd "${SLURM_SUBMIT_DIR:?Submit this job from the project directory}"
source .venv/bin/activate

: "${SCRATCH:?Set SCRATCH before submitting the parse job}"
mkdir -p "$SCRATCH/huggingface"
export HF_HOME="$SCRATCH/huggingface"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# Print cache location for debugging
echo "Hugging Face cache: $HF_HOME"

echo "Current directory: $PWD"

/usr/bin/time -v python scripts/02_parse.py --config configs/config_cluster.yaml "$@"
