#!/usr/bin/env bash
#SBATCH --job-name=treesample
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --mem-per-cpu=8G
#SBATCH --time=01:00:00
#SBATCH --output=slurm/logs/%x-%j.out 
#SBATCH --gres=gpumem:23G


module load stack/2024-06
module load stack/2024-06 python
module load cuda

source .venv/bin/activate

mkdir -p "$SCRATCH/huggingface"
export HF_HOME=$SCRATCH/huggingface

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# Print cache location for debugging
echo "Hugging Face cache: $HF_HOME"

echo "Current directory: $PWD"

/usr/bin/time -v python scripts/01_sample.py backend=vllm "$@"
#python scripts/02_parse.py "$@"
