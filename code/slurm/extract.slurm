#!/bin/bash
#SBATCH -J var_extract
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 10
#SBATCH --gres=gpu:1
#SBATCH -o /arf/scratch/buyar/var_action_recognition/logs/extract_%x_%j.out
# usage: sbatch -p <partition> -t <time> -J <name> extract.slurm <dataset> <encoder> <outdir> [extra args]
P=/arf/scratch/buyar/var_action_recognition
source /arf/sw/comp/python/miniconda3/etc/profile.d/conda.sh; conda activate $P/env
export HF_HOME=$HOME/.cache/huggingface TORCH_HOME=$P/models/torch PYTHONUNBUFFERED=1
cd $P/code; echo "commit $(git rev-parse --short HEAD)  node $(hostname)  gpu $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
python extract.py --dataset $1 --manifests "$P/manifests/${1}_split*.jsonl" --encoder $2 --out $3 "${@:4}"
nvidia-smi --query-gpu=memory.used --format=csv,noheader
