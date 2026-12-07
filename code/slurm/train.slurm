#!/bin/bash
#SBATCH -J var_train
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 10
#SBATCH --gres=gpu:1
#SBATCH -o /arf/scratch/buyar/var_action_recognition/logs/train_%x_%j.out
# usage: sbatch -p <part> -t <time> -J <name> train.slurm <exp> <dataset> <encoders> [extra args]
P=/arf/scratch/buyar/var_action_recognition
source /arf/sw/comp/python/miniconda3/etc/profile.d/conda.sh; conda activate $P/env
export PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
cd $P/code; export CODE_COMMIT=$(git rev-parse --short HEAD); echo "commit $CODE_COMMIT node $(hostname)"
python train.py --exp $1 --dataset $2 --encoders $3 "${@:4}"
