#!/bin/bash
#SBATCH -J var_cpu
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 14
#SBATCH -o /arf/scratch/buyar/var_action_recognition/logs/train_cpu1_%x_%j.out
# usage: sbatch -p <part> -t <time> -J <name> train_cpu1.slurm <dataset> <encoder> <splits>
P=/arf/scratch/buyar/var_action_recognition
source /arf/sw/comp/python/miniconda3/etc/profile.d/conda.sh; conda activate $P/env
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=14 MKL_NUM_THREADS=14
cd $P/code; export CODE_COMMIT=$(git rev-parse --short HEAD); echo "commit $CODE_COMMIT node $(hostname)"
python train.py --exp v1 --dataset $1 --encoders $2 --splits $3 --device cpu --threads 14 "${@:4}"
