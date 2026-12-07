#!/bin/bash
#SBATCH -J var_orfoz
#SBATCH -p orfoz
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 56
#SBATCH -t 1-00:00:00
#SBATCH -o /arf/scratch/buyar/var_action_recognition/logs/train_orfoz_%x_%j.out
# usage: sbatch -J <name> train_orfoz.slurm <exp> <epochs> "<ds>:<enc>:<splits>:<heads|all>" x4  (4 parallel runs x 14 threads)
P=/arf/scratch/buyar/var_action_recognition
source /arf/sw/comp/python/miniconda3/etc/profile.d/conda.sh; conda activate $P/env
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=14 MKL_NUM_THREADS=14
cd $P/code; export CODE_COMMIT=$(git rev-parse --short HEAD); echo "commit $CODE_COMMIT node $(hostname)"
EXP=$1; EP=$2; shift 2
for c in "$@"; do
  IFS=: read ds enc sp hd <<< "$c"
  H=""; [ "$hd" != all ] && H="--heads $hd"
  python train.py --exp $EXP --dataset $ds --encoders $enc --splits $sp --epochs $EP --device cpu --threads 14 $H > $P/logs/${EXP}_${ds}_${enc}_${hd//,/+}.log 2>&1 &
done
wait; echo ALL_DONE
