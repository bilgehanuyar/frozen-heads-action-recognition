#!/bin/bash
#SBATCH -J var_train_cpu
#SBATCH -p orfoz
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 112
#SBATCH -t 1-00:00:00
#SBATCH -o /arf/scratch/buyar/var_action_recognition/logs/train_cpu_%j.out
# Runs several (dataset, encoder) head-training jobs in parallel on one CPU node (GPU queue congested).
P=/arf/scratch/buyar/var_action_recognition
source /arf/sw/comp/python/miniconda3/etc/profile.d/conda.sh; conda activate $P/env
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=14 MKL_NUM_THREADS=14
cd $P/code; export CODE_COMMIT=$(git rev-parse --short HEAD); echo "commit $CODE_COMMIT node $(hostname)"
for combo in "ucf101 vjepa2_vitl split1,split2,split3" "ucf101 dinov3_vits16 split1,split2,split3" \
             "hmdb51 vjepa2_vitl split1,split2,split3" "hmdb51 dinov3_vits16 split1,split2,split3" \
             "ssv2t effnet_b3 split1" "ssv2t siglip2_b16 split1" "ssv2t vjepa2_vitl split1" "ssv2t dinov3_vits16 split1"; do
  set -- $combo
  python train.py --exp v1 --dataset $1 --encoders $2 --splits $3 --device cpu --threads 14 > $P/logs/train_cpu_${1}_${2}.log 2>&1 &
done
wait
echo ALL_DONE
