#!/bin/bash -l
# les100m · A0 y0 基线评估(全部 150 测试帧,CPU 作业,可与 A1 训练并行)
#SBATCH -J les100m_y0
#SBATCH -p main
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 04:00:00
#SBATCH -o /data/users/tangziqing/sbr/sidequest_les100m/logs/y0_eval.out

export DL_PIN_MEMORY=0
export TORCH_SHM_FILE_SYSTEM=1
export OMP_NUM_THREADS=8
cd /data/users/tangziqing/sbr
module load python/ml-2026.10
mkdir -p sidequest_les100m/logs
python sidequest_les100m/scripts/71_eval_arm.py \
    --config_path sidequest_les100m/configs/config_les100m_a1_finetune.yml \
    --arm y0 --tag y0 --split test --device cpu
