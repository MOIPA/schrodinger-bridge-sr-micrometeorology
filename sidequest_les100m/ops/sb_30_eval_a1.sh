#!/bin/bash -l
# les100m · A1 微调臂评估(150 测试帧,全画布 253×253)
#SBATCH -J les100m_a1ev
#SBATCH -p main
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 04:00:00
#SBATCH -o /data/users/tangziqing/sbr/sidequest_les100m/logs/a1_eval.out

export DL_PIN_MEMORY=0
export TORCH_SHM_FILE_SYSTEM=1
export OMP_NUM_THREADS=8
cd /data/users/tangziqing/sbr
module load python/ml-2026.10
python sidequest_les100m/scripts/71_eval_arm.py \
    --config_path sidequest_les100m/configs/config_les100m_a1_finetune.yml \
    --arm model --checkpoint sidequest_les100m/ckpt/a1_finetune/checkpoint.pth \
    --tag a1 --split test --device cuda:0
