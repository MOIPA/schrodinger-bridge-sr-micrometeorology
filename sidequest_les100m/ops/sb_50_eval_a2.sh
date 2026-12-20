#!/bin/bash -l
# les100m · A2 小 UNet 评估(150 测试帧)
#SBATCH -J les100m_a2ev
#SBATCH -p main
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 04:00:00
#SBATCH -o /data/users/tangziqing/sbr/sidequest_les100m/logs/a2_eval.out

export DL_PIN_MEMORY=0
export TORCH_SHM_FILE_SYSTEM=1
export OMP_NUM_THREADS=8
cd /data/users/tangziqing/sbr
module load python/ml-2026.10
python sidequest_les100m/scripts/71_eval_arm.py \
    --config_path sidequest_les100m/configs/config_les100m_a2_unet_small.yml \
    --arm model --checkpoint sidequest_les100m/ckpt/a2_unet_small/checkpoint.pth \
    --tag a2 --split test --device cuda:0
