#!/bin/bash -l
# les100m · A1 微调臂训练(主线 p4_27to1_reg 权重初始化,lr 5e-5)
#SBATCH -J les100m_a1tr
#SBATCH -p main
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 1-00:00:00
#SBATCH -o /data/users/tangziqing/sbr/sidequest_les100m/logs/a1_train.out

export DL_PIN_MEMORY=0
export TORCH_SHM_FILE_SYSTEM=1
export OMP_NUM_THREADS=8
cd /data/users/tangziqing/sbr
module load python/ml-2026.10
mkdir -p sidequest_les100m/logs
python sidequest_les100m/scripts/70_train_arm.py \
    --config_path sidequest_les100m/configs/config_les100m_a1_finetune.yml \
    --tag a1_finetune --device cuda:0 \
    --init_from data/DL_result/ExperimentSchrodingerBridgeWindCanvas/config_wind_canvas_p4_27to1_reg/checkpoint.pth
