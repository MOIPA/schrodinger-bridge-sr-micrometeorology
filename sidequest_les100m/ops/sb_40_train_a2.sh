#!/bin/bash -l
# les100m · A2 从头训小 UNet(inner 16,~5M 参数,lr 2e-4)
#SBATCH -J les100m_a2tr
#SBATCH -p main
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 1-00:00:00
#SBATCH -o /data/users/tangziqing/sbr/sidequest_les100m/logs/a2_train.out

export DL_PIN_MEMORY=0
export TORCH_SHM_FILE_SYSTEM=1
export OMP_NUM_THREADS=8
cd /data/users/tangziqing/sbr
module load python/ml-2026.10
mkdir -p sidequest_les100m/logs
python sidequest_les100m/scripts/70_train_arm.py \
    --config_path sidequest_les100m/configs/config_les100m_a2_unet_small.yml \
    --tag a2_unet_small --device cuda:0
