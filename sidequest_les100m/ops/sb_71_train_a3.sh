#!/bin/bash -l
# les100m · A3 生成式臂训练:A1 骨干(冻结)+ 残差 EDM 订正头(lesmyj 126 帧训练切分)
#SBATCH -J les100m_a3tr
#SBATCH -p main
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 1-00:00:00
#SBATCH -o /data/users/tangziqing/sbr/sidequest_les100m/logs/a3_train.out

export DL_PIN_MEMORY=0
export TORCH_SHM_FILE_SYSTEM=1
export OMP_NUM_THREADS=8
cd /data/users/tangziqing/sbr
module load python/ml-2026.10

python sidequest_les100m/scripts/74_train_edm.py \
    --config_path sidequest_les100m/configs/config_les100m_a3_edm.yml \
    --tag a3_edm --device cuda:0
