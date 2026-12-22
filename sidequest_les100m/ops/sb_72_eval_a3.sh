#!/bin/bash -l
# les100m · A3 集合评估(N=16,测试 150 帧)+ CRPS 配对块 bootstrap(依赖训练完成)
#SBATCH -J les100m_a3ev
#SBATCH -p main
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 08:00:00
#SBATCH -o /data/users/tangziqing/sbr/sidequest_les100m/logs/a3_eval.out

export DL_PIN_MEMORY=0
export TORCH_SHM_FILE_SYSTEM=1
export OMP_NUM_THREADS=8
cd /data/users/tangziqing/sbr
module load python/ml-2026.10

python sidequest_les100m/scripts/75_ensemble_eval_edm.py \
    --config_path sidequest_les100m/ckpt/a3_edm/config_resolved.yml \
    --checkpoint sidequest_les100m/ckpt/a3_edm/checkpoint.pth \
    --tag a3 --n_ensemble 16 --device cuda:0 || exit 1

python sidequest_les100m/scripts/76_crps_bootstrap_a3.py \
    --npz sidequest_les100m/results/a3_perhour.npz \
    --out sidequest_les100m/results/a3_crps_bootstrap.json
