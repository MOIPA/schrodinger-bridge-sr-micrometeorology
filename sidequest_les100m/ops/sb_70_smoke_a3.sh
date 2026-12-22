#!/bin/bash -l
# les100m · A3(EDM 头)冒烟:训练 2 epoch × 2 step + 评估 2 帧 N=4 + bootstrap
#SBATCH -J les100m_a3smk
#SBATCH -p main
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 01:00:00
#SBATCH -o /data/users/tangziqing/sbr/sidequest_les100m/logs/a3_smoke.out

export DL_PIN_MEMORY=0
export TORCH_SHM_FILE_SYSTEM=1
export OMP_NUM_THREADS=8
cd /data/users/tangziqing/sbr
module load python/ml-2026.10
mkdir -p sidequest_les100m/logs sidequest_les100m/results/smoke

python sidequest_les100m/scripts/74_train_edm.py \
    --config_path sidequest_les100m/configs/config_les100m_a3_edm.yml \
    --tag a3_smoke --device cuda:0 --max_steps 2 --max_epochs 2 || exit 1

python sidequest_les100m/scripts/75_ensemble_eval_edm.py \
    --config_path sidequest_les100m/ckpt/a3_smoke/config_resolved.yml \
    --checkpoint sidequest_les100m/ckpt/a3_smoke/checkpoint.pth \
    --tag a3_smoke --n_ensemble 4 --limit_frames 2 \
    --out_dir sidequest_les100m/results/smoke --device cuda:0 || exit 1

python sidequest_les100m/scripts/76_crps_bootstrap_a3.py \
    --npz sidequest_les100m/results/smoke/a3_smoke_perhour.npz \
    --out sidequest_les100m/results/smoke/a3_smoke_crps_bootstrap.json
