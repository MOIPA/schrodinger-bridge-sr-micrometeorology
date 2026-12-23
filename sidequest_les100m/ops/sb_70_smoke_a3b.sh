#!/bin/bash -l
# les100m · A3b 冒烟:温度路径自检(2 帧 × N=4 × α=2.0,valid 切分)
#   验证:--temp 代码路径、首 batch temp=1.0 与主线 sample() 逐位一致自检、
#   全指标链路;产物单独目录,用后即删(A3 报告工程发现 #2 同纪律)
#SBATCH -J les100m_a3bsmk
#SBATCH -p main
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 00:30:00
#SBATCH -o /data/users/tangziqing/sbr/sidequest_les100m/logs/a3b_smoke.out

export DL_PIN_MEMORY=0
export TORCH_SHM_FILE_SYSTEM=1
export OMP_NUM_THREADS=8
cd /data/users/tangziqing/sbr
module load python/ml-2026.10
mkdir -p sidequest_les100m/logs sidequest_les100m/results/smoke

python sidequest_les100m/scripts/75_ensemble_eval_edm.py \
    --config_path sidequest_les100m/ckpt/a3_edm/config_resolved.yml \
    --checkpoint sidequest_les100m/ckpt/a3_edm/checkpoint.pth \
    --split valid --tag a3b_smoke --temp 2.0 --n_ensemble 4 \
    --limit_frames 2 --out_dir sidequest_les100m/results/smoke \
    --device cuda:0
