#!/bin/bash -l
# les100m · A3b test 单次(α* = 预登记 §3 选择;只跑一次)+ 76 号 bootstrap 原协议。
#   只在 sb_73 守门通过(afterok)后运行;α* 从 a3b_temp_sweep.json 机械读取,
#   无人为介入(预登记 §5:test 只跑一次 α*)。
#SBATCH -J les100m_a3bte
#SBATCH -p main
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -o /data/users/tangziqing/sbr/sidequest_les100m/logs/a3b_test.out

export DL_PIN_MEMORY=0
export TORCH_SHM_FILE_SYSTEM=1
export OMP_NUM_THREADS=8
cd /data/users/tangziqing/sbr
module load python/ml-2026.10
mkdir -p sidequest_les100m/logs

SWEEP=sidequest_les100m/results/a3b_temp_sweep.json
ALPHA_STAR=$(python -c "import json; d=json.load(open('$SWEEP')); assert d['gate_pass'], 'gate not passed'; print(d['alpha_star'])") || exit 1
echo "A3b test:α* = $ALPHA_STAR(来自 $SWEEP,预登记 §3 选择)"

python sidequest_les100m/scripts/75_ensemble_eval_edm.py \
    --config_path sidequest_les100m/ckpt/a3_edm/config_resolved.yml \
    --checkpoint sidequest_les100m/ckpt/a3_edm/checkpoint.pth \
    --split test --tag a3b --temp $ALPHA_STAR \
    --n_ensemble 16 --device cuda:0 || exit 1

python sidequest_les100m/scripts/76_crps_bootstrap_a3.py \
    --npz sidequest_les100m/results/a3b_perhour.npz \
    --out sidequest_les100m/results/a3b_crps_bootstrap.json
