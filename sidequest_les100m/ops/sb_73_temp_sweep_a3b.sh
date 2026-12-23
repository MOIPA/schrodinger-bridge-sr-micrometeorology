#!/bin/bash -l
# les100m · A3b 离散校准:valid 温度扫描(冻结网格 6 个 α,逐 α 一次 75 号评估)
#   + 77 号选择规则/守门(预登记_A3_离散校准.md §2–§4 的机械执行)。
#   守门不过 → 77 号 exit 3 → 本 job 非零退出 → sb_74(afterok 依赖)不被调度。
#SBATCH -J les100m_a3bsw
#SBATCH -p main
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -o /data/users/tangziqing/sbr/sidequest_les100m/logs/a3b_sweep.out

export DL_PIN_MEMORY=0
export TORCH_SHM_FILE_SYSTEM=1
export OMP_NUM_THREADS=8
cd /data/users/tangziqing/sbr
module load python/ml-2026.10
mkdir -p sidequest_les100m/logs sidequest_les100m/results/a3b_valid

CFG=sidequest_les100m/ckpt/a3_edm/config_resolved.yml
CKPT=sidequest_les100m/ckpt/a3_edm/checkpoint.pth

for A in 1.0 1.2 1.4 1.7 2.0 2.4; do
  python sidequest_les100m/scripts/75_ensemble_eval_edm.py \
      --config_path $CFG --checkpoint $CKPT \
      --split valid --tag a3b_t$A --temp $A \
      --n_ensemble 16 --device cuda:0 \
      --out_dir sidequest_les100m/results/a3b_valid || exit 1
done

python sidequest_les100m/scripts/77_temp_select_a3b.py \
    --sweep_dir sidequest_les100m/results/a3b_valid \
    --alphas 1.0 1.2 1.4 1.7 2.0 2.4 \
    --out sidequest_les100m/results/a3b_temp_sweep.json
