#!/usr/bin/env bash
# P0 补计算·服务器总编排(2026-12-28 审稿)。一次 sbatch 串行做完:
#   1) p03b 逐点概率统计(EDM + 3 个 SI 臂,GPU 重放 16 成员)
#   2) p3_arch_reg 的 s3/s4/s5 三个新 seed 训练 + 84 评估(reg 模式)
#   3) p0_cv_sigma_quantify(CPU,四折 σ 泄漏量化)
#   4) p04 seed bootstrap 在本地重跑(需要把 5 个 seed 的 perhour.npz
#      拉回本地 results/phase3_arch/ —— 由 fetch_p0_results.sh 负责)
#
# 单作业串行理由同 run_t34.sh:单卡机,严格一次一块卡。
# 已训完(日志有 Train end)自动跳过;有 ckpt 自动续训 —— 可重复执行。
#
# 服务器上执行(仓库根目录):
#   sbatch --parsable ops/slurm/run_p0_all.sh          # 提交
#   tail -f logs/p0_recompute.out                      # 盯日志
# 本地取回:
#   bash docs/论文/投稿审计/补算_20261228/scripts/fetch_p0_results.sh
set -uo pipefail
#SBATCH -J p0_recompute
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 1439
#SBATCH -o logs/p0_recompute.out
cd "$(dirname "$0")/../.." || exit 1
REPO="$PWD"
. ops/slurm/slurm_common.sh 2>/dev/null || true
module load python/ml-2026.10
P0="docs/论文/投稿审计/补算_20261228"
OUT="$P0/out"
mkdir -p "$OUT" logs

echo "=== P0 服务器侧开始 $(date '+%F %T') ==="

# ---------- 1) 逐点概率统计(GPU) ----------
run_p03b() {
    local mode="$1" tag="$2" edm="$3"
    local dst="$OUT/p03b_pointwise_${tag}.json"
    if [ -s "$dst" ]; then echo "[跳过] $dst 已存在"; return 0; fi
    echo "--- p03b $mode $tag ---"
    python "$P0/scripts/p03b_pointwise_stats.py" --mode "$mode" \
        --tags "$tag" ${edm:+--edm_tags "$edm"} --n_ensemble 16 \
        --out_dir "$OUT" --device cuda:0 --n_boot 2000 \
        2>&1 | tail -6 || echo "[失败] p03b $tag(继续下一项)"
}
run_p03b two_step p3_arch_edm p3_arch_edm
run_p03b si     p3_arch_swin   ""
run_p03b si     p2_l1r2_lr2e4  ""
run_p03b si     p3_arch_unet_small ""

# ---------- 2) 三个新 seed(s3/s4/s5)训练 + 84 评估(修复后代码) ----------
# 12-23 勘误(agl_eval_common.split_denorm_y0)后,84 评估的 acc_y0 原生
# 就是修正口径;s3-s5 的新评估直接可信。
P3_CFG=configs/深圳/phase3_arch
TRAINER=scripts/train_regression_model.py
for tag in p3_arch_reg_s3 p3_arch_reg_s4 p3_arch_reg_s5; do
    cfg="$P3_CFG/config_wind_canvas_${tag}.yml"
    if [ ! -f "$cfg" ]; then echo "[失败] 缺配置 $cfg"; continue; fi
    if grep -qa "Train end" "logs/${tag}.out" 2>/dev/null; then
        echo "[跳过] $tag 已训完"
    else
        echo "--- 训练 $tag($(grep -m1 'seed:' "$cfg" | tr -d ' '))---"
        python "$TRAINER" --experiment_name "$tag" --config "$cfg" \
            2>&1 | tail -4 || { echo "[失败] 训练 $tag"; continue; }
    fi
    sum="results/phase3_arch/${tag}_summary.json"
    if [ ! -s "$sum" ]; then
        echo "--- 评估 $tag ---"
        python scripts/outline/84_ensemble_eval.py --mode reg --tags "$tag" \
            --cfg_root configs/深圳 --out_dir results/phase3_arch \
            --device cuda:0 --n_ensemble 16 2>&1 | tail -4 \
            || echo "[失败] 评估 $tag"
    else
        echo "[跳过] $sum 已存在"
    fi
done

# ---------- 2b) s2 的 y0 修复口径重评(输出到 y0fix 副本目录,不覆盖旧 npz) ----------
# s2 的旧 npz(quirk acc_y0)不能换算成 fixed(勘误 §1);重评一次(~10 min)
# 即得修正 acc_y0。模型读数路径不受勘误影响,重评后主指标应与 0.8215 一致。
mkdir -p results/phase3_arch_y0fix
if [ -s results/phase3_arch_y0fix/p3_arch_reg_s2_perhour.npz ]; then
    echo "[跳过] s2 修复口径重评已有"
else
    echo "--- 重评 p3_arch_reg_s2(修复口径,写 y0fix 副本)---"
    python scripts/outline/84_ensemble_eval.py --mode reg \
        --tags p3_arch_reg_s2 --cfg_root configs/深圳 \
        --out_dir results/phase3_arch_y0fix --device cuda:0 \
        --n_ensemble 16 2>&1 | tail -4 || echo "[失败] s2 重评"
fi
# seed0 的 y0fix 副本由 111 勘误探针生成(results/phase3_arch_y0fix/
# p3_arch_reg_perhour.npz);不存在则同样重评一份
if [ ! -s results/phase3_arch_y0fix/p3_arch_reg_perhour.npz ]; then
    echo "--- 补 seed0 y0fix 副本(重评)---"
    python scripts/outline/84_ensemble_eval.py --mode reg \
        --tags p3_arch_reg --cfg_root configs/深圳 \
        --out_dir results/phase3_arch_y0fix --device cuda:0 \
        --n_ensemble 16 2>&1 | tail -4 || echo "[失败] seed0 y0fix"
fi

# ---------- 3) 四折 CV σ 泄漏量化(CPU) ----------
if [ -s "$OUT/p0_cv_sigma_quantify.json" ]; then
    echo "[跳过] CV σ 量化已有"
else
    echo "--- p0_cv_sigma_quantify ---"
    python "$P0/scripts/p0_cv_sigma_quantify.py" --out_dir "$OUT" \
        2>&1 | tail -12 || echo "[失败] CV σ 量化"
fi

echo "=== P0 服务器侧结束 $(date '+%F %T') ==="
echo "回本地后: bash $P0/scripts/fetch_p0_results.sh && python $P0/scripts/p04_seed_bootstrap.py"
