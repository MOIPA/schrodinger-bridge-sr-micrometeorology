#!/usr/bin/env bash
# 阶段 4 补充实验 A:27→1 主臂的 EDM 两步法概率头(生成式接进主线)。
#
# 与阶段 3g(p3_arch_edm,9 km)同构:
#   冻结回归骨干 p4_27to1_reg → EDM 残差校正器 → Heun 采样 N=16 → 集合均值/CRPS/秩直方图
# 与 3g 的唯一差别:粗端是 27 km(主臂),不是 9 km。
#
# 评估走共享 sub_eval 之外的自拼 sbatch,因为 84 的 two_step 需要 --edm_tags 与 --n_ensemble。
#
# 用法:
#   bash ops/slurm/run_edm27to1.sh
#   DRY_RUN=1 bash ops/slurm/run_edm27to1.sh
#   DEP_JOB=123 bash ops/slurm/run_edm27to1.sh
#   TAG=... REG_TAG=... bash ops/slurm/run_edm27to1.sh     # 换臂(例如时间降尺度另配一版)
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
REPO="$PWD"
. ops/slurm/slurm_common.sh

DRY_RUN="${DRY_RUN:-0}"
DEP_JOB="${DEP_JOB:-}"
TAG="${TAG:-p4_27to1_edm}"
REG_TAG="${REG_TAG:-p4_27to1_reg}"
PHASE="${PHASE:-phase4}"
CFG="configs/深圳/${PHASE}/config_wind_canvas_${TAG}.yml"
TRAINER=scripts/train_edm_correction.py
EXP=ExperimentSchrodingerBridgeWindCanvas
REG_CK="data/DL_result/${EXP}/config_wind_canvas_${REG_TAG}/checkpoint.pth"
CKPTDIR="data/DL_result/${EXP}/config_wind_canvas_${TAG}"
OUTDIR="results/${PHASE}"
say() { echo "[edm] $*"; }

[ -f "$CFG" ] || { say "[失败] 缺配置 $CFG"; exit 1; }
[ -f "$REG_CK" ] || { say "[失败] 缺冻结回归网 $REG_CK"; exit 1; }
say "冻结回归网: $REG_CK ($(du -h "$REG_CK" | cut -f1))"

if grep -qa "Train end" "logs/${TAG}.out" 2>/dev/null; then
    say "[跳过] $TAG 已训完"
    jid=""
else
    [ -f "${CKPTDIR}/checkpoint.pth" ] && say "$TAG: 有 ckpt → 续训" || say "$TAG: 无 ckpt → 从零"
    if [ "$DRY_RUN" = "1" ]; then
        say "[DRY] 将提交训练 $CFG 依赖=${DEP_JOB:-无}"
        jid="<新训练>"
    else
        out=$(sub_train "$CFG" "$TAG" "$TRAINER" "$DEP_JOB")
        echo "$out" | sed 's/^/    /'
        jid=$(echo "$out" | sed -n 's/.*Submitted batch job \([0-9]*\).*/\1/p')
        [ -z "$jid" ] && { say "[失败] 没拿到 jobid"; exit 1; }
        say "$TAG -> 训练作业 $jid"
    fi
fi

if [ "$DRY_RUN" = "1" ]; then
    say "[DRY] 将提交 two_step 评估(N=16,依赖 $jid)"
    exit 0
fi

sb="$LOGD/sbatch/eval_${TAG}_twostep.sbatch"
{
    echo "#!/bin/bash -l"
    slurm_defaults
    echo "#SBATCH -J eval_${TAG}"
    echo "#SBATCH -o ${LOGD}/eval_${TAG}.out"
    echo "#SBATCH -e ${LOGD}/eval_${TAG}.err"
    echo "#SBATCH --export=HOME,USER"
    [ -n "$jid" ] && echo "#SBATCH --dependency=afterok:${jid}"
    echo
    echo "module load ${PY_MODULE}"
    echo "cd ${REPO} || exit 1"
    echo "python -u scripts/outline/84_ensemble_eval.py --mode two_step \\"
    echo "    --tags ${TAG} --edm_tags ${TAG} --n_ensemble 16 \\"
    echo "    --cfg_root configs/深圳 --out_dir ${OUTDIR} --device cuda:0"
} >"$sb"
sbatch "$sb" | tee -a "$LOGD/submit_history.log"
say "$TAG: two_step 评估已提交(依赖 ${jid:-无})"
