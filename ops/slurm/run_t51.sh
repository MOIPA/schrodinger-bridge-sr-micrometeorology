#!/usr/bin/env bash
# 阶段 5 T5.1 时间降尺度:单臂(训练 → 自带的 98 评估)。
#
# 这个任务不适合走共享的 sub_eval:84_ensemble_eval 是"空间降尺度 + AGL 插值"的链路,
# 时间任务的指标(逐 τ RMSE、10 分钟增量)由 `98_t51_eval.py` 直接算,所以这里自己拼 sbatch。
#
# 用法:
#   bash ops/slurm/run_t51.sh
#   DRY_RUN=1 bash ops/slurm/run_t51.sh
#   DEP_JOB=123 bash ops/slurm/run_t51.sh
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
REPO="$PWD"
. ops/slurm/slurm_common.sh

DRY_RUN="${DRY_RUN:-0}"
DEP_JOB="${DEP_JOB:-}"
TAG="${TAG:-p5_t51_li_unet}"
CFG="configs/深圳/phase5/config_wind_canvas_${TAG}.yml"
TRAINER=scripts/train_regression_model.py
CKPTDIR="data/DL_result/ExperimentSchrodingerBridgeWindCanvas/config_wind_canvas_${TAG:-p5_t51_li_unet}"
OUTDIR="results/phase5/${TAG}"
say() { echo "[t51] $*"; }

[ -f "$CFG" ] || { say "[失败] 缺配置 $CFG"; exit 1; }

if grep -qa "Train end" "logs/${TAG}.out" 2>/dev/null; then
    say "[跳过] $TAG 已训完"
    jid=""
else
    ck="data/DL_result/ExperimentSchrodingerBridgeWindCanvas/config_wind_canvas_${TAG}/checkpoint.pth"
    [ -f "$ck" ] && say "$TAG: 有 ckpt → 续训" || say "$TAG: 无 ckpt → 从零"
    say "$TAG: 训练器 = $TRAINER"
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
    say "[DRY] 将提交评估(依赖 $jid)"
    exit 0
fi

sb="$LOGD/sbatch/eval_${TAG}.sbatch"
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
    echo "python -u scripts/outline/98_t51_eval.py --cfg ${CFG} \\"
    echo "    --ckpt_dir ${CKPTDIR} --out ${OUTDIR}/eval.json --device cuda:0"
} >"$sb"
sbatch "$sb" | tee -a "$LOGD/submit_history.log"
say "$TAG: 评估已提交(依赖 ${jid:-无})"
