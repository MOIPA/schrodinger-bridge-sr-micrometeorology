#!/usr/bin/env bash
# 通用单臂跑步器:训练 → 评估(链在评估结束)。
# 与 run_o1p.sh / run_t43.sh 同一套口径:训练 scripts/train_regression_model.py,
# 评估 84_ensemble_eval.py --mode reg。本机 gres/gpu 不进 AllocTRES,所以链必须挂评估。
#
# 用法:
#   TAG=p4_27to1_10m CFG="configs/深圳/phase4/config_wind_canvas_p4_27to1_10m.yml" bash ops/slurm/run_arm.sh
#   DRY_RUN=1 TAG=... CFG=... bash ops/slurm/run_arm.sh
#   DEP_JOB=441 TAG=... CFG=... bash ops/slurm/run_arm.sh
#
# 可选:OUT_DIR(默认按 tag 前缀推断)、TRAINER(默认回归训练器)
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
. ops/slurm/slurm_common_phase8.sh

DRY_RUN="${DRY_RUN:-0}"
DEP_JOB="${DEP_JOB:-}"
TAG="${TAG:?需要 TAG(如 p4_27to1_10m)}"
CFG="${CFG:?需要 CFG(配置路径)}"
TRAINER="${TRAINER:-scripts/train_regression_model.py}"

case "$TAG" in
    p5_*)        OUT_DIR="${OUT_DIR:-results/phase5}" ;;
    p4_*|p3_*)   OUT_DIR="${OUT_DIR:-results/phase4}" ;;
    *)           OUT_DIR="${OUT_DIR:-results/phase3_arch}" ;;
esac

say() { echo "[arm] $*"; }

[ -f "$CFG" ] || { say "[失败] 缺配置 $CFG"; exit 1; }

if grep -qa "Train end" "logs/${TAG}.out" 2>/dev/null \
   || grep -qa "Train end" "logs/${TAG}.log" 2>/dev/null; then
    say "[跳过] $TAG 已训完(日志里有 Train end)"
    exit 0
fi

ck="data/DL_result/ExperimentSchrodingerBridgeWindCanvas/config_wind_canvas_${TAG}/checkpoint.pth"
if [ -f "$ck" ]; then
    say "$TAG: 有 ckpt($(date -r "$ck" '+%m-%d %H:%M'),$(stat -c%s "$ck") B)→ 续训"
else
    say "$TAG: 无 ckpt → 从零"
fi
say "$TAG: 训练器 = $TRAINER;评估输出目录 = $OUT_DIR"

if [ "$DRY_RUN" = "1" ]; then
    say "[DRY] 训练 $CFG 依赖=${DEP_JOB:-无};随后评估 -> $OUT_DIR"
    exit 0
fi

out=$(sub_train "$CFG" "$TAG" "$TRAINER" "$DEP_JOB") || { say "[失败] 提交训练"; exit 1; }
jid=$(echo "$out" | awk '{print $NF}')
say "$TAG -> 训练作业 $jid"

evout=$(sub_eval configs/深圳 "$OUT_DIR" "$TAG" "$jid") || { say "[失败] 提交评估"; exit 1; }
ejid=$(echo "$evout" | awk '{print $NF}')
say "$TAG: 评估 -> 作业 $ejid(等训练 $jid)"
say "结束:看 logs/${TAG}.out 的 Train end 与 ${OUT_DIR}/${TAG}_summary.json"
