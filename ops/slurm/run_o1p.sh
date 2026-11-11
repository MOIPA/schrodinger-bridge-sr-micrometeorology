#!/usr/bin/env bash
# O1′(同轴第四点):54 km → 1 km,单臂。粗端由 23_synth_coarse54.py 在 d01 上隔点抽样合成。
#
# ⚠ 自建项:54 km 没有对应的 WRF 实跑域(d01 就是最粗的 27 km)。这个点回答的是
#   "粗端采样密度再减半时,相对插值的增益是否还在 26–28%",不是"真实的 54 km 模拟好不好"。
#   报告引用时必须带这句,不得与 3/9/27 km 三个真实嵌套并列。
#
# 口径与另三点完全一致(这是能画进同一张图的前提):
#   训练 scripts/train_regression_model.py(回归步)、评估 84_ensemble_eval.py --mode reg、
#   V\* 输入组(167→72)、L1、ES 40、seed 78269、同一批 144 h test。
#   y0 已先核过:27→1 = 1.51682,54→1 = 1.70415(+12.3%,见 results/phase4/y0_span_check.json)。
#
# 用法:
#   bash ops/slurm/run_o1p.sh
#   DRY_RUN=1 bash ops/slurm/run_o1p.sh
#   DEP_JOB=427 bash ops/slurm/run_o1p.sh   # 挂在 T3.4 链尾之后
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
REPO="$PWD"
. ops/slurm/slurm_common.sh

DRY_RUN="${DRY_RUN:-0}"
DEP_JOB="${DEP_JOB:-}"
say() { echo "[o1p] $*"; }

TAG=p4_54to1_reg
CFG=configs/深圳/phase4/config_wind_canvas_p4_54to1_reg.yml
TRAINER=scripts/train_regression_model.py

if [ ! -f "$CFG" ]; then say "[失败] 缺配置 $CFG"; exit 1; fi
if grep -qa "Train end" "logs/${TAG}.out" 2>/dev/null \
   || grep -qa "Train end" "logs/${TAG}.log" 2>/dev/null; then
    say "[跳过] $TAG 已训完(日志里有 Train end)"; exit 0
fi
ck="data/DL_result/ExperimentSchrodingerBridgeWindCanvas/config_wind_canvas_${TAG}/checkpoint.pth"
if [ -f "$ck" ]; then say "$TAG: 有 ckpt($(date -r "$ck" '+%m-%d %H:%M'),$(stat -c%s "$ck") B)→ 续训"
else say "$TAG: 无 ckpt → 从零"; fi
say "$TAG: 训练器 = $TRAINER(与评估口径 --mode reg 配套)"

if [ "$DRY_RUN" = "1" ]; then
    say "[DRY] sbatch $CFG 依赖=${DEP_JOB:-无}"
    exit 0
fi

out=$(sub_train "$CFG" "$TAG" "$TRAINER" "$DEP_JOB")
echo "$out"
jid=$(echo "$out" | sed -n 's/.*Submitted batch job \([0-9]*\).*/\1/p')
[ -z "$jid" ] && { say "[失败] 没拿到 jobid"; exit 1; }
say "$TAG -> 训练作业 $jid"
evout=$(sub_eval configs/深圳 results/phase4 "$TAG" "$jid")
echo "$evout" | sed 's/^/    /'
ejid=$(echo "$evout" | sed -n 's/.*Submitted batch job \([0-9]*\).*/\1/p')
[ -z "$ejid" ] && { say "[失败] 评估没拿到 jobid"; exit 1; }
say "$TAG: 评估 -> 作业 $ejid(等训练 $jid)"
squeue -u "$USER" -o "%.8i %.24j %.10T %.10M" | head -6
