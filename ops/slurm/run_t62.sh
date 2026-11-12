#!/usr/bin/env bash
# 阶段 6 T6.2 垂直层抽稀鲁棒性:只评估,不训练。
#
# 用既有 27→1 模型(p4_27to1_reg,主指标 1.0909),把粗端输入换成"前 23 层每 2 层留 1
# 再线性插回"的版本(scripts/outline/61_thin_coarse_eta.py 生成),其余逐键不变。
# 期望:RMSE 变差;若几乎不变,说明模型没在用粗端的垂直细节(值得写进报告)。
#
# 用法:
#   bash ops/slurm/run_t62.sh
#   DRY_RUN=1 bash ops/slurm/run_t62.sh
#   DEP_JOB=123 bash ops/slurm/run_t62.sh      # 排在已有作业之后
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
. ops/slurm/slurm_common.sh

DRY_RUN="${DRY_RUN:-0}"
DEP_JOB="${DEP_JOB:-}"
TAG="${TAG:-p4_27to1_thin23}"
CFG_ROOT="configs/深圳"   # 注意:84 的 tag_paths 会自己再拼 phase4/
OUT_DIR="results/phase4"
say() { echo "[t62] $*"; }

[ -f "${CFG_ROOT}/config_wind_canvas_${TAG}.yml" ] || { say "[失败] 缺配置"; exit 1; }
[ -d prepare_npz_outline_coarse_d01_thin23 ] || { say "[失败] 缺抽稀数据(先跑 61 脚本)"; exit 1; }
say "$TAG: 只评估(模型来自 p4_27to1_reg 的训练产物? 否 —— 见下)"
say "注意:本臂不训练,$TAG 的 ckpt 目录若无权重,84 会报错。"
say "正确用法:把 p4_27to1_reg 的 ckpt 目录软链到 $TAG 名下(脚本会自动建)。"
ln -sfn "$PWD/data/DL_result/ExperimentSchrodingerBridgeWindCanvas/config_wind_canvas_p4_27to1_reg" \
        "$PWD/data/DL_result/ExperimentSchrodingerBridgeWindCanvas/config_wind_canvas_${TAG}"

if [ "$DRY_RUN" = "1" ]; then
    say "[DRY] 将提交 84 --mode reg --tags $TAG(依赖 ${DEP_JOB:-无})"
    exit 0
fi
sub_eval "$CFG_ROOT" "$OUT_DIR" "$TAG" "$DEP_JOB"
say "$TAG: 评估已提交(依赖 ${DEP_JOB:-无})"
