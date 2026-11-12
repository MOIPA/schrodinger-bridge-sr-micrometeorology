#!/usr/bin/env bash
# 阶段 6 T6.1 跨参数化零样本(myj 训练 -> ysu 评估):只评估,不训练。
#
# 用既有 27→1 模型(p4_27to1_reg,myj test 主指标 1.0909),把**输入与目标都换成 ysu**:
#   - 粗端: 21_extract_coarse.py --scheme ysu --domain d01 --dates <test 6 天>
#   - 细端: prepare_npz_outline_fine 里现成的 f_ysu_*(4464 帧)
#   - 标准化: prepare_npz_outline_static_d01_xfer_ysu 的 normalize_config.json
#     (ysu 段 = 复制 myj 段;零样本协议要求用训练侧 sigma)
# 期望:RMSE 变差但仍有技巧;若与 myj 同档,说明学到的映射主要是几何/大尺度,不依赖参数化细节。
#
# 用法:
#   bash ops/slurm/run_t61.sh
#   DRY_RUN=1 bash ops/slurm/run_t61.sh
#   DEP_JOB=123 bash ops/slurm/run_t61.sh
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
. ops/slurm/slurm_common.sh

DRY_RUN="${DRY_RUN:-0}"
DEP_JOB="${DEP_JOB:-}"
TAG="${TAG:-p4_xfer27to1_ysu}"      # 放 phase4 目录:84 的 tag_paths 按 p4_ 前缀找目录
SRC_TAG="${SRC_TAG:-p4_27to1_reg}"  # 权重来源
CFG_ROOT="configs/深圳"
OUT_DIR="results/phase6"
say() { echo "[t61] $*"; }

[ -f "${CFG_ROOT}/phase4/config_wind_canvas_${TAG}.yml" ] || { say "[失败] 缺配置"; exit 1; }
[ -d prepare_npz_outline_static_d01_xfer_ysu ] || { say "[失败] 缺 _xfer_ysu 静力学目录"; exit 1; }
n=$(ls prepare_npz_outline_coarse_d01/c_ysu_*.npz 2>/dev/null | wc -l)
say "ysu 粗端 npz: $n 个(应 >= 144;不足先跑 21_extract_coarse.py --scheme ysu --dates ...)"
[ "$n" -ge 144 ] || { say "[失败] ysu 粗端数据不足"; exit 1; }

ln -sfn "$PWD/data/DL_result/ExperimentSchrodingerBridgeWindCanvas/config_wind_canvas_${SRC_TAG}" \
        "$PWD/data/DL_result/ExperimentSchrodingerBridgeWindCanvas/config_wind_canvas_${TAG}"
say "$TAG: 权重软链自 $SRC_TAG(不训练)"

if [ "$DRY_RUN" = "1" ]; then
    say "[DRY] 将提交 84 --mode reg --tags $TAG(依赖 ${DEP_JOB:-无})"
    exit 0
fi
sub_eval "$CFG_ROOT" "$OUT_DIR" "$TAG" "$DEP_JOB"
say "$TAG: 评估已提交(依赖 ${DEP_JOB:-无})"
