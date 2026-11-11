#!/usr/bin/env bash
# 阶段 4 T4.2 多档联合输入:两个臂串行(训练→评估→下一臂)。
#
# 设计(判据先写死,见 docs/阶段报告/阶段4d_T4.2_多档联合.md):
#   基座 = 3 km 粗端 + V*(167 通道)= 与 `sq3to1_reg` 同一个实验(0.4748)
#   p4_multi9_uv  : + d02(9 km) 风场 46 通道 -> 213
#   p4_multi27_uv : + d01(27 km)风场 46 通道 -> 213
#   唯一变量 = 多了一个尺度的风场;训练器/口径/种子/划分全部同基座。
#
# 用法:
#   bash ops/slurm/run_t42.sh
#   DRY_RUN=1 bash ops/slurm/run_t42.sh
#   TAGS_ONLY="p4_multi27_uv" bash ops/slurm/run_t42.sh
#   DEP_JOB=123 bash ops/slurm/run_t42.sh        # 挂在已有作业后
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
REPO="$PWD"
. ops/slurm/slurm_common.sh

DRY_RUN="${DRY_RUN:-0}"
DEP_JOB="${DEP_JOB:-}"
TAGS_ONLY="${TAGS_ONLY:-}"
TRAINER=scripts/train_regression_model.py
OUTDIR=results/phase4
say() { echo "[t42] $*"; }

ARMS="p4_multi9_uv p4_multi27_uv"
[ -n "$TAGS_ONLY" ] && ARMS=$(echo "$TAGS_ONLY" | tr ',' ' ')

dep="$DEP_JOB"
for tag in $ARMS; do
    cfg="configs/深圳/phase4/config_wind_canvas_${tag}.yml"
    if [ ! -f "$cfg" ]; then say "[失败] 缺配置 $cfg"; exit 1; fi
    if grep -qa "Train end" "logs/${tag}.out" 2>/dev/null \
       || grep -qa "Train end" "logs/${tag}.log" 2>/dev/null; then
        say "[跳过] $tag 已训完(日志里有 Train end)"
        jid=""
    else
        ck="data/DL_result/ExperimentSchrodingerBridgeWindCanvas/config_wind_canvas_${tag}/checkpoint.pth"
        if [ -f "$ck" ]; then
            say "$tag: 有 ckpt($(date -r "$ck" '+%m-%d %H:%M'),$(stat -c%s "$ck") B)→ 续训"
        else
            say "$tag: 无 ckpt → 从零"
        fi
        say "$tag: 训练器 = $TRAINER(与评估口径 --mode reg 配套)"
        if [ "$DRY_RUN" = "1" ]; then
            say "[DRY] 将提交 $cfg 依赖=${dep:-无}"
            dep="<新作业>"
            continue
        fi
        out=$(sub_train "$cfg" "$tag" "$TRAINER" "$dep")
        echo "$out" | sed 's/^/    /'
        jid=$(echo "$out" | sed -n 's/.*Submitted batch job \([0-9]*\).*/\1/p')
        [ -z "$jid" ] && { say "[失败] $tag 没拿到 jobid"; exit 1; }
        say "$tag -> 训练作业 $jid"
    fi
    [ "$DRY_RUN" = "1" ] && { dep="<新评估>"; continue; }
    evout=$(sub_eval configs/深圳 "$OUTDIR" "$tag" "$jid")
    echo "$evout" | sed 's/^/    /'
    ejid=$(echo "$evout" | sed -n 's/.*Submitted batch job \([0-9]*\).*/\1/p')
    [ -z "$ejid" ] && { say "[失败] $tag 评估没拿到 jobid"; exit 1; }
    say "$tag: 评估 -> 作业 $ejid(等训练 $jid)"
    dep="$ejid"
done
[ "$DRY_RUN" = "1" ] || squeue -u "$USER" -o "%.8i %.24j %.10T %.10M" | head -8
