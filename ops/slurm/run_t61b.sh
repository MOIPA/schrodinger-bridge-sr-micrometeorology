#!/usr/bin/env bash
# 阶段 6 T6.1 跨参数化:ysu 同分布训练臂 + 反向迁移评估。
#
# 链:train(p4_27to1_ysu_reg) → eval(ysu→ysu) → 软链权重 → eval(ysu→myj)
# 判据见 docs/阶段6b_T61_预登记.md §2。
#
# 用法:
#   bash ops/slurm/run_t61b.sh
#   DRY_RUN=1 bash ops/slurm/run_t61b.sh
#   TAG=p4_27to1_ysu_reg_s2 REV=p4_xfer27to1_myj_s2 bash ops/slurm/run_t61b.sh   # 种子重复
#   DEP_JOB=123 ...                                                        # 排在已有作业后
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
. ops/slurm/slurm_common.sh

DRY_RUN="${DRY_RUN:-0}"
TAG="${TAG:-p4_27to1_ysu_reg}"
REV="${REV:-p4_xfer27to1_myj}"
DEP_JOB="${DEP_JOB:-}"
CFG_ROOT="configs/深圳"
OUT_DIR="results/phase6"
TRAINER=scripts/train_regression_model.py
say() { echo "[t61b] $*"; }

for t in "$TAG" "$REV"; do
    [ -f "${CFG_ROOT}/phase4/config_wind_canvas_${t}.yml" ] || { say "[失败] 缺配置 $t"; exit 1; }
done

if grep -qa "Train end" "logs/${TAG}.out" 2>/dev/null; then
    say "[跳过] $TAG 已训完"
    jid=""
else
    say "$TAG: 训练器 = $TRAINER(同 4a–4d 回归口径)"
    if [ "$DRY_RUN" = "1" ]; then
        say "[DRY] 提交训练 ${TAG}"; jid="<train>"
    else
        out=$(sub_train "${CFG_ROOT}/phase4/config_wind_canvas_${TAG}.yml" "$TAG" "$TRAINER" "$DEP_JOB")
        echo "$out" | sed 's/^/    /'
        jid=$(echo "$out" | sed -n 's/.*Submitted batch job \([0-9]*\).*/\1/p')
        [ -z "$jid" ] && { say "[失败] 没拿到 jobid"; exit 1; }
        say "$TAG -> 训练 $jid"
    fi
fi

if [ "$DRY_RUN" = "1" ]; then
    say "[DRY] 提交 eval($TAG) → 软链 → eval($REV)"
    exit 0
fi

e1=$(sub_eval "$CFG_ROOT" "$OUT_DIR" "$TAG" "$jid")
echo "$e1" | sed 's/^/    /'
j1=$(echo "$e1" | sed -n 's/.*Submitted batch job \([0-9]*\).*/\1/p')
say "$TAG -> 评估 $j1"

ln -sfn "$PWD/data/DL_result/ExperimentSchrodingerBridgeWindCanvas/config_wind_canvas_${TAG}" \
        "$PWD/data/DL_result/ExperimentSchrodingerBridgeWindCanvas/config_wind_canvas_${REV}"
say "$REV: 权重软链自 $TAG(反向迁移,不训练)"
e2=$(sub_eval "$CFG_ROOT" "$OUT_DIR" "$REV" "${j1:-$jid}")
echo "$e2" | sed 's/^/    /'
j2=$(echo "$e2" | sed -n 's/.*Submitted batch job \([0-9]*\).*/\1/p')
say "$REV -> 评估 $j2"
