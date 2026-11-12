#!/usr/bin/env bash
# 阶段 4e:四折按日交叉验证(27→1,把 test 从 6 天扩到 28 天)。
#
# 判据与设计见 docs/阶段4e_四折CV_方案.md(写于结果之前)。
# 四折串行:每折 训练 → 评估 → 下一折,评估挂 afterok,避免单卡撞车。
#
# 用法:
#   bash ops/slurm/run_cv.sh
#   DRY_RUN=1 bash ops/slurm/run_cv.sh
#   TAGS_ONLY="p4_cv27to1_f2" bash ops/slurm/run_cv.sh
#   DEP_JOB=123 bash ops/slurm/run_cv.sh      # 挂在已有作业后
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
. ops/slurm/slurm_common.sh

DRY_RUN="${DRY_RUN:-0}"
DEP_JOB="${DEP_JOB:-}"
TAGS_ONLY="${TAGS_ONLY:-}"
TRAINER=scripts/train_regression_model.py
OUTDIR=results/phase4
say() { echo "[cv] $*"; }

ARMS="p4_cv27to1_f1 p4_cv27to1_f2 p4_cv27to1_f3 p4_cv27to1_f4"
[ -n "$TAGS_ONLY" ] && ARMS=$(echo "$TAGS_ONLY" | tr ',' ' ')

dep="$DEP_JOB"
for tag in $ARMS; do
    cfg="configs/深圳/phase4/config_wind_canvas_${tag}.yml"
    if [ ! -f "$cfg" ]; then say "[失败] 缺配置 $cfg"; exit 1; fi
    # 折目录齐备性:statics + split
    fold_dir=$(grep -m1 "statics_dir:" "$cfg" | sed 's/.*statics_dir:[[:space:]]*//')
    if [ ! -f "${fold_dir}/split.json" ] || [ ! -f "${fold_dir}/statics.npz" ]; then
        say "[失败] $tag 缺 ${fold_dir}/{statics.npz,split.json}(先跑 24_make_folds.py)"; exit 1
    fi

    if grep -qa "Train end" "logs/${tag}.out" 2>/dev/null; then
        say "[跳过] $tag 已训完"
        jid=""
    else
        say "$tag: 训练器 = $TRAINER(与评估口径 --mode reg 配套)"
        if [ "$DRY_RUN" = "1" ]; then
            say "[DRY] 将提交 $cfg 依赖=${dep:-无}"
            dep="<新训练>"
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
    say "$tag: 评估 -> 作业 $ejid(等训练 ${jid:-无})"
    dep="$ejid"
done
[ "$DRY_RUN" = "1" ] || squeue -u "$USER" -o "%.8i %.24j %.10T %.10M" | head -10
