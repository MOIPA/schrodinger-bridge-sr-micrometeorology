#!/usr/bin/env bash
# T4.3 三臂在新服务器上的串行执行链(2026-11-11 修订:统一回归口径)。
#
# 为什么是串行:multiscale 只有 1 块 GPU(RTX PRO 5000 Blackwell,48 GB),组里共用,
# 手册明确要求"GPU 作业只能一个接一个跑,用完就让出来"。所以这里用 Slurm 依赖把三臂
# 训练排成一条链,每臂训完自动挂评估,不再像旧集群那样一次投三臂抢卡。
#
# 修订原因(见 docs/阶段报告/阶段4b_T4.3_消融复核.md):
#   上一版让 aux / w 走 SI 训练脚本(train_schrodinger_bridge_model.py),
#   但 slurm_common.sh:sub_eval 给所有 tag 挂的是 `84_ensemble_eval.py --mode reg`。
#   SI 在 residual_output=True 时网络输入是插值状态 t^2·r(+噪声),reg 口径却喂 y0,
#   于是 5.1748 / 5.9697 这两个数只是"口径错配"的产物,不反映辅助变量/粗端 W 的价值。
#   现在三臂统一走 train_regression_model.py(与基准 p4_27to1_reg 同训练器),
#   评估统一 --mode reg,消融只差 input_groups。
#
# 顺序:aux_reg(假设①) → w_reg(假设②,27→1) → sq3to1_w(假设②,3→1)
# 每个训练都是"有 ckpt 就续训";训完在 logs/<tag>.out 里留 "Train end",重投时自动跳过。
#
# 用法:
#   bash ops/slurm/run_t43.sh            # 真提交
#   DRY_RUN=1 bash ops/slurm/run_t43.sh  # 只打印将要提交的作业
#   TAGS_ONLY=p4_27to1_w_reg bash ops/slurm/run_t43.sh   # 只补某一臂(让卡后重排队用)
#   DEP_JOB=390 bash ops/slurm/run_t43.sh                # 首臂挂在已有作业后面(不抢卡)
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
REPO="$PWD"
. ops/slurm/slurm_common.sh

DRY_RUN="${DRY_RUN:-0}"
TAGS_ONLY="${TAGS_ONLY:-}"
DEP_JOB="${DEP_JOB:-}"   # 首臂挂靠的已有作业(让卡后重排队时指向正在跑的评估)
say() { echo "[t43] $*"; }

# 三臂的配置路径与训练脚本。**三臂同训练器**是这次修订的核心(见文件头)。
P4_CFG=configs/深圳/phase4
P4_TRAINER=scripts/train_regression_model.py
SQ_CFG=sidequest_scale3x/configs/phase3_arch
SQ_TRAINER=scripts/train_regression_model.py

chain_job="$DEP_JOB"
plan=(
    "p4_27to1_aux_reg|$P4_CFG/config_wind_canvas_p4_27to1_aux_reg.yml|$P4_TRAINER|configs/深圳"
    "p4_27to1_w_reg|$P4_CFG/config_wind_canvas_p4_27to1_w_reg.yml|$P4_TRAINER|configs/深圳"
    "sq3to1_w|$SQ_CFG/config_wind_canvas_sq3to1_w.yml|$SQ_TRAINER|sidequest_scale3x/configs"
)

for row in "${plan[@]}"; do
    IFS='|' read -r tag cfg trainer cfgroot <<<"$row"
    case "$cfgroot" in
        configs/深圳) outdir=results/phase4 ;;
        *)        outdir=sidequest_scale3x/results ;;
    esac
    if [ -n "$TAGS_ONLY" ] && [[ ",$TAGS_ONLY," != *",$tag,"* ]]; then
        say "[跳过] $tag 不在 TAGS_ONLY 里"; continue
    fi
    if [ ! -f "$cfg" ]; then say "[跳过] 缺配置 $cfg"; continue; fi
    # 完成判定:sbatch 的日志是 logs/<tag>.out(-o 指定),不是 .log。两处都查,兼容旧产物。
    if grep -qa "Train end" "logs/${tag}.out" 2>/dev/null \
       || grep -qa "Train end" "logs/${tag}.log" 2>/dev/null; then
        say "[跳过] $tag 已训完(日志里有 Train end)"; continue
    fi
    # 停在哪一轮:有 ckpt 就是续训,打出来便于核对(可追溯红线的老规矩)
    ck="data/DL_result/ExperimentSchrodingerBridgeWindCanvas/config_wind_canvas_${tag}/checkpoint.pth"
    if [ -f "$ck" ]; then say "$tag: 有 ckpt($(date -r "$ck" '+%m-%d %H:%M'),$(stat -c%s "$ck") B)→ 续训"
    else say "$tag: 无 ckpt → 从零"; fi
    say "$tag: 训练器 = $trainer(与评估口径 --mode reg 配套)"

    if [ "$DRY_RUN" = "1" ]; then
        say "[DRY] sbatch ${cfg}(${trainer})依赖=${chain_job:-无}"
        say "[DRY] 之后挂评估:${cfgroot} ${tag}"
        continue
    fi

    out=$(sub_train "$cfg" "$tag" "$trainer" "$chain_job")
    echo "$out"
    jid=$(echo "$out" | sed -n 's/.*Submitted batch job \([0-9]*\).*/\1/p')
    if [ -z "$jid" ]; then say "[失败] $tag 没拿到 jobid"; exit 1; fi
    say "$tag -> 作业 $jid"
    # 评估紧跟着这一臂(用同一个作业号做 afterok,训完才评)
    evout=$(sub_eval "$cfgroot" "$outdir" "$tag" "$jid")
    echo "$evout" | sed 's/^/    /'
    ejid=$(echo "$evout" | sed -n 's/.*Submitted batch job \([0-9]*\).*/\1/p')
    if [ -z "$ejid" ]; then say "[失败] $tag 的评估没拿到 jobid"; exit 1; fi
    # 下一臂等**评估**结束,不等训练结束:这块卡的 gres/gpu 不进 AllocTRES,Slurm 不会替我们
    # 串行化 GPU 作业(见 slurm_common.sh 文件头),若挂在训练作业上,评估会和下一臂训练同时
    # 抢同一块卡。挂评估=训练→评估→下一个训练,严格一次一个。
    say "$tag: 评估 -> 作业 $ejid;下一臂等它结束"
    chain_job="$ejid"
done

say "链尾作业 = ${chain_job:-无}"
[ "$DRY_RUN" = "1" ] || squeue -u "$USER" -o "%.8i %.24j %.10T %.10M" | head -10
