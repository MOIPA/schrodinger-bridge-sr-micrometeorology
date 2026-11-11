#!/usr/bin/env bash
# T3.4 阶段 3 消融复核:用阶段 3 胜出架构(p3_arch_reg,79 M UNet,回归步)重训阶段 1 排名前两位的输入结论。
#
# 为什么要复核(导师大纲 T3.4 原话):"用胜出架构重训,复核阶段 1 排名前两位的输入结论,
# 防止'输入价值依赖架构'的漏洞"。阶段 1 那两个"打平"的结论(cos SZA 替时间编码;+细端 log z0)
# 是在早期架构上得到的,而 V\*(后续所有阶段都在用的输入组)正是由它们冻结的 —— 若在胜出架构上
# 结论翻转,V\* 就要跟着改,返工面很大,所以这条必须在扩更多 T4 臂之前做掉。
#
# 两臂(只改 input_groups,其余逐键同 p3_arch_reg):
#   p3t34_tenc : coszen → time_enc(四通道时间编码),167 → 170 通道
#   p3t34_z0   : + fine_logz0(细端 log z0),167 → 168 通道
#
# 口径:训练 scripts/train_regression_model.py,评估 84_ensemble_eval.py --mode reg —— 与基座
# p3_arch_reg 完全同口径(那个臂是靠旧集群训的,但配置写明就是回归步,且 92 探针实测
# reg 口径 0.2398 / scale 0.689 / corr 0.793,确认是回归训练器)。
#
# 串行理由同 run_t43.sh:单卡机,gres/gpu 不进 AllocTRES,Slurm 不替我们排队;所以用
# "训练 → 评估 → 下一臂训练"的 afterok 链,严格一次只用一块卡。
#
# 用法:
#   bash ops/slurm/run_t34.sh              # 真提交
#   DRY_RUN=1 bash ops/slurm/run_t34.sh    # 只打印
#   TAGS_ONLY=p3t34_z0 bash ops/slurm/run_t34.sh   # 只补一臂
#   DEP_JOB=410 bash ops/slurm/run_t34.sh  # 首臂挂在已有作业后
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
REPO="$PWD"
. ops/slurm/slurm_common.sh

DRY_RUN="${DRY_RUN:-0}"
TAGS_ONLY="${TAGS_ONLY:-}"
DEP_JOB="${DEP_JOB:-}"
say() { echo "[t34] $*"; }

P3_CFG=configs/深圳/phase3_arch
P3_TRAINER=scripts/train_regression_model.py
PLAN=(
    "p3t34_tenc|$P3_CFG/config_wind_canvas_p3t34_tenc.yml"
    "p3t34_z0|$P3_CFG/config_wind_canvas_p3t34_z0.yml"
)

chain_job="$DEP_JOB"
for row in "${PLAN[@]}"; do
    IFS='|' read -r tag cfg <<<"$row"
    if [ -n "$TAGS_ONLY" ] && [[ ",$TAGS_ONLY," != *",$tag,"* ]]; then
        say "[跳过] $tag 不在 TAGS_ONLY 里"; continue
    fi
    if [ ! -f "$cfg" ]; then say "[跳过] 缺配置 $cfg"; continue; fi
    if grep -qa "Train end" "logs/${tag}.out" 2>/dev/null \
       || grep -qa "Train end" "logs/${tag}.log" 2>/dev/null; then
        say "[跳过] $tag 已训完(日志里有 Train end)"; continue
    fi
    ck="data/DL_result/ExperimentSchrodingerBridgeWindCanvas/config_wind_canvas_${tag}/checkpoint.pth"
    if [ -f "$ck" ]; then say "$tag: 有 ckpt($(date -r "$ck" '+%m-%d %H:%M'),$(stat -c%s "$ck") B)→ 续训"
    else say "$tag: 无 ckpt → 从零"; fi
    say "$tag: 训练器 = $P3_TRAINER(与评估口径 --mode reg 配套)"

    if [ "$DRY_RUN" = "1" ]; then
        say "[DRY] sbatch ${cfg}(${P3_TRAINER})依赖=${chain_job:-无}"
        continue
    fi

    out=$(sub_train "$cfg" "$tag" "$P3_TRAINER" "$chain_job")
    echo "$out"
    jid=$(echo "$out" | sed -n 's/.*Submitted batch job \([0-9]*\).*/\1/p')
    if [ -z "$jid" ]; then say "[失败] $tag 没拿到 jobid"; exit 1; fi
    say "$tag -> 作业 $jid"
    evout=$(sub_eval configs/深圳 results/phase3_arch "$tag" "$jid")
    echo "$evout" | sed 's/^/    /'
    ejid=$(echo "$evout" | sed -n 's/.*Submitted batch job \([0-9]*\).*/\1/p')
    if [ -z "$ejid" ]; then say "[失败] $tag 的评估没拿到 jobid"; exit 1; fi
    say "$tag: 评估 -> 作业 $ejid;下一臂等它结束"
    chain_job="$ejid"
done

say "链尾作业 = ${chain_job:-无}"
[ "$DRY_RUN" = "1" ] || squeue -u "$USER" -o "%.8i %.24j %.10T %.10M" | head -10
