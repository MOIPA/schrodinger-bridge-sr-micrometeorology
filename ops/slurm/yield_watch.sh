#!/usr/bin/env bash
# 让卡看守 v2(2026-11-11):只在**别人排队等 GPU** 时让,让完自动重排队。
#
# 为什么需要它:这台机的 CfgTRES 里没有 gres/gpu,Slurm 并不把 GPU 当可计量资源,
# 所以两个 --gres=gpu:1 的作业可能同时跑;谁先占谁赢。"共用设备不能一个人独用"这条
# 只能靠自觉 + 这个看守来实现。
#
# v1 的问题(2026-11-10 交接里记的):只要看到有人**在跑**就判 busy、一让就 exit,
# 于是要么无谓打扰(别人在跑、我们让了也没人立刻用得上),要么让完就没人管了,
# 得人来手动重投。v2 的规矩:
#   1) 只有"别人有 PENDING 且声明要 GPU"才让 —— 有人正排队等,才算打扰到别人;
#      别人只是在跑、没人排队,就不让(我们排上队也是排在这块卡后面,不是抢);
#   2) 让出(scancel 我们 BATCH 里的作业)后**自动重排队**:等卡真空了
#      (gpu_free.sh 退出码 0)再跑 SUBMIT_CMD 重新提交,不用人盯;
#   3) 重排队后继续看守,循环往复;单次等待超过 MAX_WAIT 分钟就放弃并写日志(不无限等)。
#
# 用法:
#   nohup bash ops/slurm/yield_watch.sh > logs/yield.log 2>&1 &
#   INTERVAL=300 BATCH="p4_27to1_aux_reg p4_27to1_w_reg sq3to1_w" \
#     SUBMIT_CMD="bash ops/slurm/run_t43.sh" bash ops/slurm/yield_watch.sh
#
# 想让它连"第一次提交"一起管(卡上现在有别人的活):加 INITIAL_SUBMIT=1,
# 它先等卡空了自动投一次,再进看守循环。
#
# 退出码:0 = 正常退出(MAX_CYCLES 用尽或没事可做)。
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
INTERVAL="${INTERVAL:-300}"          # 检查周期(秒)
BATCH="${BATCH:-}"                   # 我们的作业名(空格分隔);空 = 我们所有作业
SUBMIT_CMD="${SUBMIT_CMD:-bash ops/slurm/run_t43.sh}"
MAX_WAIT="${MAX_WAIT:-240}"          # 让出后等卡的最长分钟数,超时放弃本轮
MAX_CYCLES="${MAX_CYCLES:-0}"        # 0 = 不限次数
GRACE="${GRACE:-600}"                # 卡已空但排队者 still PENDING 多久后不再等它(秒)
TAG="${YIELD_TAG:-yield}"

mkdir -p logs
log() { echo "$(date '+%m-%d %H:%M:%S') [$TAG] $*" | tee -a logs/yield.log; }

# 别人(非本账号)正在**排队**且声明需要 GPU 的作业 -> "作业号|名字(账号)"
others_pending() {
    squeue -h -o "%i|%u|%T|%b|%j" 2>/dev/null \
        | awk -F'|' -v me="$USER" '$2 != me && $3 == "PENDING" && $4 ~ /gpu/ {print $1"|"$5"("$2")"}'
}

# 这些作业号里还有 PENDING 的吗(有 -> 返回 0)。用来防止"我们刚重排队又立刻把卡抢回来":
# 让出后要等**刚才那位**真正开始跑(或消失),而不是只看卡空不空。
still_pending() {
    local ids="$1" hit
    [ -z "$ids" ] && return 1
    hit=$(squeue -h -o "%i %T" 2>/dev/null \
          | awk -v ids=" $ids " 'index(ids, " "$1" ") && $2 == "PENDING" {print $1}')
    [ -n "$hit" ]
}

# 我们的作业(按 BATCH 过滤)
our_jobs() {
    squeue -u "$USER" -h -o "%i %j" 2>/dev/null | awk -v b="$BATCH" '
        { if (b=="") print $1; else { n=split(b,arr," "); for(i=1;i<=n;i++) if ($2==arr[i]) print $1 } }'
}

cycles=0
log "启动:每 ${INTERVAL}s 检查一次,监控作业名 = ${BATCH:-<我的全部作业>},重排队命令 = ${SUBMIT_CMD}"

# 首轮提交:卡上现在有别人的活在跑,先等它空(不算"让卡",因为还没投)
if [ "${INITIAL_SUBMIT:-0}" = "1" ]; then
    waited=0
    # 条件 = 卡空 **且** 没有别人在排队等 GPU(否则我们一投就插到人家前面,下轮又得让)
    while ! { bash ops/slurm/gpu_free.sh >/dev/null 2>&1 && [ -z "$(others_pending)" ]; }; do
        sleep "$INTERVAL"
        waited=$((waited + INTERVAL))
        if [ $((waited % 600)) -eq 0 ]; then
            log "  等卡中(${waited}s):$(squeue -h -o '%u|%T|%b' | awk -F'|' -v me="$USER" '$1!=me && $0 ~ /gpu/' | tr '\n' ' ')"
        fi
    done
    log "卡已空(${waited}s),首次提交:${SUBMIT_CMD}"
    bash -lc "$SUBMIT_CMD" 2>&1 | sed 's/^/    /' | tee -a logs/yield.log
    sleep "$INTERVAL"      # 给调度一点时间把作业挂上去,免得立刻判成"我们没作业"
fi

while :; do
    sleep "$INTERVAL"
    waiting=$(others_pending)
    if [ -z "$waiting" ]; then
        continue
    fi

    jobs=$(our_jobs)
    if [ -z "$jobs" ]; then
        log "有人排队等 GPU($(echo "$waiting" | cut -d'|' -f2 | tr '\n' ' ')),但我们没有作业在跑 —— 无需让卡"
        continue
    fi

    cycles=$((cycles + 1))
    who=$(echo "$waiting" | cut -d'|' -f2 | tr '\n' ' ')
    wait_ids=$(echo "$waiting" | cut -d'|' -f1 | tr '\n' ' ')
    log "有人排队等 GPU: $who —— 让卡(第 $cycles 次)"
    for j in $jobs; do scancel "$j" 2>/dev/null && log "  已 scancel $j"; done

    # ---- 让出后自动重排队:等卡真空了再提交 ----
    waited=0
    while [ "$waited" -lt $((MAX_WAIT * 60)) ]; do
        sleep "$INTERVAL"
        waited=$((waited + INTERVAL))
        # 卡空 **且** 刚才排队的那位已经不在 PENDING(它开始跑或消失)——否则我们一重投
        # 就可能把卡抢回来,下个周期又让,来回空转。
        if bash ops/slurm/gpu_free.sh >/dev/null 2>&1 \
           && { ! still_pending "$wait_ids" || [ "$waited" -ge "$GRACE" ]; }; then
            if still_pending "$wait_ids"; then
                log "卡空 ${waited}s 但排队者始终没起来(可能申请的卡数超出本机),不再等它"
            fi
            log "重排队(${waited}s):${SUBMIT_CMD}"
            bash -lc "$SUBMIT_CMD" 2>&1 | sed 's/^/    /' | tee -a logs/yield.log
            break
        fi
        # 有人又排上队/还在跑 -> 继续等;前 MAX_WAIT 分钟内每 10 分钟报一次,之后每小时报一次
        if [ $((waited % 600)) -eq 0 ] && { [ "$waited" -le $((MAX_WAIT * 60)) ] || [ $((waited % 3600)) -eq 0 ]; }; then
            log "  仍在等卡(${waited}s),排队:$(echo "$waiting" | cut -d'|' -f2 | tr '\n' ' ')"
        fi
        if [ "$waited" -eq $((MAX_WAIT * 60)) ]; then
            log "  等卡已超过 ${MAX_WAIT} 分钟(别人还在用),不放弃,继续等;之后每小时报一次"
        fi
    done
    if [ "$MAX_CYCLES" -gt 0 ] && [ "$cycles" -ge "$MAX_CYCLES" ]; then
        log "已达 MAX_CYCLES=$MAX_CYCLES,退出"
        exit 0
    fi
done
