#!/usr/bin/env bash
# 等 T3.4 两臂链(424–427)彻底结束后,自动提交 O1′(54→1)单臂,避免手动掐点。
#
# 判定"彻底结束":squeue 里本账号没有任何作业,且两臂日志都有 "Train end"。
# 若中途被看守让卡取消(日志没有 Train end),循环继续等 —— 看守会自己重排队。
#
# 用法(登录节点):
#   nohup bash ops/slurm/auto_o1p_after_t34.sh > logs/auto_o1p.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1

for i in $(seq 1 288); do          # 最多等 24 h(5 min 一步)
    q=$(squeue -u "$USER" -h -o "%i" 2>/dev/null | wc -l | tr -d ' ')
    if [ "$q" = "0" ]; then
        if grep -qa "Train end" logs/p3t34_tenc.out 2>/dev/null \
           && grep -qa "Train end" logs/p3t34_z0.out 2>/dev/null; then
            echo "$(date '+%F %T') T3.4 两臂已结束,提交 O1'"
            bash ops/slurm/run_o1p.sh
            exit 0
        fi
    fi
    sleep 300
done
echo "$(date '+%F %T') 等待超时,未提交 O1'"
