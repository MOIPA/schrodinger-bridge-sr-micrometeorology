#!/bin/bash
# 轮询:等 T5.1 的 eval.json 出结果、且本账号没有作业在跑,然后补跑 T6.2 与 4d 的对照探针。
# 用法(服务器上,detached):nohup env setsid bash ops/slurm/auto_after_t51.sh >> logs/auto_after_t51.log 2>&1 &
set -u
cd /data/users/tangziqing/sbr || exit 1
EVAL=results/phase5/p5_t51_li_unet_eval.json
MAX_ITER=${MAX_ITER:-160}      # 每 3 min 一次,最多 8 h
i=0
while (( i < MAX_ITER )); do
  i=$((i+1))
  if [[ -f "$EVAL" ]]; then
    n=$(squeue -u "$USER" -h 2>/dev/null | wc -l)
    if (( n == 0 )); then
      echo "$(date '+%F %T') [auto] eval 已在、队列为空 → 提交 T6.2 与对照探针"
      J1=$(TAG=p4_27to1_thin23 bash ops/slurm/run_t62.sh 2>&1 | grep -o '[0-9]\+' | head -1)
      echo "$(date '+%F %T') [auto] thin23 = ${J1:-?}"
      J2=$(TAG=p4_27to1_thin4x DEP_JOB="${J1:-}" bash ops/slurm/run_t62.sh 2>&1 | tail -1)
      echo "$(date '+%F %T') [auto] thin4x: $J2"
      echo "$(date '+%F %T') [auto] 完成,退出"
      exit 0
    fi
  fi
  sleep 180
done
echo "$(date '+%F %T') [auto] 超时退出"
