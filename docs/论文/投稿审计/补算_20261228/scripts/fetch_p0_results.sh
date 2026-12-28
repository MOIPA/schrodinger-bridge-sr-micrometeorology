#!/usr/bin/env bash
# VPN 恢复后本地执行(一条龙):
#   1) 把补算目录 rsync 上服务器;
#   2) 提交 run_p0_all.sh(sbatch 链);
#   3) (训练完成后)把 5 个 seed 的 perhour/summary + out/ 拉回本地;
#   4) 本地重跑 p04(正式 5-seed)。
# 用法:
#   bash docs/论文/投稿审计/补算_20261228/scripts/fetch_p0_results.sh sync   # 步骤 1+2
#   bash docs/论文/投稿审计/补算_20261228/scripts/fetch_p0_results.sh pull   # 步骤 3+4
set -uo pipefail
cd "$(dirname "$0")/../../../../.." || exit 1
SSH="ssh -i $HOME/.ssh/id_new_nju -o ConnectTimeout=25 tangziqing@10.58.102.22"
SCP="scp -i $HOME/.ssh/id_new_nju -o ConnectTimeout=25"
SRV=/data/users/tangziqing/sbr
P0="docs/论文/投稿审计/补算_20261228"
ACT="${1:-}"

case "$ACT" in
sync)
    rsync -a --exclude out/ -e "$SSH -o ConnectTimeout=25" \
        "$P0/" "tangziqing@10.58.102.22:$SRV/$P0/"
    $SSH "cd $SRV && bash -n $P0/scripts/run_p0_all.sh && \
        mkdir -p logs && jid=\$(sbatch --parsable $P0/scripts/run_p0_all.sh) && \
        echo submitted=$jid && squeue -u \$USER -o '%.8i %.24j %.10T %.10M' | head -5"
    ;;
pull)
    for t in p3_arch_reg_s3 p3_arch_reg_s4 p3_arch_reg_s5; do
        $SCP "tangziqing@10.58.102.22:$SRV/results/phase3_arch/${t}_summary.json" \
            "results/phase3_arch/" 2>/dev/null || echo "[warn] $t summary 缺"
        $SCP "tangziqing@10.58.102.22:$SRV/results/phase3_arch/${t}_perhour.npz" \
            "results/phase3_arch/" 2>/dev/null || echo "[warn] $t perhour 缺"
    done
    # y0 修正口径副本(seed0 + s2;勘误 docs/勘误_y0_10m_归一化.md)
    mkdir -p results/phase3_arch_y0fix
    for t in p3_arch_reg p3_arch_reg_s2; do
        $SCP "tangziqing@10.58.102.22:$SRV/results/phase3_arch_y0fix/${t}_perhour.npz" \
            "results/phase3_arch_y0fix/" 2>/dev/null \
            || echo "[warn] $t y0fix perhour 缺"
    done
    rsync -a -e "$SSH" "tangziqing@10.58.102.22:$SRV/$P0/out/" "$P0/out/"
    python3 "$P0/scripts/p04_seed_bootstrap.py" --y0_mode npz \
        || echo "[失败] p04 正式重跑"
    ;;
*)
    echo "用法: $0 sync|pull"
    echo "  sync = rsync 上服务器 + sbatch 提交 run_p0_all.sh"
    echo "  pull = 取回 5-seed 结果 + out/ + 本地重跑 p04(正式版)"
    ;;
esac
