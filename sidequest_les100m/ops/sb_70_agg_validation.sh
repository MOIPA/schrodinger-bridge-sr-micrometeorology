#!/bin/bash -l
#SBATCH --job-name=aggval
#SBATCH --partition=main
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=sidequest_les100m/logs/sb_70_agg_validation_%j.log
#SBATCH --error=sidequest_les100m/logs/sb_70_agg_validation_%j.err
# sidequest_les100m · 70 号作业:LES 100m→1km 聚合准观测 + 主/次对照全量计算
# 依赖:prepare_npz_les100m/{target,coarse,static} 已就绪(prep 阶段产物)
# 产出:results/agg_quasiobs_meta.json, results/agg_cmp_main.json,
#       results/agg_cmp_mainline.json, prepare_npz_les100m/agg1km/(306 帧,gitignore)

set -euo pipefail
module load python/ml-2026.10
cd /data/users/tangziqing/sbr

echo "=== 80_agg_quasiobs(LES→1km 聚合,306 帧)$(date) ==="
python sidequest_les100m/scripts/80_agg_quasiobs.py

echo "=== 81_cmp_main(主对照:同 run d04 vs LES1km)$(date) ==="
python sidequest_les100m/scripts/81_cmp_main.py

echo "=== 82_cmp_mainline(次对照:主线系 vs LES1km,参考)$(date) ==="
python sidequest_les100m/scripts/82_cmp_mainline.py

echo "=== 全部完成 $(date) ==="
