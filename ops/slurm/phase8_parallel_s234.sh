#!/bin/bash -l
#SBATCH -p main
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH --mem=96G
#SBATCH -t 8:00:00
#SBATCH --hint=nomultithread
#SBATCH -J p8_s234_nw0_parallel
#SBATCH -o logs/p8_s234_parallel.out
#SBATCH -e logs/p8_s234_parallel.err
#SBATCH --export=HOME,USER
#
# 阶段8 的 27→1 10m-only s2–s4:一次提交、三个独立进程并发训练,
# 全部结束后在同一作业里依次评估。
#
# 为什么不用 DataLoader 多 worker:本节点上 num_workers>0 会在 epoch 边界
# 偶发 /dev/shm 句柄竞态(file_descriptor 与 file_system 两种策略、以及
# persistent_workers 都中招,详见阶段8报告 §9)。退回 num_workers=0 是唯一
# 稳定路径;为了不让单卡串行等 3 个 seed,三个进程共用这一张卡(GPU 在
# num_workers=0 时基本空闲)。configs 里 s2–s4 的 num_workers 已置 0。

module load python/ml-2026.10
cd /data/users/tangziqing/sbr || exit 1
export DL_PIN_MEMORY=0
export TORCH_SHM_FILE_SYSTEM=1
export DL_NUMPY_COLLATE=1

echo "parallel start $(date -u) host=$(hostname)"
pids=()
tags=()
for s in s2 s3 s4; do
  tag=p8_27to1_10monly_$s
  tags+=("$tag")
  python -u scripts/train_regression_model.py \
      --config_path "configs/深圳/phase8/config_wind_canvas_${tag}.yml" \
      --experiment_name ExperimentSchrodingerBridgeWindCanvas --device cuda:0 \
      > "logs/${tag}.out" 2> "logs/${tag}.err" &
  pids+=("$!")
done

fail=0
for i in "${!pids[@]}"; do
  wait "${pids[$i]}" || fail=1
done
echo "ALL_TRAIN_EXIT fail=${fail} $(date -u)"

for tag in "${tags[@]}"; do
  if grep -q "Train end" "logs/${tag}.out"; then
    python -u scripts/outline/84_ensemble_eval.py --mode reg \
        --cfg_root "configs/深圳" --tags "${tag}" \
        --out_dir results/phase8_10m --device cuda:0 \
        > "logs/eval_${tag}.out" 2>&1
    echo "eval ${tag} rc=$? $(date -u)"
  else
    echo "SKIP eval ${tag}: no Train end in logs/${tag}.out"
  fi
done
echo "ALL_DONE $(date -u)"
