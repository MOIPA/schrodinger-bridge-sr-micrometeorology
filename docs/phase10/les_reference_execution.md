# B 项执行记录｜同一模型更换模拟参照

基线：`b8e8bbc`（B 项冻结单）。本轮只做身份/数值核查与 25 h 模拟参照替换，不训练、不扩容，不改 main、论文、原工作树或旧 RUN。
所有 LES 聚合、垂直映射、共同掩码和分组均为项目自建，不是导师提供的现成字段或判据；LES 是模拟输出，不是实测。

## 资源与权限预检

- Slurm 队列无该账号作业；单卡 GPU 空闲（RTX PRO 5000 Blackwell，48,935 MiB，已用 2 MiB，利用率 0%），16 CPU、373 GB 内存（361 GB 可用）；本地授权盘约 22 TB、临时盘 187 GB 可用。
- 四份第三轮 fold 权重为普通文件（非链接），每份 908 MB，SHA-256 逐份与第三轮 `checkpoints.sha256` 一致：
  - fold1 `262d2ba2b2b184f033da4e6ae57ba551b055078b21f14f06d61911cc1eb0e13e`
  - fold2 `048a95875207d251314cc070ac6b1c0eef20dcf11797fa76e47c25cbf815d069`
  - fold3 `06789acbd5b8af0e52ea47b237c18f1c968e97210fbb569f8e9ff26a3f0a5dff`
  - fold4 `f7dd330a520dc89e9059ab599df0baaa9f40cabace3be98c4b7ae1cdca1ec364`
- 汇总四份权重的哈希清单为 `checkpoints.sha256`，与 third-run manifest 一致。

## 推理命令（先提交，再执行）

新 RUN：`results/phase10/les_reference_20261231T150214Z`。`code.txt` 记录执行时 `git rev-parse HEAD`。

```bash
set -eu
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
RUN="results/phase10/les_reference_20261231T150214Z"
for f in 1 2 3 4; do
  dest="$RUN/fold$f"
  mkdir -p "$dest"
  set --
  if [ "$f" != 4 ]; then set -- --max_frames 2; fi
  "$PYTHON" scripts/outline/84_ensemble_eval.py \
    --mode reg --tags "p4_27to1_reg_p10r2_fold$f" --split test \
    --device "$DEVICE" --weights model --n_ensemble 1 \
    --out_dir "$dest" --phase10_validate_dir "$dest/diag" "$@"
done
```

前 3 折的 `--max_frames 2` 在正式 DataLoader 的首个批次后停止（`batch_size=2`，即 2 h）；
第 4 折保留原始 168 h 和原始顺序/批量。未使用 `--only_stamps`。
