# Round 37 RUN — 冻结的 v2 切变约束四折训练与评估

冻结提交 `541c5db22e88990ca40096634ea29b340b5b1b5a`；`code.txt` 记录同一 SHA。
本 RUN 从第 3 轮四个同折同 test 小时出发，仅在训练 loss 中加入
`v2_shear_weight=0.05` 的辅助项，并打开 `return_agl_tables`。

## 先看结论

- 30–500 m、8 层 u/v 主指标 G 四折均值为 **30.13%**（第 3 轮 30.28%），
  Δ = **−0.150 pp**；四折两升两降，block-bootstrap 95% 区间含 0。
- 30–500 m、7 对切变 G 四折均值为 **20.39%**（第 3 轮 16.18%），
  Δ = **+4.203 pp**；四折全部提高（+4.746 / +4.710 / +4.979 / +2.378 pp）。
  7 对折均改善；但 fold 4 的下部 4 对略降，结果不是逐对普遍。
- 这些是 2020 年 7 月同一批已看过的 test 小时上的内部四折对照，
  不是独立盲测或显著性检验。详见 `REPORT.md`（同
  `docs/phase10/v2_shear_run_report.md`）。

## 文件

| 文件 | 内容 |
|---|---|
| `REPORT.md` | 完整简报、口径、限制与数字追溯 |
| `v2_shear_run_fold_metrics.csv` | 四折主指标/切变 G、RMSE、最佳轮、耗时 |
| `v2_shear_run_pairs.csv` | 4 折 × 8 对逐对 RMSE 与 G（第 0 对不在 loss） |
| `v2_shear_run_bootstrap.json` | 24 h block bootstrap，5,000 次，seed 42 |
| `v2_shear_run_summary.json` | 折均值与摘要 |
| `v2_shear_run_checks.json` | 76 项一致性检查（全部 True） |
| `training_summary.csv` | 同第 3 轮 schema 的训练汇总 |
| `figures/v2_shear_run_loss_curves.png` | 四折 train/valid 曲线与最佳轮 |
| `fold*/test/*` | 每折 168 h 的逐时累计量、budget 汇总与 summary |
| `loaders.json`, `loaders_train.json` | check/train 两次 loader 快照（逐字节一致） |
| `checkpoints.sha256`, `training.sha256` | 四个 checkpoint SHA-256 |

`train.log` / `eval.log` / `smoke.log` 仅保留在运行环境，未列入 manifest，
也不随仓库发布；其中含服务器本地路径。原始 WRF 场、权重与预测文件不在
本仓库中；这里只有脱敏聚合统计。

## 复核入口

在仓库根目录设置数据环境后，`commands.sh` 末尾的 Round 37 段依次执行
单测、check、train、eval 与本报告表生成脚本
`scripts/outline/159_phase10_v2_shear_run_report.py`。check 会拒绝覆盖已存在
的输出路径；请用新的 `V2_SHEAR_RUN_OUT`。本次冻结 SHA 由 `FROZEN_COMMIT`
传入，数据根由运行环境提供，不在公开文件里写死。
