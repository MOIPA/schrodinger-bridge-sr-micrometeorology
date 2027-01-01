# Phase 10 第 37 轮 — V2 切变辅助损失的四折冻结训练与评估

**工作分支**：`experiment/phase10-v2-shear-run`，从第 36 轮 `13ee1857587ad3a3f182839f3cc4dddcb26fd818`
建立；冻结提交 `541c5db22e88990ca40096634ea29b340b5b1b5a`（检查、训练、评估全程）。
**RUN**：`results/phase10/v2_shear_run_20270101T101755Z/`。
**状态**：四折均完成冻结训练、验证集早停和统一 test 评估；未改 main、论文或旧 RUN，
未扩容、未调参，未读预测分数来选模。

**公开化说明**：检查、训练、评估在本地冻结提交 `541c5db22e88990ca40096634ea29b340b5b1b5a`
的代码上完成。公开分支按脱敏要求重写历史时，从 4 个派生 YAML 中只去掉了本地数据
绝对路径（`data.*` 四项），数值和其余配置未改；故 541 这个对象不再属于公开分支。
公开提交哈希见最终回报和 `git log -1`。复现时请将 `data.*` 指向自己的数据根。
原配置的 SHA-256 仍保留在 freeze JSON 中，功能性差异在
`docs/phase10/v2_shear_run_config.diff`。

## 0　结果摘要

1. **主指标（30–500 m、8 层、u/v）没有可分辨的整体变化。** 四折切变损失的
   主指标 G 分别为 31.92 / 36.27 / 31.10 / 21.21%，第 3 轮同折为
   31.38 / 36.56 / 30.63 / 22.54%。四折等权 G 30.13% 对 30.28%，
   ΔG = **−0.150 pp**（2 升 2 降）；24 h block bootstrap 的 95% 区间
   [−0.568, +0.254] 含 0。不能把这一轮说成水平风主指标提高。
2. **切变指标在四折全部提高。** 7 对切变（30–50 至 300–500 m）的 G：
   28.51 / 22.99 / 18.33 / 11.72%，第 3 轮同折为
   23.77 / 18.28 / 13.35 / 9.34%；折均值 16.18% → 20.39%，
   ΔG = **+4.203 pp**；四折 Δ = +4.746 / +4.710 / +4.979 / +2.378 pp，
   全部为正。95% block bootstrap 区间 [+3.705, +4.824]。
3. **不是每一对、每一折都提高。** 7 对折均 ΔG 为
   +6.986 / +6.986 / +3.488 / +2.845 / +1.675 / +0.158 / +0.399 pp，
   但 fold 4 的第 4–7 对分别 −0.112 / −0.650 / −0.710 / −0.857 pp。
   结果只能说这一种子、这四折、这次冻结运行下切变误差有平均改善，
   不能外推到未见的季节、地区或其他模型。
4. 这仍是在 **2020 年 7 月的数据、已经被先前轮次看过的同一批 test 小时**
   上做的内部对照；没有独立月份、独立 blind test，也没有额外随机种子。
   因此不宣称统计显著性、因果或业务泛化。block bootstrap 只描述这四折
   小时集合内的抽样波动。

## 1　冻结的改动与不变项

- 相对第 3 轮原训练，功能性差异只有两项：`data.return_agl_tables=True` 与
  `train.loss.v2_shear_weight=0.05`；逐行差异见
  `docs/phase10/v2_shear_run_config.diff`。新辅助项只加在训练前向的标量
  loss 内，原 `L1(pred, y1−y0)` 项、验证选模、早停和 fixed weight 均未改。
- 四折 tag 为 `p4_v2shear27to1_fold{1,2,3,4}`；其余训练设置与第 3 轮相同：
  seed 78269、batch 2、150 轮上限、验证全通道 L1 早停 patience 40、
  `use_amp=false`、同一网络/优化器/随机裁切。四折 split 与第 2 轮 D1 的
  `fold_file_hashes.csv` 一致，train/valid/test 为
  480/48/168、432/72/168、432/72/168、456/72/168 小时；test 每折 168 h。
- `156_phase10_v2_shear_run_check.py` 在训练前核过：配置差异、split 哈希、
  四折 loader 的样本数、AGL 表、固定相同 crop、`v2_shear_uv_valid` 全 True；
  `loaders.json` 与 `loaders_train.json` 逐字节一致。未据 test 挑轮。
- **自建项提醒**：d02→1 km 的 WRF 场是项目内模拟、不是实测；`v2_shear`
  的 7 对高度索引、每对误差归一化 0.01 s⁻¹ 和 0.02 s⁻¹ 的 loss 尺度均为
  项目自建口径；上一轮已单列 10–30 m 对，本轮 V2 loss 不含它。LES 与
  机场观测不在本轮训练/评估中使用。

## 2　主指标：方向不一致，均值几乎不变

所有数字来自 `v2_shear_run_fold_metrics.csv` 的同一批 `acc_agl/acc_y0`
累计量；`G = 100 × (1 − RMSE_model/RMSE_interp)`，按小时、8 层、u/v 的
平方误差汇总量计算，不是“先算每小时 G 再平均”。

| fold | 旧 G% | 新 G% | ΔG pp | 旧 RMSE | 新 RMSE |
|---:|---:|---:|---:|---:|---:|
| 1 | 31.378 | 31.920 | +0.543 | 1.0233 | 1.0152 |
| 2 | 36.557 | 36.272 | −0.285 | 0.9719 | 0.9762 |
| 3 | 30.632 | 31.095 | +0.463 | 1.0604 | 1.0533 |
| 4 | 22.536 | 21.214 | −1.321 | 1.2441 | 1.2654 |

ΔG 四折均值 −0.150 pp；2 升 2 降。24 h 日块、折内 7 天有放回重抽样
5,000 次（seed 42，折等权均值）的 95% 区间为 [−0.568, +0.254]，
`P(Δ≤0)=0.758`。因此主指标没有可分辨改善，也没有强证据说它变差。
`v2_shear_run_bootstrap.json` 保存了区间；bootstrap 只在已见 test 小时上
重抽样，不包含新天气或新月份的不确定性。

注意：`*_summary.json` 的 `main_rmse_vec` 字段是包含 10 m 的 9 层口径
（例如 fold 1 为 1.01317），**不是**这里沿用的第 3 轮 30–500 m 八层主
指标（fold 1 为 1.01522）；两者不能混用。

## 3　切变：四折同向，但非逐对普遍

7 对切变的累计量为 `acc_sh[:,1:8,0,*]` 与 `acc_sh_y0`；第 0 对
10–30 m 被排除在 V2 loss 之外，只作附带对照。四折 7 对切变 G：

| fold | 旧 G% | 新 G% | ΔG pp |
|---:|---:|---:|---:|
| 1 | 23.767 | 28.514 | +4.746 |
| 2 | 18.278 | 22.987 | +4.710 |
| 3 | 13.351 | 18.330 | +4.979 |
| 4 | 9.343 | 11.721 | +2.378 |

折均 16.184% → 20.388%（+4.203 pp），四折 Δ 全为正，bootstrap 95% 区间
[+3.705, +4.824]。逐对、逐折原始 RMSE/G 在 `v2_shear_run_pairs.csv`。
按照 7 对折均计：30–50 与 50–70 m 各 +6.986 pp，70–100 m +3.488，
100–150 m +2.845，150–200 m +1.675，200–300 m +0.158，
300–500 m +0.399。fold 4 的下半 4 对为负（−0.112 到 −0.857 pp），
所以“平均改善”不等于“每处都改善”。把 10–30 m 也并入时，8 对 G 由
52.25% 到 53.35%（+1.10 pp），这只是附带对照，不是本轮损失目标。

训练中 `v2_weight=0.05` 的辅助项由修好的 `V2ShearAuxLoss` 计算：它沿
U 东西、V 南北去交错邻点的实际端点追踪有效源，含 −1/−2 层和 10 m
权重，不使用非法表；其有效点判据和 1e−8/合法表的单测已在第 36 轮
通过，本轮没有改它。由于训练随机性存在，这是一个“新种子相同、配置
仅一处的独立重训”，不是同一 checkpoint 的消融。

## 4　训练、资源与预算

- 四折训练 start→end（UTC）：10:25:56→10:52:26、10:52:35→11:17:29、
  11:17:37→11:52:22、11:52:30→12:21:14；`Total elapsed` 分别
  26.498 / 24.900 / 34.746 / 28.734 min，合计 **114.878 min**。
- 最佳轮（valid L1 最小）：18 / 17 / 39 / 22；best valid loss：
  0.17459681 / 0.16184453 / 0.15910939 / 0.15494344；最后 epoch：
  58 / 57 / 79 / 62。四个 `model_loss_history.csv` 全有限，长度≤150，
  best epoch 与 `checkpoint.pth` 中 epoch 一致。训练曲线见
  `figures/v2_shear_run_loss_curves.png` 与同名源表 CSV。
- **预算**：`gpu_budget_start_epoch.txt` = 1798799025
  （2027-01-01 10:23:45 UTC），最后评估产物时间 1798806313.17
  （12:25:13 UTC）；实际墙钟 7,288.17 s = **121.47 min / 235 min
  (51.7%)**，余 113.53 min。单卡 NVIDIA RTX PRO 5000 Blackwell
  48,935 MiB；训练前队列为空，GPU 0% 利用。`peak_gpu_memory_MiB`
  本轮仍未记到训练日志中，`training_summary.csv` 标 `NA_not_logged`，
  不把 smoke 峰值当训练峰值。
- 训练结束后，四份 checkpoint SHA-256 写入 `checkpoints.sha256` 与
  `training.sha256`；四折 test 预测全部完成，每折 168 h，四折
  `budget_checks` 的 max closure 最大 9.10e−15（阈值 1e−12），
  `n_budget_rows=1344`、`n_region_rows=4032`、`n_profile_rows=13104`。
  `v2_shear_run_checks.json` 的 76 项自动检查全部为 True
  （含 168 h 对齐、n=11880、y0 相同、best epoch、budget counts/closure）。
- 四折评估日志墙钟为 46.14 / 49.18 / 45.93 / 45.48 s；没有读预测分数
  进行选模。评估前曾未设置 `PYTHON` 环境变量而 exit 127，设置后按同一
  命令重跑成功（未改数据与产物）。

## 5　限制

- 内部四折：同一 2020 年 7 月、同一批 test 小时，早前已查看过；无独立
  月/年、无 blind test、无新随机种子。
- 与第 3 轮的比较是两套已训练网络的配对结果；训练噪声和最佳轮不同，
  不能把全部差异严格归因于单个辅助项。bootstrap 仅重抽样四个 test 折内
  的 24 h 块（每折 7 天），不是对训练随机性的方差估计。
- 只验证了 27→1 km、seed 78269、v2 权重 0.05。没有改其余权重/跨度；
  没有把结果延伸到论文数字或新的观测锚定。
- 训练显存峰值未记录；smoke 的 0.91 GiB 不是训练峰值。路径、日志、
  checkpoint 与原始场不发布；本轮只提交脱敏汇总和脚本。

## 6　文件与数字追溯

主要文件：
`v2_shear_run_fold_metrics.csv`（4 行：`vec_*`、`shear7_*`、`shear8_*`、
模型 RMSE、y0 RMSE、best epoch、时间）、`v2_shear_run_pairs.csv`
（4×8 行）、`v2_shear_run_bootstrap.json`、`v2_shear_run_summary.json`、
`v2_shear_run_checks.json`、`training_summary.csv`、`training.sha256`、
`checkpoints.sha256`、`figures/v2_shear_run_loss_curves.{png,csv}`。
复现入口：`commands.sh`；脚本 `159_phase10_v2_shear_run_report.py`。

| 数字 | 文件:键 |
|---:|---|
| 31.378→31.920 pp、+0.543 等四折主指标 | `v2_shear_run_fold_metrics.csv`: `vec_G_old_pct/vec_G_new_pct/vec_delta_pp` 按 fold 行 |
| 30.276→30.126%、−0.150 pp | 同上，四行 `vec_G_*` 的均值（`v2_shear_run_summary.json`: `fold_means.vec_*`） |
| 16.184→20.388%、+4.203 pp | 同上，四行 `shear7_*` 的均值 |
| bootstrap 区间 [−0.568,+0.254]、[+3.705,+4.824] | `v2_shear_run_bootstrap.json`: `vec_delta_pp.ci95`、`shear7_delta_pp.ci95`（n=5000, seed42） |
| 7 对折均值 Δ | `v2_shear_run_pairs.csv` 按 `pair` 分组、`in_v2_shear_loss` 为真的 7 个均值 |
| 最佳轮 18/17/39/22、loss 0.17459681 等 | `training_summary.csv`: `best_epoch,best_loss`；`v2_shear_run_fold_metrics.csv` 同名列 |
| 总训练 114.878 min、121.47/235 min | `training_summary.csv`: `wall_minutes` 的四行和；`gpu_budget_start_epoch.txt` 与最后 eval 产物 mtime（UTC epoch 1798806313.17） |
| 76 项检查 / closure 9.10e−15 | `v2_shear_run_checks.json`: `n_checks,all_pass`；`fold*/test/budget_checks_json:max_abs_closure` |
