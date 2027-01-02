# 第44轮：V3-B4 固定分区空间诊断报告

> 初稿 v1 · 2027-01-02 · 数字来源：`results/phase10/v3_spatial_20270102T082055Z/`

## 0. 范围与设定

本轮用**同一批固定预测**做后验分区诊断：数据是第3轮四折 test 的 672 个 UTC 小时
（2020-07-04 00 至 2020-07-31 23，每折 168 h），每小时 11 880 个 30–500 m 质量格点；
每小时每格点的预测、真值与 B0 固定，不再训练、不更新权重、不调参。R3 为第3轮模型，
V2 为第35轮加入切变辅助项的模型；两模型的四折 checkpoint 哈希均写入
`v3_spatial_partition_freeze.json:weights_sha256`。本轮使用第43轮的动态 AGL 高度表作
评分口径（`v3_spatial_partition_freeze.json:rules.dyn`），不把动态表用于训练或选模。

**自建分区**：`water_fine` 与 `hgt_fine` 来自项目自建的 `statics.npz`，不是导师提供
的数据。本轮按预先固定的口径把 11 880 个格点分成不重叠的三组：
water = `water_fine ≥ 0.5`；陆地 lowland/highland 以陆地自身 `hgt_fine` 中位数
45.9559440612793 m 分开（lowland: ≤ 中位；highland: > 中位；无相等样本）；land =
lowland∪highland，all 为全集。三组的大小为 6030 / 2925 / 2925（land 5850，all 11 880）。
阈值、组大小、完整 mask SHA-256 和冻结输入哈希见
`v3_spatial_partition_freeze.json:partitions`。分区只描述“在哪里”，不是外因，也不是
对模型做分区训练；同一格点在所有方法间使用同一分区与同一分母。

## 1. 指标定义

- `wind_8h`：30, 50, 70, 100, 150, 200, 300, 500 m 共 8 个高度的矢量风误差；
  `wind_500` 单独报 500 m。`wind_30` 等为逐高度诊断。RMSE 一律
  `sqrt(ΣSSE / Σn)`，其中 n 是该 scope×group 的全部格点-小时-高度计数。
- `adj7`：30–50, 50–70, 70–100, 100–150, 150–200, 200–300, 300–500 m 共
  6 个相邻层对外的 7 对切变误差；`six_direct` 用 30–70 m 的直接两个层级差
  `((e_u70−e_u30)/40)^2+((e_v70−e_v30)/40)^2` 替代 30–50 与 50–70 两个直接层段，
  再加 70–100 至 300–500 的 5 对；`70_500` 只用 70–100 至 300–500 的 3 对；
  `direct30_70` 与 `shear_300_500` 为单项。§7 的最低下两层耦合问题决定了
  这里不能把 `adj7` 当作 7 个完全独立的层对证据。
- `pct_V2_vs_R3 = 100×(RMSE_V2/RMSE_R3−1)`；负表示 V2 的 RMSE 更低。
  `pct_R3_vs_B0` 同此定义；`sse_R3_minus_V2` 是 SSE 的**有符号**差，
  正表示 V2 的 SSE 更低。`effects.csv` 的行按
  `scope × group × metric` 共 700 行；`summary.csv` 为对应的 B0/R3/V2 三方法长表
  （2100 行）。scope 为 all672、fold1–4、last48（最后 48 h）与 drop_last2（去掉最后两天）。

## 2. 冻结、完整性与对账

- 推理前冻结脚本/权重/分区哈希；`v3_spatial_partition_freeze.json:script_sha256` 与
  当前 `167_phase10_v3_spatial.py` 的 SHA-256 一致（629b45444df5555f7ee2681ca1addf10abe29a5498ffc90686cc99d89392fa00）。
- 一次完整 GPU 前向的 meta：`n_forward_calls=672`，`n_weight_updates=0`，
  `elapsed_s=84.33`（预算 1800 s），peak GPU alloc 1.338 GB；设备 NVIDIA RTX PRO
  5000 Blackwell。没有训练、反向传播或权重写入。
- `v3_spatial_checks.json` 的 **106 个布尔检查全为 true**。分区计数、水体与陆地无重叠、
  land=lowland+highland、all=water+lowland+highland 均通过；`n_idx_changed_8_total
  = 7939813`，正确分母 672×11 880×8 = 63 866 880，`frac_idx_changed_8=0.1243181599`。
  与第43轮一致：四折/小时排序相同、truth/B0 的 hash 各 672 个唯一值、三方法 hash 齐全；
  B0 在两个模型之间完全相同。逐时组加和闭合的最大绝对 SSE 差：wind 1.46e−11，
  shear 2.18e−14，direct 2.22e−16（全 672 h、三组→all 与 low+high→land 两种分解）。
- 与第43轮动态表逐时对比：wind 的 SSE 最大绝对差 0.00874353、最大相对差 1.757e−7；
  shear 相对差 3.59e−9，direct 1.54e−7；`n` 全部精确相同。绝对 1e−6 会把浮点累加的
  wind 差异误报为不一致；改用相对 1e−6 并在同一预算内重跑后三类逐时标志均 true。该重跑
  的 `elapsed_s=84.33`，两次合计约 168.7 s，仍远低于 1800 s。
- 主要检查文件：`v3_spatial_checks.json`（106 条）、`v3_spatial_hourly_checks.csv`
  （672 行，含每时 wind/shear/direct 匹配标志与 hash）。`v3_spatial_meta.json`
  记录了本轮预算和零权重更新。

## 3. 全时段结果（all672，all）

| 指标 | RMSE R3 | RMSE V2 | pct_V2_vs_R3 | pct_R3_vs_B0 |
|---|---:|---:|---:|---:|
| wind_8h | 1.086773 | 1.090325 | +0.327% | −29.996% |
| wind_300 | 0.983922 | 0.984070 | +0.015% | −26.829% |
| wind_500 | 0.913057 | 0.919680 | +0.725% | −18.680% |
| adj7 | 0.006118 | 0.005803 | −5.145% | −15.753% |
| 70_500 | 0.005220 | 0.005107 | −2.183% | −13.094% |
| six_direct | 0.005724 | 0.005491 | −4.066% | −14.822% |
| direct30_70 | 0.007767 | 0.007110 | −8.463% | −18.376% |
| shear_300_500 | 0.004638 | 0.004630 | −0.185% | −12.879% |

- **风场**：V2 没有在八层合成或 500 m 上超过 R3；全时段八层风 RMSE 由 1.086773 升至
  1.090325（+0.327%），500 m 由 0.913057 升至 0.919680（+0.725%），300 m 几乎不变
  （+0.015%）。B0 为 1.552453（八层），R3 比 B0 改善 29.996%。分区后八层风的
  pct_V2_vs_R3 为 water +0.169%、lowland +0.806%、highland +0.051%、land +0.408%，
  **没有分区出现 V2 风场优于 R3**；500 m 只在 lowland 略负（−0.175%），水体和
  highland 为正（+1.418%、+0.883%）。
- **切变**：V2 的改善集中在较低层段。all 组 adj7 由 0.006118 降到 0.005803
  （−5.145%，SSE 差 +209.700），six_direct −4.066%，direct30_70 −8.463%，70_500
  −2.183%，而 shear_300_500 仅 −0.185%（0.004638→0.004630，SSE 差 +0.635）。
  因此不能把改善概括成“所有高度切变都改善”，也不能把 30–70 的低层改善外推到
  300–500 m。
- **分区**：adj7 的 V2 相对 R3 改善在 water −4.117%、lowland −5.421%、
  highland −6.085%、land −5.782%，三组方向一致且 highland 最大；70_500 为 water
  −1.275%、lowland −3.232%、highland −2.497%；direct30_70 为 water −7.979%、
  lowland −7.615%、highland −9.632%。这里是固定分区上的描述性对比，不能据此
  推断地形/水体因果，也没有置信区间。
- **时间稳定性**：all 组 adj7 的 V2 相对 R3 在四折为 −6.599/−6.119/−6.124/−2.936%，
  last48 −3.034%，drop_last2 −5.417%，方向均一致；同组 wind_8h 为
  −0.779/+0.456/−0.736/+1.749%（四折），last48 +3.678%，drop_last2 −0.144%，
  方向不稳定。最后 48 h 中 R3 的 adj7 反而比 B0 差（pct_R3_vs_B0=+1.875%），
  同时 V2 仍比 R3 低 3.034%；70_500 的 last48 为 pct_V2_vs_R3=+1.642%。末段是
  独立的困难时段，但样本只有 48 h，且这是同一测试月的后验切片。

## 4. 对第43轮的错误更正

第43轮报告写“8 层中约 99.45% 的层对索引发生变化”，分母漏乘了 8 个高度
（用了 672×11 880，而应为 672×11 880×8）。按同一计数
`n_idx_changed_8_total=7 939 813`，正确比例为 **12.4318%**（63 866 880 为分母）；
检查项 `v3_spatial_checks.json:round43_denominator_missing_factor` 明确记 8。
逐高度：300 m 有 3 457 个变化（0.0433%），500 m 有 7 936 356 个（99.4112%），
其余 6 个高度 0 个变化。故“500 m 几乎总是改索引、其余六层不变”的定性结论保留；
“99.45%”这个数值撤回，以本轮更正为准。本轮不修改第43轮原始文件与旧运行。

## 5. 限制

1. 分区阈值（0.5 的水体比例、陆地 hgt 中位数）是**本轮自建**的后验诊断口径，语义上
   不是 WRF 的 land-use 分类本身；hgt 中位数为 45.9559440612793 m。阈值未用分数调。
2. 只有 2020-07 的 672 个 test 小时（同一月、同一折切分）；`last48`、`drop_last2`
   与按折切片是事后查看，没有独立重采样或置信区间，不能外推到别的月份/季节。
3. 结果只适用于既有权重和动态高度表；不是重新训练、不是新模型选择。V2 的全局风场
   略差于 R3，切变改善与 300–500 m 的近零差同时存在，不能只报后者。
4. 30–70 m 的最低两层插值存在共享括逼/高度权重耦合的既有问题（第41、42轮背景）；
   本轮逐对与 grouped 指标已经报告，但不能把它们当作彼此独立的统计证据。
5. 本轮未读取论文、未按测试分数挑窗口或改阈值；未做额外调参；未评估结果显著性。

## 6. 复现与文件

- 主脚本：`scripts/outline/167_phase10_v3_spatial.py`；回归测试：
  `tests/test_phase10_v3_spatial.py`（7 项通过，输出一致性与分母/符号检查）。
- 结果目录：`results/phase10/v3_spatial_20270102T082055Z/`；输入、冻结哈希和命令行见
  `commands.sh` 的 Round 44 段（仅环境变量，无服务器私有路径）。`v3_spatial_checks.json`
  共 106 条布尔项全 true；`v3_spatial_effects.csv` 700 行，按 `scope×group×metric`
  可查到上表全部数；`v3_spatial_summary.csv` 为 2100 行长表；每小时文件是
  `v3_spatial_hourly_{wind,shear,direct30-70}.csv`。

## 7. 数字追溯清单

- 5 组成绩 6030/2925/2925/5850/11880；land 中位 45.9559440612793；阈值 0.5；mask 哈希：
  `v3_spatial_partition_freeze.json:partitions.group_sizes`、`land_hgt_median_m`、
  `water_threshold`、`group_mask_sha256`。
- 106 个检查、n_forward_calls=672、n_weight_updates=0、elapsed_s=84.33、预算 1800、
  peak GPU 内存 1 338 471 936 B：`v3_spatial_checks.json` 键的布尔总数；
  `v3_spatial_meta.json:n_forward_calls/n_weight_updates/elapsed_s/budget_seconds/peak_gpu_alloc_bytes`。
- 8 层计数 63 866 880、adj7 55 883 520、six_direct 47 900 160、direct30_70 7 983 360：
  `v3_spatial_effects.csv` 中 scope=all672,group=all 对应行的 `n` 列。
- 1.086773/1.090325/0.3269%、0.913057/0.919680/0.7253%、0.006118/0.005803/−5.1447%：
  `v3_spatial_effects.csv`（all672,all,wind_8h 与 wind_500、adj7）的 `rmse_R3`、
  `rmse_V2`、`pct_V2_vs_R3` 列；分组的 ±% 同表 group 列。
- −29.996%（R3 对 B0 八层风）、−15.753%（adj7）、−13.094%（70_500）、−18.376%
  （direct30_70）：`v3_spatial_effects.csv:pct_R3_vs_B0`。
- 分区 adj7 −4.117/−5.421/−6.085/−5.782%，fold 序列 −6.599/−6.119/−6.124/−2.936%，
  last48 −3.034%，drop_last2 −5.417%：`v3_spatial_effects.csv` 的
  `scope/group/metric` 筛选行及 `pct_V2_vs_R3` 列。
- 3 457、7 936 356、7 939 813、63 866 880、12.4318%：
  `v3_spatial_height_index_changes.csv:n_changed`（300/500 m 行）与
  `v3_spatial_checks.json:n_idx_changed_8_total/n_idx_changed_8_denominator/frac_idx_changed_8`；
  `round43_denominator_missing_factor=8`。
- 0.00874353、1.757e−7、3.59e−9、1.54e−7、1.46e−11、2.18e−14、2.22e−16：
  `v3_spatial_checks.json` 的 `r43_wind_max_abs_sse`、`r43_*_max_rel_sse` 与
  `closure_*_max_abs_sse` 键。
