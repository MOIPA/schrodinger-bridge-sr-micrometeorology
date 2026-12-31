# Phase 10 B — 同一模型更换模拟参照（25 h，fold 4）

- **分支**：`experiment/phase10-les-reference`（来自 `origin/research/phase10-les-reference`，`b8e8bbc`）
- **冻结提交**：`0e38e80589dd1a85890011a116f30b396deb3dca`
- **RUN**：`results/phase10/les_reference_20261231T150214Z/`
- **状态**：完成冻结单的 25 h 参考替换与数值审计；未训练、未扩容，未改 main、论文、原工作树或旧 RUN。

B 项是看过月底误差后的**探索性**分析，保留第三轮 C1 的确认性检验与既有负结果。只有一个 2020-07 月；25 h 是第四折 test 的同一时段，不是独立天气或独立验证。所有 LES 聚合、垂直映射、共同掩码与分组均为项目自建，不是导师提供；LES 是模拟参照，不是实测。

## 0　先说未获支持的结果

1. **这个 25 h 窗口的主线水平风技巧很弱，换参照还会变号。** 30–500 m 池化风矢量 G 为：主线全域 **+2.12%**，共同子域 **−1.36%**，配套 d04 **+0.67%**，聚合 LES **−2.57%**。这与第三轮 4 折均值 30.28% 不是同一量级；不能把 25 h 的参照替换当作独立验证。
2. **切变退化在四个参照下都存在，但在 LES 上大幅减弱，且有逐对变号。** 30–500 m 池化切变 G 为 −2.46 / −3.90 / −1.94 / −1.12%（顺序为主线全域、共同子域、配套 d04、聚合 LES）。LES 的 70–100 m 为 **+0.01%**、100–150 m 为 **+0.35%**，方向与主线相反。结论只能是“对参照/子域敏感”，不能外推为普适的物理机制。
3. **即使两端风都改善，层间切变也可以变差。** 在“两端 D>0”的小时×层对中，切变同时变差的比例从主线全域 82/111（73.9%）到共同子域 58/68（85.3%）、配套 d04 54/88（61.4%）、LES 17/36（47.2%）；1% 相对 MSE 门槛后为 74/108、53/67、47/83、14/33。数量本身是主要结果，不能用平均 G 掩盖。
4. **严格原判据下多处数值“不通过”。** 新正式推理与原 test 的累计量逐值完全一致（RMSE 与余弦差均为 0），但“同次 diag 对累计量”等比较在冻结的 rtol=1e−10、atol=1e−12、余弦 <1e−8 判据下大量 fail（见第 5 节）。没有改判据，也没有把这些比较写成通过。

## 1　范围、参照和固定量

- 时间：**2020-07-30 01:00–07-31 01:00 UTC 含两端 25 个整点**；25 h 全在第四折 test 内，未与 7 月 25–29 日拼接。
- 固定：第四折 B0 与预测（模型权重 `f7dd330a…`，与第三轮一致）。只更换参照。
- 四个必需参照：
  1. `main_full`：主线 d04 全域同一时段（99×120）；
  2. `main_common`：主线 d04 逐时双线性到 784 个 LES 块心；
  3. `paired_d04`：0730 `meso-myj` d04（99×120，与主线同一区域网格）；
  4. `les_agg`：0730 `les_100m-myj` 先逐柱垂直映射、再 9×9 完整块算术平均到 28×28 块心。
- 另有 `main_common_nearest` 敏感性：直接把 784 个块心最近的主线原生格点取出，不做双线性。它与 `main_common` 的 G 相差不超过 0.002 pp（切变）与 0.0001 pp（风），不改变任何结论。
- 所有几何、AGL 表、块平均和掩码均为项目自建。时间边界按 `Times` 逐时核对，逐帧一致后才计算。

## 2　预检、方向、几何与垂直映射

- 预检：无该账号 Slurm 作业；单卡 RTX PRO 5000 Blackwell 48,935 MiB 空闲（利用率 0%）；16 CPU、373 GB 内存（361 GB 可用）；本地授权盘约 22 TB。四份权重为普通文件、各 908 MB，SHA-256 与第三轮 `checkpoints.sha256` 一致；本轮仅做推理。
- 投影 `map_proj=3`，TRUELAT1=TRUELAT2=30，STAND_LON=113。主线 d04 `COSALPHA≡1`、`SINALPHA≡−0`（三个嵌套域同），配套 d04 同样如此；grid-relative 方向即 earth-relative，无需再旋转。单位 m/s。
- 主线 d04 的取值范围：lat 22.02617–22.96655，lon 113.50372–114.73967；784 个 LES 块心 lat 22.49714–22.75599，lon 113.78416–114.06458。块心唯一映射到 28×28 的 784 个原生格点，bbox 为行 49–76、列 27–54；投影后最近格点距离中位数 1.33 m、最大 3.05 m。块心与主线格心并不逐点重合，因此 `main_common` 用平面双线性，另用最近格点作敏感性。
- **主线 AGL 复核**（`PHB/g−HGT` 自算）：主指标 30–500 m 的 8 个目标层 index 与主线静态 `agl_idx_mass` 完全一致；插值权重最大绝对差 4.77e−7；由原始 fine 场重插 truth 的 4,752,000 个值最大差 2.86e−6。全 8 层无 10 m anchor（0 格点低首层）。
- **LES 高度**：`U/V` 均为 stagger，先水平去交错；用逐时 `PHB/g−HGT` 的界面均值得到质量层高度（不用静态时间平均表）。0730 逐时高度与 sidequest 的 0713 静态 `zagl_mass_fine` 表相比：前 11 层最大差 8.67 m，全部 40 层最大差 **59.38 m**（在第 39 层、不参与 30–500 m 目标插值）。实际插值用 0730 逐时高度；静态表只用于比较。
- **垂直映射**：对 `paired_d04` 与 `les_agg` 都先在每个柱上做同一套 AGL 插值（目标 30/50/70/100/150/200/300/500 m），再对 LES 做 9×9 完整块算术平均。无非外推 anchor；没有缺失层。`les_reference_coverage.csv` 的每层覆盖为 784（共同子域/LES）或 11,880（全域）；25 帧全部存在，无缺帧、无全 NaN 场。
- 关键检查：`all_levels_finite=true`；`main_full_n_min=11880`、`main_common_n_min=784`、`paired_n_min=11880`、`les_agg_n_min=784`；`les_frames=25`。

## 3　B0 与预测的数值身份检查

`145_phase10_les_reference_identity.py` 只读旧 RUN 与新 RUN 的 diag/累计量，不写原 RUN。

- 新正式推理：fold 1–3 各 `--max_frames 2`（loader 每个 batch=2 h，实际就是 2 h）；fold 4 保留原 168 h 和原 batch 顺序。没有用 `--only_stamps` 生成正式批量。
- **新正式推理的累计量 vs 原 test 累计量**：可比的 174 h（3×2 + 168 h）共 1,392 个 RMSE 检查、1,218 个余弦检查，全部**逐值相等，差为 0**。这满足“新正式推理相对原 test 风/切变 RMSE 相对差超过 1e−4 才停止”的停止线；未触发中止。
- **同次 diag vs 同次累计量**：RMSE 1,392 项中 1,389 项 fail（最大 abs 1.14e−7，最大相对 6.07e−8）；余弦 1,218 项中 107 项 fail（最大 abs 4.67e−8）。这说明 float32 下“直接按场算”和“先累计再开方”不是逐位相等，不能写成数值完全通过。
- **旧单帧 direct diag vs 同次累计量**：RMSE 32/32 fail（最大相对 4.59e−8）；余弦 28 项中 4 项 fail（最大 abs 2.79e−8）。
- **旧单帧累计量 vs 旧 test 累计量**：RMSE 32/32 fail（最大相对 6.69e−6）；余弦 28 项中 26 项 fail（最大 abs 3.68e−6）。
- **新 batch diag vs 旧单帧 diag**：RMSE 32/32 fail（最大相对 6.69e−6）；余弦 26/28 fail。单帧和正式批量的批量上下文造成的是 ~1e−8 到 ~1e−6 的差，不是数据集/权重错误。
- **float64 恒等式独立检查**：同一帧直接内积 vs 由 e、s 的公式计算结果，4 项全过，最大差 4.44e−16。
- 原 140 的 rtol=1e−10、atol=1e−12 与余弦 1e−8 均未更改；“fail_strict”是未通过 `np.isclose` 的数量，不是重判后的通过数。全部明细见 `identity/les_reference_identity_summary.csv` 及 2,880+2,520 行逐项 CSV；聚合见 `identity/les_reference_identity_aggregate.csv`。

## 4　结果：G、层对与计数

### 4.1 30–500 m 池化

| 参照 | 每层每时 n | 风矢量 G (%) | 切变 G (%) |
|---|---:|---:|---:|
| main_full | 11,880 | +2.12 | −2.46 |
| main_common | 784 | −1.36 | −3.90 |
| main_common_nearest | 784 | −1.36 | −3.90 |
| paired_d04 | 11,880 | +0.67 | −1.94 |
| les_agg | 784 | −2.57 | −1.12 |

G=100×(1−sqrt(模型 SSE 总和/B0 SSE 总和))，先按 n 汇总 SSE 再开方（不是平均逐时 G）。四个必需参照的 32 个层×参照组合中，若干层 G 为负（main_full 0/8 层、main_common 7/8、paired 3/8、les 8/8）；因此水平风的“正收益”也只在这个窗口的特定子域成立。

### 4.2 七个层对的切变 G (%)

| 层对 (m) | main_full | main_common | paired_d04 | les_agg |
|---|---:|---:|---:|---:|
| 30–50 | −1.47 | −5.24 | −0.63 | −1.66 |
| 50–70 | −1.47 | −5.24 | −0.63 | −1.66 |
| 70–100 | −1.77 | −2.22 | −1.35 | +0.01 |
| 100–150 | −2.26 | −2.17 | −2.27 | +0.35 |
| 150–200 | −3.58 | −2.86 | −3.72 | −0.68 |
| 200–300 | −5.42 | −4.13 | −5.06 | −1.69 |
| 300–500 | −5.65 | −3.84 | −4.80 | −1.67 |

- 100–500 m 四对池化：main_full −3.99，main_common −3.18，paired −3.81，les −0.75%。
- 30–100 m 三对池化：main_full −1.54，main_common −4.44，paired −0.80，les −1.31%。
- 30–50 与 50–70 的 G 到两位小数近似相等，这是本 25 h 场的事实；两对仍分别保留在逐时文件中。
- 逐层 G 的范围：main_full −12.85 到 +14.86%、main_common −20.25 到 +14.49%、paired −10.78 到 +14.52%、les −33.52 到 +9.85%。极端负值出现在 200–500 m，具体逐层逐时见 `les_reference_hourly_level.csv`；不做格点显著性检验。

### 4.3 共同改善与切变变差计数

池化 G 是“总 SSE 之比”，可能掩盖逐时逐对的相反证据。因此同时报告：

| 参照 | 两端 D>0 的 n_both_improve | 其中切变 D<0 | 1% 门槛下两端改善 | 其中切变 D<0 |
|---|---:|---:|---:|---:|
| main_full | 111 | 82 | 108 | 74 |
| main_common | 68 | 58 | 67 | 53 |
| paired_d04 | 88 | 54 | 83 | 47 |
| les_agg | 36 | 17 | 33 | 14 |

总数：每个参照 175 个“小时×层对”（25 h×7 对）。`main_full` 的 n_obs=2,079,000；`main_common`/`les_agg` 的 n_obs=137,200；`paired_d04` 为 2,079,000。计数在 `les_reference_counts_overall.csv` 与 `les_reference_counts_by_pair.csv`；逐对 n 也逐行给出。1% 门槛是相对 MSE 的相对变化，不改 G 的主定义。

## 5　解释边界

- 该 25 h 的样本量小（25 h×7 层对），且仍是**看过月底误差后的探索性分析**（来自审阅的 25 h 建议）；无独立月份、无独立天气、无盲测。
- 参照替换改变本窗口的主线 G（风从 +2% 变到 −1.4%、切变从 −2.5% 变到 −1.1%），说明“更换模拟参照”本身是结论敏感性的来源之一。它不否定第三轮 C1 的原始检验、也不替代既有验收；不能写成“模型优越性”。
- 结果不能外推到实测。LES 在本项目中是模拟输出（self-built），不是观测；0730 的 LES 只选 100 m myj 一路，未做多 LES 成员。块平均是 9×9 完整块算术平均，未做质量加权。
- 缺少逐时切变高层的独立误差分解；不做因果解释。切变 G 为正/负是损失差，不等于对动力过程有解释力。
- 无缺失层需填：所有参照的 8 个目标层覆盖均为 100%（784/11880 点）。没有任何层用外推补齐。

## 6　交付与复现

| 文件 | 内容 |
|---|---|
| `reference/les_reference_hourly_level.csv` | 5 refs ×25 h×8 层：n、B0/模型 SSE、D_wind、G_wind、域均误差向量、去均 SSE、场标准差 |
| `reference/les_reference_hourly_pair.csv` | 5 refs ×25 h×7 对：n、dz、切变 SSE、D_shear、G_shear、域均误差向量等 |
| `reference/les_reference_level_summary.csv` / `..._pair_summary.csv` / `..._pool_summary.csv` / `..._pool_summary_wind.csv` | 逐层/逐对/三档池化（切变与风矢量） |
| `reference/les_reference_counts_*.csv` | 两端改善/切变变差与 1% 门槛计数 |
| `reference/les_reference_geometry.json`, `..._checks.json`, `..._coverage.csv` | 几何、覆盖和有限性检查 |
| `identity/les_reference_identity_summary.csv` 等 | 冻结阈值下的 1,392/1,218 项身份检查与 40 行聚合 |
| `scripts/outline/145_phase10_les_reference_identity.py`, `146_phase10_les_reference_compare.py` | 身份审计与参照替换 |
| `docs/phase10/les_reference_freeze.md`, `les_reference_execution.md` | 冻结单与预检/执行记录 |
| `commands.sh`, `manifest.json` | 复现入口与文件哈希 |

复现命令见 RUN 根的 `commands.sh`；需要先把 5 个数据路径设为环境变量（不写死在仓库里）并设置 `$PYTHON`。推理使用 `84_ensemble_eval.py` 的冻结参数；只有 fold 1–3 的 `--max_frames 2`，fold 4 保留 168 h。逐步命令与预检见 `les_reference_execution.md`。

**不上传**：任何原始逐格场（`diag/*.npz`、perhour 原始场）、权重、完整日志、私有路径。RUN 在服务器上保留 460 MB（含 diagnostics）；本地只提交汇总 CSV/JSON 与本报告。`manifest.json` 只列实际进入该分支的脱敏文件。
