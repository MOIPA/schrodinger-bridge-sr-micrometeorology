# Phase 10 B 项 CPU 勘误报告：Mercator 四点映射、同掩码参照集与身份重查

- **分支**：`experiment/phase10-les-reference-fix`（基线 `origin/research/phase10-les-reference-audit` 的 `5930c9d`）
- **结果目录**：`results/phase10/les_reference_fix_20261231T165500Z/`
- **性质**：只读复用既有 WRF 输出、旧 RUN 的诊断/累计量与旧 145 逐项表；**无训练、无推理、无扩容**。未修改 main、论文、原工作树、旧 RUN 或旧 145 文件。
- **逐时窗口**：2020-07-30 01:00–2020-07-31 01:00 UTC，含两端共 25 个整点。
- **自建项说明**：共同 28×28 掩码、9×9 LES 块聚合、Mercator 块心与四点双线性权重、逐时 AGL 插值及表中的分层/阈值/池化均为项目自行构建，不是导师提供；LES 是模拟参照，不是实测。

## 0　摘要

1. **几何已按 WRF MAP_PROJ=3 的 Mercator 定义重做。** 9×9 块的块心取块内投影坐标的平均，再倒回经纬度；主线与配套 d04 分别计算格心分数索引和四点双线性权重。线性格距均值为 1000.000/1000.006 m，同格横/纵向最大起伏 0.735/2.154 m。块心平面坐标重建最大偏差 1.117 m，权重和恒为 1，最近格点距离中位数 1.086 m。常数与 x、y 线性项测试误差 ≤1.051 m；x·y 混合项绝对差 8.63×10⁵ m²，但相对最大 |x·y| 仅 3.74×10⁻⁶，不能按绝对量宣称“通过”，是网格非严格等距造成的近似残差。
2. **改正几何并统一掩码后，全部带宽/参照的旧-新 G 差都 <0.0005 个百分点（最大 0.000459 pp，来自 main_common 30–100 的切变；30–500 m 内最大 0.000400 pp，来自 les_agg 的风；共 12 个参照×带宽行，见 §3）。** 正负号格局未变：风矢量 G 为 main_full **+2.120%**、main_common **−1.356%**、paired_common **−2.278%**（新）、paired_full **+0.667%**、les_agg **−2.569%**；切变 G 为 −2.459/−3.902/−3.764/−1.943/−1.123%。因此旧稿中“参照/空间支持改变时主风收益变号”的结论仍在；但几何描述必须改用本报告的 Mercator 四点双线性版本，不能沿用 146 的 LCC+Delaunay 叙述。
3. **同域三个参照（main_common、paired_common、les_agg）现在严格共用同一 28×28 有效掩码、同一 B0 和同一预测。** 有效点数 156,800=25×8×784（完整区 2,376,000=25×8×11,880），所有层覆盖率 1.0。`paired_common` 是旧 B 没有的新同域对照，不能拿旧 `paired_d04`（全域）与 784 点表直接串接。
4. **145 的余弦逐项标签确有错判，但旧的 summary 失败计数原本就是对的。** 按冻结的 |a−b|<10⁻⁸ 重算：2,520 项余弦中通过 2,357、失败 163；旧逐项 `pass_strict` 用 `np.isclose` 只有 1,335 通过。旧 summary 的 `fail_strict` 合计同为 163，且五组逐组吻合；原 1,218 项“新正式累计量 vs 旧 test 累计量”余弦差仍为 0。RMSE 仍使用原 rtol=10⁻¹⁰、atol=10⁻¹²（2,880 项，1,395 通过 / 1,485 失败），未改判据。
5. **补上 `acc_sh` / `acc_sh_y0` 的原判据检查。** 174 h×7 对共 1,218 项：`acc_sh` 按绝对差 <10⁻⁸ 全部通过，但原 `np.isclose(rtol=10⁻¹⁰, atol=10⁻¹²)` 仍失败 323 项（最大绝对差 1.0005×10⁻¹¹、最大相对差 1.36×10⁻⁹）；`acc_sh_y0` 失败 316 项（最大绝对差 1.065×10⁻¹¹、最大相对差 1.16×10⁻⁹）。逐折首帧直接切变在 28 项中失败 3 项（最大 2.689×10⁻⁸；y0 同 3/28，最大 1.650×10⁻⁸）。失败判据未放宽，旧失败保留。
6. **没有新增科学结论。** 本次只纠正算法/判据并给出一致口径的可复查汇总；25 h 只有一个天气个例，LES 是模拟参照；所有结论限于这份 25 h 的诊断对照，不是独立验证、不是观测验证。

## 1　范围与固定量

- 固定第四折 B0、固定预测和 25 个原定整点不动；先逐时核对 `Times`、`ITIMESTEP`、网格、角度和高度，再做任何统计。
- 五个参照：`main_full`（主线 d04 全域 99×120）、`main_common`（主线双线性到 28×28 块）、`paired_common`（0730 配套 d04 同法到 28×28，新增）、`paired_full`（0730 配套 d04 全域，对应旧 `paired_d04`）、`les_agg`（0730 LES 100 m 先逐柱插到 8 层，再 9×9 块平均）。
- 同域三表（main_common / paired_common / les_agg）用同一个掩码数组；main_full / paired_full 单列作全域对照，不混入同域表。

## 2　逐时几何、垂直映射与掩码核验

### 2.1 文件与时间

`les_reference_fix_geometry_hourly.csv` 有 75 行（3 源×25 h）。三源每整点均有数据；`time_exact` 全部为 True。主线和配套每文件 `Time=6`（10 min），LES 每文件 `Time=60`（1 min）。最后一个 01 UTC 文件也存在。逐时 ITIMESTEP 首值严格递增：主线 70314→105152，配套 69992→104482，LES 36000→900000；无回退、无缺帧。为核重启，逐文件读了三源各 25 个文件的全局 `SIMULATION_START_DATE`：分别只有 1 个唯一值（主线/配对准 2020-07-28 00:00:00，LES 为 2020-07-30 00:00:00），未见新起报时间。这只能说明“未发现重启证据”，不能严格排除一切续算方式；本次未读取 namelist，正文不写“已证明无重启”。三源属性另见 `les_reference_fix_projection_attrs.csv`：`MAP_PROJ=3`、`TRUELAT1=TRUELAT2=30`、`STAND_LON=113`、`MOAD_CEN_LAT=22.999992`，各源 25 个文件的 `SIMULATION_START_DATE` 各自唯一。

### 2.2 网格与角度

- 主线 d04 的 XLAT 22.026169–22.966545、XLONG 113.503723–114.739670；配套 d04 与主线的 XLAT/XLONG **逐值相等**（最大差 0），投影/嵌套属性和这些坐标参数也一致。块心由 9×9 块内 Mercator x、y 分别平均后反算，范围 lat 22.497143–22.755985、lon 113.784150–114.064574。同一 wrfout 经纬度下，投影平均块心与直接经纬度算术平均的块心最大只差 0.00308 m（`block_centre_proj_vs_latlon_mean_max_m`）；旧 146 的块心来自 0713 静态 float32 经纬度，不是这个比较对象，不能把 0.003 m 当新旧块心差。
- 本分支 0730 的主线 wrfout **没有** `COSALPHA`/`SINALPHA` 变量（不是 1/−0 的存储值）；配套 d04 与 LES 有，且分别为 1、−0.0。`MAP_PROJ=3` 是 north-up 的 Mercator，没有网格旋转，因而不做旋转是可以从投影与配套角度变量共同核对的结果。旧报告“主线 d04 COSALPHA≡1”的文字不能沿用，本报告按读取到的事实记录。

### 2.3 高度

- 主线 AGL：8 个目标层（30/50/70/100/150/200/300/500 m，AGL）的 index 与静态 `agl_idx_mass` 完全一致；与 `build_agl_table` 复算的最大权重差 4.77×10⁻⁷；从原始 fine 场重插 truth 的 4,752,000 个值最大绝对差 2.28×10⁻⁶。未据此外推。
- 配套：不再回退 0713 静态时间表，改用 0730 当日 d04 wrfout 的 PHB/HGT 重建；与 sidequest 静态 `zagl_mass_coarse` 的最大差 6.10×10⁻⁵ m（小于数值噪声范围）。回算缓存 `c_lesmyj` 的 u、v 与当日重建原始场逐位相同（max abs diff=0）。
- LES：逐时 PHB/g 与 HGT 求边界高度并取层中值；与 sidequest 0713 静态表相比前 11 层最大差 8.67 m、全 40 层最大差 59.38 m（均在 30–500 m 目标层之外，仅作历史差异报告）；0 个低于 anchor 的有效点。
- 插值顺序保持冻结：每个柱先垂直插值到 8 个目标 AGL，再做 LES 9×9 平均/主线-配套的水平映射。所有差分、平方和累计在 float64 下执行。

### 2.4 Mercator 四点双线性

用 WRF MAP_PROJ=3 的 Mercator 参数：`s=cos(lat_ts)`、`x=R·s·Δλ`、`y=R·s·ln(tan(π/4+φ/2))`（R=6370000，lat_ts=30，lon0=113），对 9×9 块的投影坐标平均得 784 个块心，再对主线与配套各自做分数索引 j/i 和四点权重。

| 检查 | 数值 |
|---|---:|
| dx 均值 / 逐列起伏 max−min | 1000.000453 m / 0.734577 m |
| dy 均值 / 逐行起伏 max−min | 1000.006416 m / 2.153642 m |
| 权重和最小、最大 | 1.0, 1.0 |
| 权重最小、最大 | 1.211×10⁻⁷, 0.998727 |
| 重建 x、y 的最大绝对偏差 | 0.3765 m, 1.0511 m |
| 重建平面最大偏差的 norm | 1.1165 m |
| 最近格点距离 min / median / max | 0.2623 / 1.0857 / 1.8338 m |
| 最近格点唯一数 | 784（无共享） |
| 分数列 / 行范围 | 27.00019–54.00014 / 48.99867–75.99860 |
| 常数项 test max abs | 0 |
| 线性 x / y test max abs | 0.3765 / 1.0511 m |
| x·y 混合项 max abs / 相对最大乘积 | 863,271.544 m² / 3.7415×10⁻⁶ |

网格间距有约 0.73/2.15 m 的逐格起伏，因此用平均间距定义的分数索引并非精确等距坐标，x·y 混合项没有达到浮点舍入级。报告不把该项写成“通过”：绝对 8.63×10⁵ m² 无法孤立解释，相对最大乘积 3.74×10⁻⁶；线性与常数项残差同样来自间距起伏。作为 9×9 块（约 9 km）上的映射，该子千米级～米级残差被记录为限制，但不足以推翻块尺度对照。原来的“<5 m 规则性”只是本脚本的操作阈值，并非观测标准。

## 3　与旧 B 结果的差异（同一口径）

旧 `146` 的块心/权重采用 LCC 与 Delaunay 三点重心，和 WRF 的 MAP_PROJ=3 四点双线性不同。本报告用正确权重重算旧 RUN 同一批诊断场；`les_reference_fix_old_vs_new_pool.csv` 给出全部 12 个可对应“参照×带宽”行的旧/新差。

| 30–500 m | 旧 G风 (%) | 新 G风 (%) | 旧 G切变 (%) | 新 G切变 (%) |
|---|---:|---:|---:|---:|
| main_full | +2.120465 | +2.120465 | −2.459299 | −2.459299 |
| main_common | −1.356435 | −1.356240 | −3.902189 | −3.902431 |
| paired_full（旧 paired_d04） | +0.667497 | +0.667497 | −1.943492 | −1.943492 |
| les_agg | −2.568904 | −2.569304 | −1.123200 | −1.123447 |
| paired_common（新参照） | — | −2.278139 | — | −3.763892 |

- 12 行（参照×带宽）×2 个指标共 24 个旧-新差中，风的最大绝对差 0.000442 pp（les_agg,100–500），切变的最大绝对差 0.000459 pp（main_common,30–100）；全部差异 <0.0005 pp。只看 30–500 m 行，最大风差 0.000400 pp（les_agg）、最大切变差 0.000247 pp（les_agg）。修正几何是算法/报告正确性修复，不是数值翻案。
- 旧 RUN 虽有一个 `reference/les_reference_pool_summary_wind.csv`，但本分支 `146` 代码并不写它（`grep` 无该文件名），而且该文件的 30–100 标了 4 层、100–500 标了 5 层，100 m 被两边重复计入；与用旧 `level_summary` 按本次一致口径重算的旧值不同（例如 main_full 30–100 它给 1.309067，而旧 level_summary 口径给 1.330496）。**本报告未使用旧 wind pool 表**；旧-新比较的“旧风值”从旧 `level_summary` 逐层 SSE 汇总重算，保证与切变的左闭右开分带一致。
- 分带定义：为了与七个层对 30–50、50–70、…、300–500 同一边界且不重复，`30–100` 用 30/50/70 三层，`100–500` 用 100/150/200/300/500 五层，`30–500` 用全部八层；切变的 30–100 用前三对、100–500 用后四对。30–100 的旧 wind 表值的重叠来源已如上标明，不能把它的 1.309 调到新表上比较。

## 4　结果：风、切变与计数

### 4.1 30–500 m 池化 G (%)

| 参照 | 风 | 切变 | 风 n | 切变 n |
|---|---:|---:|---:|---:|
| main_full | +2.120 | −2.459 | 2,376,000 | 2,079,000 |
| main_common | −1.356 | −3.902 | 156,800 | 137,200 |
| paired_common | −2.278 | −3.764 | 156,800 | 137,200 |
| paired_full | +0.667 | −1.943 | 2,376,000 | 2,079,000 |
| les_agg | −2.569 | −1.123 | 156,800 | 137,200 |

G=100×(1−√(模型 SSE 合计/B0 SSE 合计))，先按 n 合并平方误差再开方，不是逐时 G 的平均。`D`（MSE 节省量，m²/s²）与 `D_spatial`（去共同偏差后的 MSE 节省）同名同口径保留在 `les_reference_fix_pool_summary*.csv`/`level_summary.csv`。

### 4.2 三个带宽的池化（全部为 G，%）

| 参照 | 风 30–100 | 风 100–500 | 风 30–500 | 切变 30–100 | 切变 100–500 | 切变 30–500 |
|---|---:|---:|---:|---:|---:|---:|
| main_full | +1.330 | +2.766 | +2.120 | −1.539 | −3.991 | −2.459 |
| main_common | −0.157 | −2.339 | −1.356 | −4.443 | −3.183 | −3.902 |
| paired_common | −1.162 | −3.126 | −2.278 | −4.013 | −3.477 | −3.764 |
| paired_full | −0.171 | +1.302 | +0.667 | −0.803 | −3.814 | −1.943 |
| les_agg | −1.640 | −3.234 | −2.569 | −1.310 | −0.746 | −1.123 |

### 4.3 计数与阈值

`les_reference_fix_counts_by_pair.csv` 为 35 行（5 参照×7 对）；`counts_overall` 的 175 个时×对。以 30–500 m 池化 `D>0` 的小时数（25 h 内）为：风 17/9/9/14/6，切变 6/0/3/6/4（顺序 main_full/main_common/paired_common/paired_full/les_agg）；`>1%` 相对 MSE 门槛的小时数为风 17/9/8/13/5、切变 6/0/3/6/4。所有计数在 `pool_counts.csv`，1% 门槛按“该参照、该小时、该层对”的 B0 SSE 1% 定义，不改。

## 5　145 余弦标签与 acc_sh / acc_sh_y0 重查

### 5.1 余弦与 RMSE（不修改旧表）

- 对 `les_reference_identity_cosine_reaudit.csv` 每行从 `a,b` 重算 |a−b|（2,520 个 `abs_diff_recomputed` 最大复算差 2.22×10⁻¹⁶），按 **|a−b|<10⁻⁸** 分类。默认 pandas 读入时有 885/2,520 行 `abs_diff_matches=False`（1 ulp 级浮点解析差）；以 `float_precision="round_trip"` 复读后 |a−b| 与旧 `abs_diff` 逐行完全相等、分类不变，故报告保留原 CSV 的旧值列并另加 `abs_diff_recomputed`。五组结果（n / 旧 `pass_strict` 行数 / 新绝对判据通过 / 绝对判据失败 / max|a−b|）：
  `new_formal_diag_vs_same_pass_acc` 1218/115/1111/107/4.6719×10⁻⁸；
  `old_direct_diag_vs_same_pass_acc` 28/2/24/4/2.7897×10⁻⁸；
  `old_direct_acc_vs_old_test_acc` 28/0/2/26/3.6841×10⁻⁶；
  `new_formal_diag_vs_old_direct_diag` 28/0/2/26/3.6795×10⁻⁶；
  `new_formal_acc_vs_old_test_acc` 1218/1218/1218/0/0。
- 旧 summary 的 `fail_strict` 合计=163，逐组等于严格绝对判据的 fail（`summary_matches_abs_criterion` 五行皆 True）。所以错的是 145 第 65 行的逐项 `pass_strict=np.isclose(...)` 标签，不是旧 summary 的失败数；旧失败计数保留。
- RMSE 2,880 行仍按 `np.isclose(rtol=10⁻¹⁰,atol=10⁻¹²)`：pass 1,395 / fail 1,485，旧 summary 合计一致，未改。余弦与 RMSE 的旧文件未覆盖。

### 5.2 `acc_sh` 与 `acc_sh_y0`

- 174 h×7 对 =1,218 项（B 的四折 perhour）。`acc_sh` 原阈值 `np.isclose(rtol=10⁻¹⁰,atol=10⁻¹²)` 仍失败 323 项；按绝对差 <10⁻⁸ 全通过（0 fail），最大绝对差 1.0005×10⁻¹¹，最大相对差 1.3615×10⁻⁹。`acc_sh_y0` 原阈值失败 316 项，绝对差 <10⁻⁸ 全通过，最大绝对差 1.0647×10⁻¹¹，最大相对差 1.1555×10⁻⁹。**不将“绝对差全过”改写成“原判据通过”。**
- B 正式 RUN 的四个 `*_perhour.npz` 键集合均只有 `acc_agl/acc_maespeed/acc_sh/acc_y0/hours`（切查记录在 JSON `b_perhour_keys`），没有 `acc_sh_y0`；逐值核对 B 与 round3 test 的 `acc_agl`、`acc_y0`、`acc_sh` 在四折逐小时完全相同（12/12 布尔均为 True）后，`acc_sh_y0` 取 round3 test perhour 的同小时值，来源写在 `acc_sh_y0_source` 与逐时/首帧 CSV 的 `source` 列（如 `accumulated=round3_test_perhour; direct=b_diag`）。这不是 B 自带场，不能隐去来源。
- 首帧直接切变（每折 7 对共 28 项）：`acc_sh` 的绝对差判据失败 3/28，最大 2.6885×10⁻⁸；`acc_sh_y0` 同 3/28，最大 1.6502×10⁻⁸；`zero_norm` 全为 0。旧报告/145 的 `old_direct_diag_vs_same_pass_acc` 同次累计比较是 4/28、max 2.790×10⁻⁸；本次用 B diag 的 field 得 3/28。**两种来源都失败**，差异已保留，没有用较小的新数字替换旧失败。旧 144 已提交的 one-hour directcheck 对正式 test 累计量是 26/28 失败、max 3.688×10⁻⁶，那是另一种比较，不能与上述 4/28 混同。
- 旧的 140 `tol=1e−5` 和 145 的旧判定均未改；逐时逐项见 `identity_reaudit/les_reference_shear_identity_hourly.csv`、`..._firstframe.csv` 与对应 summary。

## 6　限制与反向结果

1. **无新天气样本、无新推理/训练。** 25 h 全在第四折 test 内，不是独立月份；所有“参照效应”只在这个窗口成立。LES 100 m 是模拟参照（WRF-LES），不是观测。
2. **几何不是严格等距坐标。** 平均间距索引的设计有米级残差，x·y 混合项 3.74×10⁻⁶ 相对，未达到通常的浮点通过；报告保留这一反向结果，未用阈值把它抹平。若以后要严格拟合每个格点的分数坐标，应重做四点权重再复算。
3. **旧 wind 池化表有重复计层，已弃用。** 这只影响旧表 30–100 的表述，不影响旧 report 中 30–500 的数值；本报告统一用本分支定义的 30–100（3 层）/100–500（5 层）分带。
4. **失败判据仍失败。** 均值/累计量的 isclose 失败、首帧直接切变的 3/28 失败均未被新脚本“修好”；145 的 summary 本来正确不代表可以重写旧逐项字段。任何新的绝对容差结果都同时标出原判据，不静默替换。
5. **`paired_common` 是新参照**，旧报告没有同掩码的配套列；旧 `paired_d04` 对应本报告 `paired_full`。不要把两个名称混着比。

6. **重启核验有边界。** 25 个文件的 `SIMULATION_START_DATE` 各自唯一、`Time` 连续、ITIMESTEP 递增，未发现重启；但没有 namelist/重启标记，不能证明绝无续算，只能作为限制记录。

## 7　文件与复现

- 脚本：`scripts/outline/147_phase10_les_reference_fix.py`（几何、掩码、池化、1% 门槛、计数、前后差），`scripts/outline/148_phase10_les_reference_identity_shear.py`（余弦重查与 acc_sh 检查）。本报告和它们的哈希见 `manifest.json`；命令见 `commands.sh`；回归检查 `tests/test_phase10_les_reference_fix.py` 从汇总表重算 G、核对计数与覆盖。
- 主要表：`les_reference_fix_hourly_level.csv`（1000 行）、`..._hourly_pair.csv`（875）、`common_hourly_level/pair.csv`（同域三参照）、`full_hourly_level/pair.csv`（两个全域）、`les_reference_fix_level_summary.csv`（40 行）、`pair_summary.csv`（35）、`pool_summary.csv`（切变，15）、`pool_summary_wind.csv`（风，15）、`pool_counts.csv`（30）、`counts_by_pair.csv`（35）、`counts_overall.csv`（5）、`coverage.csv`（40）、`geometry_hourly.csv`（75）、`geometry_checks.json`、`checks.json`、`old_vs_new_pool.csv`（12）。
- `identity_reaudit/` 包含 cosine 逐项重查表（2,520 行）、summary、shear hourly/firstframe 与 checks JSON。旧路径、逐格场、权重和私有日志均未放进本分支/结果目录。
- 复现要求：从仓库根目录运行，`python` 为冻结的 `ml-2026.10` 环境，输入数据路径通过环境变量注入（见 commands.sh 的占位符），不写旧 RUN。`147` 是 CPU 重算，预期产生 25 个整点、784 块、5 个参照；`148` 只读旧 B/round3/identity。当前机器上只做了这两步；未重跑 145/140 原脚本，未覆盖其旧结果。

## 8　工程自审（DeepSeek 子代理，只读）

交付前由 `b2-engineering-review` 子代理按审计清单做独立工程自审：不联网、不调用服务器、不重跑 147/148，只读本地交付物。它从逐时层/对表独立重算 30 个池化 G（与表最大差 2.2×10⁻¹⁴）、核对计数/覆盖/分母、审阅 Mercator 四点权重与掩码构造、重算 identity 判据，并核对公开范围和 manifest 哈希；`pytest tests/test_phase10_les_reference_fix.py` 为 5 passed。**结论：未发现阻塞项**。审查发现的中等问题均已修正：① §2.3 的配套静态表名应是 `zagl_mass_coarse`；② §2.4 的 Mercator y 公式须含 `cos(lat_ts)`；③ 为 `acc_sh_y0` 来源补 `source` 列并落盘 B perhour 键集合（确认 `b_formal_has_acc_sh_y0=False` 来自实测键集，而非硬编码）；④ 删除“已证明无重启”，补 25 文件 `SIMULATION_START_DATE` 证据与边界说明、把 `MOAD_CEN_LAT` 等三源属性落盘为 `les_reference_fix_projection_attrs.csv`。另据自审修正了摘要带宽极值、块心比较口径（同一 wrfout 两种平均）、885 行 pandas 1 ulp 读入差说明和 4/28 与 26/28 的引用混淆。自审不能重跑原始场，底层数值证据仍来自已跑完的 147/148 与代码静态审查。
