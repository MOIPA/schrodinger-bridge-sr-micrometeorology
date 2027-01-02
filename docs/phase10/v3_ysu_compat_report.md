# V3-C1 YSU/MYJ 兼容性只读核查

**结论**：在已检查的范围内，同月 YSU 具备按第 44 轮同一输入映射、同一冻结 MYJ 模型做对照的结构性条件；但**不能把 MYJ 的动态高度表或旧 YSU 的 phase4/6 评估配置直接当作本轮四折结果**。至少有两点必须重做/重列：YSU 自身的 PH+PHB 动态高度表（500 m 夹逼层与 MYJ 有差异）；本轮四折的 split/归一化（旧 YSU split 的 test 只有 144 h，与本轮四折并集不是同一划分）。未发现由本任务可证实的阻塞性缺字段：旧缓存中 `c_coszen` 存在且抽样逐值等于 MYJ，`c_coszen_wrf` 只是在 MYJ 中、加载器不读取它。

本核查只读 CPU，未训练、未推理、未使用 GPU、未改旧 RUN。所有数值来自 `168_phase10_v3_ysu_compat.py` 与 `169_phase10_v3_ysu_cache_checks.py` 的本轮输出；没有重写历史报告。

## 1. 静态字段、冻结输入与三组 mask

- 四个 fold 的 `static/statics.npz` 文件 SHA-256 全为 `b00b865f…c602d3`，与 phase4/6 的 `*_xfer_ysu/statics.npz` 整个文件同 SHA，也与第 44 轮冻结输入 `statics_sha256` 相同。
- 逐数组比较：四折 `water_fine`、`hgt_fine` 完全相等；两组来源的 `water_fine`/`hgt_fine` 也完全相等（旧 YSU 静态文件就是 MYJ 静态文件，不是另做的一套）。
- 按 167 的 `packbits` 哈希口径复算，water/land/lowland/highland/all 五组 mask 的 SHA-256 与 `v3_spatial_partition_freeze.json:partitions.group_mask_sha256` 全部一致；组大小为 6030 / 5850 / 2925 / 2925 / 11880。注意不能把裸字节哈希当作同一口径。
- `water_fine∈[0,1]`、`hgt_fine∈[−9.31e−10,707.1439]`；`xlat_fine` 22.02617–22.96655、`xlong_fine` 113.50372–114.73967，行纬向/列经向均严格递增；coarse 为 150×180、经纬度均严格递增，均无 NaN。
- **元数据缺项**：旧 `_xfer_ysu/meta.json` 没有 `units` 字段，也没有把 `water_fine`、`hgt_fine` 的单位记为显式键；其 `fine_file` 指向 MYJ 的 2020-07-01 d04 wrfout。故本核查只能证实字段值/来源链一致，**不能从该 meta 单独断言物理单位与逐字段独立出处**，这一项标未知。

## 2. 7 月主月配对、变量与真实物理配置

两套主月 d01 各 31 个日文件，d04 各 744 个小时文件；7 月 4–31 日 d04 各 672 个唯一小时、d01 各 28 个日文件，无缺、无重。四折每折 `test` 168 h，四折并集恰为 672 h 且互斥，范围 2020-07-04 00 至 2020-07-31 23 UTC。故从文件名库存看，MYJ/YSU 一一配对成立（本审计未逐文件打开 672 个 `Times`，见限制）。

单样本（2020-07-04 00，d01 与 d04 相同）的真实 WRF 头比较：

- MYJ 112 个变量、YSU 133 个；MYJ 独有 12 个：`CLAT, COSALPHA, COSZEN, EL_PBL, LAI, MF_VX_INV, SINALPHA, SR, TKE_PBL, TMN, U10E, V10E`。YSU 独有 33 个（`SWDOWN, SWDNB, GLW, RAINC/RAINNC/RAINSH, SMOIS, SH2O, TISO, VAR_SSO, MAX_MSTFX/Y` 等辐射/土壤/水文量）。**YSU 头里没有 `COSZEN`；YSU 也没有 `COSALPHA/SINALPHA`（MYJ 7/4 的 d04 有）。**
- 已检查的 24 个实际物理属性的差异只有两项：`BL_PBL_PHYSICS` MYJ 2（MYJ 方案）→ YSU 1（YSU 方案）；`SF_SFCLAY_PHYSICS` MYJ 2 → YSU 1；其他 `MAP_PROJ=3, DX/DY=1000, GRID_ID/PARENT_ID/ratio, CEN, TRUELAT, STAND_LON, CU/MP/RA_LW/SW/SF_SURFACE/GRID_FDDA/FEEDBACK/SMOOTH_OPTION/KM_OPT/DIFF_OPT` 在主样本相等。只凭头属性不能推出实际反馈/因果/信息泄漏。
- 加载器 `DatasetWindCanvas` 用的温度条件 coszen 是**粗端缓存里的 `c_coszen`**（`src/dl_data/dataset_wind_canvas.py:382`），不是 wrfout 的 `COSZEN`；MYJ/YSU 的粗端 npz 都含 `c_coszen`。旧 YSU 粗缓存只多缺 MYJ 独有的 `c_coszen_wrf`，不是加载器输入。因此 wrfout 缺 `COSZEN` 不阻塞该输入映射，但 **`c_coszen` 是项目计算/缓存量，不是 YSU WRF 输出变量**。
- 代码路径没有引用 `COSALPHA/SINALPHA`、地图因子或额外矢量旋转；`MAP_PROJ=3`（Mercator）且数据按 WRF 原生 U/V 与经纬度网格进入重网格。上述“没有引用”是代码级事实；本任务没有据此做因果或质量评价。

## 3. 坐标、重网格足迹与动态高度抽检（20 个时刻，两域）

- 4 个日期（7/04、7/18、7/25、7/31 00 UTC）的 d04、d01：`XLAT/XLONG` 与 fold1 statics 的最大绝对差、MYJ 与 YSU 之间的最大绝对差均为 **0.0**（d04 11880 点/域，d01 27000 点/域）。抽样坐标完全一致、行列顺序一致。`MAP_PROJ=3` 的投影参数与第 44 轮口径相同（数值仍须以头文件为准）。
- 20 个抽样时次（含四折边界日期与段首末附近）两方案动态高度：`(PH+PHB)/9.81−HGT` 的 61 层全部严格单调；30/50/70/100/150/200/300/500 m 的夹逼层索引全部合法，没有 `idx<0`、没有超过第 21 层，两端 `z0` 均小于 30 m（与 10 m 锚点/30 m 起报高度的夹逼所要求一致）；未发现负索引。共 20×2×11880 = 475200 个点-层判定。
- 两方案动态高度并非相同：在所选样本，23 个质量层上 `max|z_AGL(YSU)−z_AGL(MYJ)|` 范围 1.465–7.994 m（均值 3.609 m，20 个时次）。8 个目标高度中，30–300 m 的夹逼索引差异为 0；**500 m 的夹逼索引却有 566 / 237600（0.238%）点不同**（两侧索引都只在 8–9；差异是 500 m 该用哪一层质量层）。因此，“同动态高度口径”要求对 YSU 自己的 PH+PHB 表重算，不能沿用 MYJ 的 500 m 表。静态模板（30–500 m 的 8 个索引）与动态表是两套东西。

## 4. 旧 YSU 缓存与本轮四折的适配性

- 旧 phase4/6 迁移缓存是完整的 744 小时/4464 个 10 分钟帧（粗端 d01 c_ysu 744 个含 `c_u,c_v,c_w,c_theta,c_ph,c_coszen,c_rmol,c_ust,c_pblh,c_hfx,c_t2,c_psfc` 12 键；细端 f_ysu 4464 个、5 键）。对本轮 672 个整点，c_ysu/c_myj/f_ysu/f_myj 的存在性缺口为 0。
- 旧 YSU 评估的 split：test 144 h（2020-07-16 00 至 07-31 23），train 528 h、valid 72 h；本轮四折并集 672 h 含此 144 h（交集 144），但 144 h 的整段划分不等于四折的 `168 h×4`。旧 normalize 文件与 fold1 文件 SHA 不同；旧 `normalize_config` 中 `fine`、`coarse` 的 ysu 数值数组逐项等于 myj（数值完全相等），`TRANSFER_META.json` 也明说“归一化统计量直接复制 myj，不是重新算”。因此旧 phase4/6 YSU 缓存**不能**被当作“本轮四折的已核对结果”：数据帧可复用，但 split、归一化与任何汇总需按四折重建。
- 旧 YSU 在 phase4/6 是零样本迁移评估；本轮若要用 R3/V2 冻结模型评估 YSU，使用 MYJ 侧的训练统计做迁移是零样本口径本身，但这是新建实验，不能把旧 summary 直接拿来当新结果。本次未训练/推理。

## 5. 结论与限制

**可用性判断**：`有保留可行`。输入结构（672 小时、两方案配对、静态/经纬度、`c_coszen`）在已查样本没有阻塞；但 500 m 的动态高度索引有非零差异，且旧 YSU 四折/归一化并不存在，必须重算 YSU 动态表并按本轮 folds 建立新评估；不得复用旧 YSU 的 144 h 测试结果或平均值。若后续只沿用静态表，则仍须明确它不是第 43 轮提出的动态高度口径。

**限制**（如实）：(a) 只抽查了 20 个时次的 PH/PHB 动态高度、9 个时次的 c_coszen 和 4 个日期的坐标；没有逐文件打开 672 个 `Times`，逐时配对依据文件名字符串；(b) 变量/物理属性差异只比较了 2020-07-04 00 的 d01 与 d04 头，未做 837×2 文件全头扫描；(c) 旧 meta 无单位键，water/hgt 单位未知；(d) 未训练、未推理、未读预测/论文；没有评估统计性能、因果或信息泄漏；(e) `v3_ysu_summary.json` 的 wall-time 未写（只确认在 30 min 窗口内），时间预算是按任务起点 08:38:33Z 的硬限制执行。

## 6. 复现清单

- `scripts/outline/168_phase10_v3_ysu_compat.py` → 168 的 8 个 csv/json 输出（`v3_ysu_checks.json` 147 个布尔值全 true；`v3_ysu_dynamic_samples.csv`、`v3_ysu_coordinate_checks.csv` 等）
- `scripts/outline/169_phase10_v3_ysu_cache_checks.py` → `v3_ysu_cache_checks.json`、`v3_ysu_cache_samples.csv`
- `tests/test_phase10_v3_ysu_compat.py`：6 项测试通过，仅读本轮输出，不触发训练/推理。
- 所有源路径、私有配置原文、逐格坐标、原场均未进入本报告或仓库；本报告只含汇总哈希、计数和差值。
