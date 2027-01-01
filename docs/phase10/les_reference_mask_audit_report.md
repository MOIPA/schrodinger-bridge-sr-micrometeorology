# Phase 10 B2 只读掩码与填充值源切片审计

**初稿 v1 · 2027-01-01 · 只读 CPU 审计**

- 分支：`experiment/phase10-les-mask-audit`，基线 `b73be14`。
- 范围：只核对 Phase 10 B2（147）实际读取的 netCDF 源切片，以及其读取的缓存主线数据、
  预测与 B0。未训练、未推理、未扩容，未重算或覆盖旧 B2 RUN、旧结果或论文。
- 结论先说：**在本轮可验证的掩码/填充值语义范围内，没有发现会影响 B2 结果的污染证据。**
  所有自动解码掩码、显式 `_FillValue`、`missing_value`、库默认填充值、`valid_range`
  越界、缩放/偏移均为 0 命中。这里“未发现”不等于“已证明物理上无缺测”，见 §5。

## 1　执行前检查与边界

- 开工前服务器作业队列为空；没有发现已存在的 mask-audit 分支或输出，也没有可引用的既有掩码审计。
  新建独立本地工作树与独立分支，没有复用旧 RUN，也没有改动 B2 工作树。
- 只读源数据；新输出只写独立的审计目录。公开内容仅统计表、脚本、测试、哈希与简报；
  不发布原始场、服务器路径或论文。
- 统计中的“输入”是从 147 的源码调用点反推的切片集合，而不是对全文件所有变量做穷举。

## 2　实际读取的切片集合

25 个整点为 **2020-07-30 01:00 至 2020-07-31 01:00 UTC**，逐小时；主线和配套
d04 每个文件 6 条 10 min 记录，LES d01 每个文件 60 条 1 min 记录。

三源共扫描 **1000** 个“源×时次×变量×切片”行；其中 **900** 行位于 147 的实际
读取路径，另 100 行只为覆盖主线原始 `U/V/U10/V10` 而读（147 不读它们）。
合计扫描 **780,331,275** 个值；147 路径内 **755,758,275** 个值。

| 源 | 147 路径中的变量/切片 | 额外覆盖（非 147 路径） |
|---|---|---|
| main d04 | `Times`、`ITIMESTEP[0]`、`XLAT[0]`、`XLONG[0]`、`XLAT[:]`、`XLONG[:]`、`HGT[0]`、`PHB[0]` | `U[0,:40]`、`V[0,:40]`、`U10[0]`、`V10[0]` |
| paired d04 | main 的 8 个切片；`U[0,:40]`、`V[0,:40]`、`U10[0]`、`V10[0]`；`COSALPHA[:]`、`SINALPHA[:]` | — |
| LES d01 | main 的 8 个切片；`U[0]`、`V[0]`（61 层）、`U10[0]`、`V10[0]`；`COSALPHA[:]`、`SINALPHA[:]` | — |

- **缺变量**：36 个“源×变量”组合中 34 个存在；缺的是 main d04 的 `COSALPHA`、
  `SINALPHA`。147 在该源上 `has_angle=False`，所以不走角度读取；paired d04 与
  LES 两变量存在。
- **实际贡献区分**：`in_147_path=True` 只表示“在 147 的调用路径上”。其中
  `Times`、`ITIMESTEP`、`XLAT[:]`、`XLONG[:]` 及 `COSALPHA[:]`、`SINALPHA[:]`
  是时次/角度/坐标漂移**核验**；`XLAT[0]`、`XLONG[0]`、`HGT[0]`、`PHB[0]`、
  `U/V`、`U10/V10` 进入几何、高度或统计。main 原始 `U/V/U10/V10` 不在 147 路径，
  对结果无贡献（主线 truth/y0/预测来自 fold4 diag 缓存）。更细的逐变量消费者见
  `mask_audit_slices.csv` 的 `consumer` 列。
- **缓存侧**：fold4 diag 中 25 时×6 字段（`truth_u/truth_v`、`y0_u/y0_v`、
  `mean_u/mean_v`）×2 个截面（11 层全集、147 的 `[1:9]` 8 层）共 300 行；
  fine 缓存 `f_u/f_v/f_u10/f_v10` 与 coarse 缓存 `c_u/c_v` 共 150 行。
  这里 `y0` 是 B0，`mean` 是预测，`truth` 是主线下采样真值参照。

## 3　掩码、填充值与缩放核对结果

对每个切片，同时保存 netCDF4 默认自动 mask/scale 解码结果与原码值（遇到 mask/scale
属性时以 `set_auto_maskandscale(False)` 重读原码）。填充值和 valid-range 比较一律
在**原码值**上做，未拿缩放后的值去比填充哨兵。

| 检查项 | 总命中 |
|---|---:|
| 自动解码后 masked 单元 | 0 |
| 自动解码后未 masked 的非有限数 | 0 |
| 经 147 的 `np.asarray(...)` 后的非有限数 | 0 |
| 显式 `_FillValue` 命中 | 0 |
| 显式 `missing_value` 命中 | 0 |
| 库默认填充值命中（f4 默认 9.969209968386869e36） | 0 |
| `valid_range`/`valid_min`/`valid_max` 越界 | 0 |
| 带 `scale_factor`/`add_offset` 的切片 | 0 |

- **属性证据**：三源首时文件 36 个“源×变量”目录行里，`has_FillValue=0`、
  `has_missing_value=0`、`has_valid_range=0`、`has_scale_offset=0`；所有逐时切片
  的 `has_scale_offset` 与 `has_valid_range` 也为 0。变量属性主要是
  FieldType/MemoryOrder/description/units/stagger/coordinates。
- `netCDF4` 默认对浮点变量返回 masked array；本轮 1000 个切片中 mask 单元总数是 0。
  所以 147 的 `np.asarray` 丢弃 mask 的**理论风险真实存在**（见 §4 的有限哨兵测试），
  但在本轮实际读取的切片上没有可丢的 mask，也没有出现“finite 哨兵未被
  `isfinite` 检出”的实例。所有 1000 个切片 `clean=True`。
- 上述检查覆盖原始 147 读取路径的 755,758,275 个值；额外覆盖的 main 原始 U/V
  等也全清洁。不能把这一结果外推为全文件所有变量或所有年份。

## 4　25 时次、缓存与掩码的独立核对

### 4.1 时次

- 75 个逐时文件全部存在且可读；`Times` 解码逐条对照预期，**all_expected=True**，
  共 1800 条记录（main/paired 各 150，LES 1500），文件内无重复时次。
- 与 25 个整点文件选择一致；没有把相邻日期或非整点记录混入。时次的实际使用是
  `STAMPS` 选文件，`Times` 用来核验，而不是隐式信任文件名。

### 4.2 缓存主线数据、预测与 B0

- 300 行 cache 字段 + 150 行 fine/coarse 辅助字段：**非有限数 0，默认填充值命中 0**；
  `all_primary_values_finite=True`。说明在本轮审计的这些缓存数组里，没有 NaN/Inf 或
  默认填充哨兵混入。
- 这些 `.npz` 是普通数值数组，文件本身不携带 `_FillValue` 等 netCDF 元数据；因此
  §4.2 能证明的是落盘数值的有限性/无默认哨兵，并不能独立证明产生它们时的上游 mask
  处理。该边界见 §5。
- 147 读取的 fold4 诊断还带 `masks`（11 层分层掩码，不是 QC 掩码）。其
  `masks[0]`（`all`）在 25 时×11 层×99×120 上**全 True**，在 147 使用的
  `[1:9]` 上也是 25×8×99×120 全 True。注意 `summary` 的
  `used8_all_true=false` 是把 11 层合在一起的结果；仅 `all` 层为全 True，
  其它层是分层子集，不是缺测掩码。逐层占比见
  `mask_audit_cached_masks.csv`。
- 回顾 B2 的 `common_mask`：其 saved 校验为 `n_valid_common=156800=25×8×784`、
  `n_valid_full=2376000=25×8×11880`，且 `common_mask_all_valid=true`。本轮没有
  重算 B2，而是核对其可验证范围与缓存值无冲突。

## 5　有限哨兵微型测试

`tests/test_phase10_les_mask_audit.py` 构造含有限填充哨兵的 masked array：
`np.ma.array([1.0, 9.969e36, np.nan], mask=[False, False, True])`，再把 mask 丢掉。
`np.isfinite(np.asarray(...))` 对有限哨兵仍返回 True（只有 NaN 被算作非有限），
而审计的 `n_explicit_fill`、`n_default_fill` 和 `clean=False` 能检出它。另有
`missing_value`/`valid_range`/`scale_offset` 只在原码值上比较的测试。
**13 个单元测试全部通过**（`13 passed`）；其中 5 个另从已发表统计表复算总数、
时间覆盖、分层掩码与 manifest 哈希。

## 6　限制与未知

1. **“有限”不作无缺测证明**：本轮没有发现 mask 或有限哨兵，但没有物理一致性检验，
   也不能排除有人工写入的、看起来有限的错误值。
2. 只审计 147 实际读取的切片和上述缓存数组，没有穷举整个 wrfout 的全部变量/层/其它日期；
   结论限于这 25 个整点、三源、列出的变量与切片。
3. netCDF4 的 mask 行为依赖库的默认 fill 表；本轮显式扫描了该默认值并记录，但无法穷举
   所有可能被某些客户端当作 fill 的数值。
4. 缓存的 `.npz` 文件没有掩码元数据，故对其只能验证落盘数值的有限性/默认填充；
   不能从数组本身反推出上游是否曾丢弃过 mask。
5. 未重新运行 B2 的数值计算或统计；若“污染”的判据是物理质量或人工审核，仍属未知。
   若后续发现污染影响结果，本报告只界定上述范围并停止作进一步因果判断。
6. 本轮没有检查或修改论文、main、旧 B2 工作树和旧 RUN。

## 7　可复现性

- 审计脚本：`scripts/outline/149_phase10_les_mask_audit.py`；测试：
  `tests/test_phase10_les_mask_audit.py`。
- 结果目录：`results/phase10/les_mask_audit_20270101T013845Z/`。
- 表：
  - `mask_audit_slices.csv`（1000 行，逐源/时次/变量切片统计，含消费者与是否 147 路径）；
  - `mask_audit_variables.csv`（36 行变量目录，含缺失变量与真实 units）；
  - `mask_audit_times.csv`（75 行）、`mask_audit_cached_fields.csv`（300 行）、
    `mask_audit_cached_aux.csv`（150 行）、`mask_audit_cached_masks.csv`（550 行）；
  - `mask_audit_summary.json`（汇总与口径）。
- 命令示例用环境变量占位，见 `commands.sh`；所有公开文件哈希见 `manifest.json`。
- 统计值以 `mask_audit_summary.json` 为准；表中每一行都含 `source`、`stamp`、
  `variable`/`field` 与计数，可由其重建本报告的总数，不依赖任何服务器路径。
