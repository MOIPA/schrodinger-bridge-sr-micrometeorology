# Phase 10 深圳 MYJ 7 月 WRF 嵌套、反馈与物理配置只读审计

**初稿 v1 · 2027-01-01 · 只读 CPU 元数据**

- 分支：`experiment/phase10-nesting-metadata`，基线 `fef3e08`（接续第 32 轮时间连续性交付）。
- 范围：只读深圳 MYJ 2020 年 7 月四域 wrfout 的全局头属性，以及 B2 同 25 整点的配套
  d04 / 百米 LES 头属性；不读任何场值、预测、分数，不重做第 32 轮时间审计。
- 所有数字来自本目录的 `nesting_metadata_summary.json` 及同名 CSV；报告不写服务器路径。

## 0　结论摘要

1. 主线 MYJ 7 月归档共 **837** 个文件：d01、d02、d03 各 31 个（每日文件，含 24 帧），
   d04 744 个（逐时文件）。按第 32 轮的 7 个时段定义做**文件层**覆盖核对，d01–d04 共
   28 个“域 × 段”组的期望文件全部出现，无缺少、无额外、无重复；没有发现字段缺项或
   段内配置不唯一。
2. 嵌套结构完整：`1→2→3→4`，`PARENT_ID` 依次为 0,1,2,3，`PARENT_GRID_RATIO` 为
   1,3,3,3，`DX`/`DY` 为 27000/9000/3000/1000 m；各子域 `I_PARENT_START`/
   `J_PARENT_START` 为 (67,53)、(63,44)、(47,45)，均在母域网格内；格点数依次
   181×151、151×121、151×121、121×100，均 62 层。22 项声明检查全部为 true。
3. 主线四域七段内，**每个域的 29 个非日期配置字段取值唯一**：`FEEDBACK=1`、
   `SMOOTH_OPTION=2`、`BL_PBL_PHYSICS=2`（MYJ）、`CU_PHYSICS=16`、`MP_PHYSICS=6`、
   `RA_LW/RA_SW=4/4`、`SF_SURFACE=2`、`SF_SFCLAY=2`、`GRID_FDDA=0`、
   `KM_OPT=4`、`DIFF_OPT=1`。这些是头文件记录，**不是**物理效果的实测证据。
4. B2 的 25 个配对 d04 文件与 25 个 LES 文件时次齐全、配置各自唯一：paired d04
   `KM_OPT=4, DIFF_OPT=1`（同主线 d04）；LES `KM_OPT=2, DIFF_OPT=2`，且
   `BL_PBL_PHYSICS=0`、`SF_SFCLAY_PHYSICS=1`。LES 的 `START_DATE` 头在 2020-07-30
   14:00 由 `2020-07-30_00:00:00` 变为 `2020-07-30_14:00:00`（前 13 个时次与后 12 个
   时次各一个值），而 `SIMULATION_START_DATE` 始终为 `2020-07-30_00:00:00`；仅凭头
   不能判断这是重启、续算还是属性改写。
5. **没有任何一份 namelist 能无保留地对应主线 MYJ 全月。** 主线目录未找到 namelist。
   B2 目录候选 `namelist.input_SZ.6d` 与主线头有 9 行不符（4×`BL_PBL_PHYSICS`、
   4×`SF_SFCLAY_PHYSICS`、1×`GRID_FDDA`），且时间只覆盖 7-28—8-01；
   `namelist.input_les.1d` 的可比值 22/22 一致，但没有 `grid_fdda` 键，且其
   `start_year/month/day/hour=2020-07-30 23:00`、`restart=.true.`，与此 25 个文件的
   头（2020-07-30 01:00—07-31 01:00）不一致。两者都只能作候选证据。

## 1　数据、时段与读取范围

- 主线 2020-07 四域 `wrfout_*`：d01=31，d02=31，d03=31，d04=744，合计 **837**。
  d01–d03 每个文件有 24 条记录，d04 每个文件有 6 条记录。本轮不读 `Times`，所以这里
  的“覆盖”是**文件起点**对第 32 轮 `time_continuity_segments.csv` 七段边界的覆盖，
  不是重做 744 整点的 Times 审计；后者直接引用第 32 轮结果。
- 7 段（UTC）为 7-01—7-05、7-06—7-10、7-11—7-15、7-16—7-20、7-21—7-25、
  7-26—7-28、7-29—7-31。每段内重复取 29 个所需字段；只保留唯一值、缺项、文件数和
  段 ID，不保存原场。
- B2 的 25 个整点（2020-07-30 01:00—07-31 01:00 UTC）需要 paired d04 25 个、
  LES d01 25 个；它们都落在第 32 轮的 segment 6。仅读这两个来源的头属性，未打开
  任何 U/V、PHB、格点高度或预测文件。
- 所有域/段的元数据行由 `nesting_metadata_file_headers.csv` 输出（887 行，每文件一行），
  汇总在 `field_summary.csv`（930 = 30 组 × 31 字段）。两个 B2 来源的 25 个时次
  用 `(source, utc)` 唯一关联；没有把 31 个逐日 d04 文件当作时次。

## 2　主线覆盖：按域与七段

| 域 | 文件数 | 每段文件数（段 0→6） | 总网格（x×y×z） | 层结父/子，比例 |
|---|---:|---|---|---:|
| d01 | 31 | 5,5,5,5,5,3,3 | 181×151×62 | 母域；ratio 1 |
| d02 | 31 | 5,5,5,5,5,3,3 | 151×121×62 | 父 d01；ratio 3 |
| d03 | 31 | 5,5,5,5,5,3,3 | 151×121×62 | 父 d02；ratio 3 |
| d04 | 744 | 120,120,120,120,120,72,72 | 121×100×62 | 父 d03；ratio 3 |

- 覆盖核对：28/28 个主线“域 × 段”组 `all_expected=true`，无 `n_missing`/`n_extra`，
  也无不唯一 UTC；B2 的 paired/LES 组各 25/25，`all_expected=true`。计数只用于核实
  文件名起点与段边界，不替代第 32 轮的逐时表。
- 字段覆盖：主线 required、`KM_OPT`/`DIFF_OPT`、嵌套字段和日期字段均无缺失；`TITLE`
  全部为 `OUTPUT FROM WRF V4.2.1 MODEL`。`GRID_SFDDA=0`、`GFDDA_INTERVAL_M=0`、
  `GFDDA_END_H=0`、`SGFDDA_INTERVAL_M=0`、`SGFDDA_END_H=0`、`GRIDTYPE=C` 均唯一。
- 28 个组的所有非日期字段 `n_nonuniform_fields=0`。因此“按域与七段唯一配置”成立；
  **日期字段单独保留**（`START_DATE`/`SIMULATION_START_DATE`），不应与配置唯一性混在
  一起判断；其时间含义见第 32 轮报告。

## 3　主线唯一配置与嵌套一致性

| 字段 | d01 | d02 | d03 | d04 |
|---|---:|---:|---:|---:|
| GRID_ID / PARENT_ID / ratio | 1 / 0 / 1 | 2 / 1 / 3 | 3 / 2 / 3 | 4 / 3 / 3 |
| DX = DY (m) | 27000 | 9000 | 3000 | 1000 |
| I_PARENT_START, J_PARENT_START | 1, 1 | 67, 53 | 63, 44 | 47, 45 |
| 格点 x × y × z | 181×151×62 | 151×121×62 | 151×121×62 | 121×100×62 |
| FEEDBACK / SMOOTH_OPTION | 1 / 2 | 1 / 2 | 1 / 2 | 1 / 2 |
| BL_PBL_PHYSICS / SF_SFCLAY_PHYSICS | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 |
| CU_PHYSICS / MP_PHYSICS | 16 / 6 | 16 / 6 | 16 / 6 | 16 / 6 |
| RA_LW / RA_SW / SF_SURFACE | 4 / 4 / 2 | 4 / 4 / 2 | 4 / 4 / 2 | 4 / 4 / 2 |
| GRID_FDDA / KM_OPT / DIFF_OPT | 0 / 4 / 1 | 0 / 4 / 1 | 0 / 4 / 1 | 0 / 4 / 1 |

- 一致性检查全部通过：`GRID_ID` 与域号一致；`PARENT_ID` 为线性父链；子域 DX 乘以
  `PARENT_GRID_RATIO` 等于母域 DX；`I/J_PARENT_START` 在母域范围内；全四域
  `DX==DY`。检查共 22 项，`checks_failed=[]`。
- `FEEDBACK=1` 是 namelist/头文件中的反馈开关记录。本审计**没有**读取父子域场、
  没有核算实际回传量，也没有做因果或信息泄漏检验；不能由这个开关单独断言“实际回传”
  或“发生泄漏”。同样，`SMOOTH_OPTION=2` 只是开关值，未验证平滑实际改变了什么。

## 4　B2 同 25 整点：配套 d04 与百米 LES

| 来源 | 文件数 | 覆盖 | KM_OPT | DIFF_OPT | PBL / SFCLAY | FEEDBACK | START_DATE 头 |
|---|---:|---|---:|---:|---|---:|---|
| paired d04（`les_20200730/meso-myj`） | 25 | 25/25 | 4 | 1 | 2 / 2 | 1 | 唯一 `2020-07-28_00:00:00` |
| les d01（`les_20200730/les_100m-myj`） | 25 | 25/25 | 2 | 2 | 0 / 1 | 0 | 两值：`2020-07-30_00:00:00`，`2020-07-30_14:00:00` |

- paired d04 的其余所需头字段与主线 d04 相同（`GRID_ID=4`、父 d03、ratio 3、
  `DX=1000`、网格 121×100×62、`CU=16`、`MP=6`、`RA=4/4`、`SF_SURFACE=2`、
  `GRID_FDDA=0`、`SMOOTH_OPTION=2`、`FEEDBACK=1`）；paired 与 LES 的 25 个时次
  都无缺、无重、无额外。
- LES 为 `GRID_ID=1`、无父域、`DX=DY=111.111 m`、网格 253×253×62、
  `SMOOTH_OPTION=2`、`MP_PHYSICS=6`、`RA_LW/SW=4/4`、`SF_SURFACE=2`。
- LES 的 `START_DATE` 在 2020-07-30 14:00 UTC 第一次变化：01—13 时用
  `2020-07-30_00:00:00`（13 个），14—01 时用 `2020-07-30_14:00:00`（12 个）；
  `SIMULATION_START_DATE` 全 25 个都是 `2020-07-30_00:00:00`。paired 的
  `SIMULATION_START_DATE` 全为 `2020-07-28_00:00:00`。
- 该日期变化只报告为**头字段不一致**：没有重启文件、时间序列或 namelist 的充分证据，
  不能分类为重启、续算、起报改变或缺口；“无法判断”。本轮未使用单一时次字段下结论，
  也没有据此改选窗口或读预测。

## 5　Namelist 证据：严格分开来源

在 B2 根下找到两个候选（文件哈希见 `summary.json` 的 `namelist_files`）；主线目录未发现
namelist。两个候选都在 B2 目录而非主线目录，不能自动当作主线 MYJ 的配置证据。

| 候选 | 与头属性比较 | 不符/缺项 | 时间与可对应性 |
|---|---|---|---|
| `namelist.input_SZ.6d` | 83 行相符，**9 行不符** | `BL_PBL_PHYSICS`×4（1 vs 头 2）、`SF_SFCLAY_PHYSICS`×4（1 vs 2）、`GRID_FDDA`×1（d01 的 1 vs 头 0）；无缺失键 | `start 2020-07-28 00`—`2020-08-01 00`，与第 6 段的 `SIMULATION_START_DATE` 同日，但仅跨 4 天；**不能覆盖全月，也不能称精确对应** |
| `namelist.input_les.1d` | 22 行相符，**0 行不符**，1 个缺键 | `grid_fdda` 未在 namelist 出现（头 `GRID_FDDA=0`），只记缺项不混算不符 | `start=2020-07-30 23:00`、`end=2020-07-31 02:00`、`restart=.true.`；与这 25 个 LES 文件头（01:00—01:00 后一日）不一致。LES 的 `KM_OPT=2`、`DIFF_OPT=2` 和 `BL_PBL=0`/`SF_SFCLAY=1` 可由头直接确认，namelist 只作候选 |

- `namelist.input_SZ.6d` 有 4 域的 `i_parent_start=[1,67,63,47]`、`j_parent_start=[1,53,44,45]`，
  与头一致；原本 “67    63” 缺逗号的写法已按空白+逗号解析，不再误报。
- 主线没有 MYJ 的 namelist，**无法**验证头里的物理与反馈配置究竟由哪一个 namelist 控制；
  不能把 B2 的 `SZ.6d` 或 LES.1d 当作主线证据。B2 LES 的 `KM_OPT/DIFF_OPT` 是头的
  直接事实；其 namelist 只作旁证，且时间不合格。
- 本报告中所有字段来源优先级为：**头属性（直接事实）> 文件哈希 > 候选 namelist
  （旁证）**；没有把 namelist 的意图值去覆盖 header 事实。

## 6　异常与缺项

- 异常 1（`start_date_change`）：LES B2 `START_DATE` 自 2020-07-30 14:00 起由
  `..._00:00:00` 变 `..._14:00:00`；`SIMULATION_START_DATE` 仍唯一。分类：无法判断。
- 异常 2：`namelist.input_SZ.6d` 与主线头有 9 行不符（见 §5）：至少说明它不是主线的
  完整精确 namelist；差异集中在 `BL_PBL_PHYSICS`、`SF_SFCLAY_PHYSICS`、`GRID_FDDA`。
- 异常 3：`namelist.input_les.1d` 缺 `grid_fdda` 键（1 个缺项），其余 22 个可比项一致，
  但时间范围/restart 标志与 25 个文件头不一致。
- 异常 4（`missing_namelist`）：主线 MYJ 7 月目录未找到 namelist；无法给出配置的
  文件级出处。
- 未发现：缺文件、多余/重复文件、required 字段缺失、域段内配置不唯一、父域链扭曲、
  格点关系不符。不能证实的内容标为“未知/无法判断”，未写成结论。

## 7　限制

1. 仅读全局头属性（及 namelist 文本），**没有读取场**，不能验证网格动力一致性、边界条件、
   实际回传、模式初始化过程或任何结果正确性。
2. 覆盖是文件层的“期望文件起点”核对，不是逐时 Times 审计；逐时连续性以第 32 轮
   `time_continuity_report.md` 为准。本轮没有重选窗口、没有读预测分数。
3. `FEEDBACK=1` 不是实际 feedback 的证据；本报告不推出因果或信息泄漏。
4. `START_DATE` 变化不能被解释为重启；缺少 `wrfrst`、重启日志与 namelist 的连续
   证据时只记“无法判断”。
5. 无主线的 MYJ namelist；两个候选均在 B2 目录，且一个 9 行不符、另一个缺键/时间不符。
   无法确认头属性的配置文件来源。
6. 没有检查 `GRID_FDDA` 是否在运行中实际启用；只报告 header 数值为 0，namelist 候选
   值不同这一事实。

## 8　数字追溯清单

- §0–§4 的主线 837、d01–d04 文件数、28 个组、22 项检查、全部唯一配置字段、
  B2 文件数 25、KM_OPT/DIFF_OPT、日期计数：`nesting_metadata_summary.json` 的
  `counts`、`checks`、`b2`、`mainline_domain_config`；逐值见
  `nesting_metadata_coverage.csv`、`nesting_metadata_domain_segment_config.csv`、
  `nesting_metadata_b2_dates.csv`、`nesting_metadata_field_summary.csv`。
- §5 的 83/9/22/0/1、候选哈希：`nesting_metadata_summary.json` 的
  `namelist_comparison`、`namelist_files`；逐行见 `nesting_metadata_namelist_comparison.csv`。
- §6 的 4 个异常：`nesting_metadata_summary.json` 的 `anomalies`。
- 覆盖期望数：`nesting_metadata_coverage.csv` 的 `n_expected`（由第 32 轮段定义推导；
  不改其 `time_continuity_hourly.csv`）。
