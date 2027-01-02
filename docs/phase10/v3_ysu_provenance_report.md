# 第47轮：YSU 迁移实验的数据来源与执行证据审计

**结论：未发现与第46轮执行证据相矛盾的事实。** 本轮只读 CPU 审计（无 GPU、无前向、无评分），90 个布尔检查全部通过，108 条抽样比较的 max|Δ|=0、逐位相等。不能因此推断全月所有帧或模型内部没有其他问题；覆盖与限制见末节。

## 1. 审计口径与覆盖

- 任务单：`paper1_local/v3/task47.txt`（sha256 `402789be…37fc`）。
- 基线提交 `f6913193…`；本轮在独立工作树 `experiment/phase10-v3-ysu-provenance` 上只读，未改旧 RUN、未改四折权重、未做推理。
- 18 时次并集（先列分母）：四折各首末 8 个时次 ∪ Round32 分段起点前 1 h 与起点 6×2 个时次，去重后 **8+12−2=18**：
  `07-04T00, 07-05T23, 07-06T00, 07-10T23, 07-11T00, 07-15T23, 07-16T00, 07-17T23, 07-18T00, 07-20T23, 07-21T00, 07-24T23, 07-25T00, 07-25T23, 07-26T00, 07-28T23, 07-29T00, 07-31T23`（UTC）。
- 每折 Round3 测试时次 168 个、连续且唯一；四折合计 672 个、唯一。18 个时次都唯一落在某一折测试集内。

## 2. 配置、静态量与权重（四折×两路径）

- 8 份 YAML 的 `data.scheme` 全为 `myj`（不是 YSU 单独训练）；同一折 R3/V2 的 `statics_dir`、`normalize_config.json`、`split.json` 路径一致；目标层均为 23 层、`include_w=true`，输入组一致。R3 的 `return_agl_tables=false`，V2 为 `true`（V2 才有的辅助表开关）。
- 四折 `statics.npz` 的 sha256 均为 `b00b865f…c602d3`，与第44轮冻结的 static_sha256 相同；8 个 checkpoint 的 sha256 均与第44轮冻结权重一致（只做哈希比对，不加载推理）。
- 每折源 `normalize_config.json` 只有 `myj`（没有 `ysu`）；第46轮派生文件恰好添加 `ysu` 且 `ysu==myj`、原 `myj` 未改动。派生文件的 sha 与 46 轮 stats 相符。四折源/派生的 sha 各不相同，不能把一折的归一化套给另一折。
- 复现 `DatasetWindCanvas` 的过滤规则：每折取到 168 个 `_ysu_` 且分钟为 00 的细端文件，首末分别为
  f1 `0704T00 → 0710T23`、f2 `0711T00 → 0717T23`、f3 `0718T00 → 0724T23`、f4 `0725T00 → 0731T23`；与第46轮 stats 的 loader 四项全部一致。粗端相应 `c_ysu_*` 存在。没有把 MYJ 的缓存混入。

## 3. 分段头与时段

18 时次×2 域共 36 个文件头。物理选项一致：`BL_PBL_PHYSICS=1`、`SF_SFCLAY_PHYSICS=1`、`SF_SURFACE_PHYSICS=2`、`FEEDBACK=1`。投影一致：`MAP_PROJ=3`，`TRUELAT1=TRUELAT2=30`，`STAND_LON=113`; d01/d04 的 `DX=DY` 分别 27000/1000，`GRID_ID` 1/4、`PARENT_ID` 0/3、`PARENT_GRID_RATIO` 1/3、`MMINLU=MODIFIED_IGBP_MODIS_NOAH`。d01 每文件 24 个 Times，d04 每文件 6 个 Times；所选帧 d04 均为 index 0，d01 的 index 恰为小时序号，36 个目标时次均可唯一匹配。
- `START_DATE` 在 18 个样本中出现 9 个不同值，`SIMULATION_START_DATE` 出现 7 个不同值。这些日期字段本身不区分重启、续算或起报改变，本轮不据此分类。
- 必需字段：d04 15 个、d01 11 个在 36 个文件均无缺项（用原文件变量清单直接检查，而不引用空 `missing_required_fields`）。d04 有 `U10/V10`、有 `HGT/PHB`，无 `COSALPHA/SINALPHA/MAPFAC_M`；d01 在抽样文件上有 `U10/V10`，无 `COSALPHA/SINALPHA/MAPFAC_M`。

## 4. 原始 YSU 帧到缓存

对 18 时次从 YSU WRF 原文件按第20/21号提取脚本的实际切片重读，比较 npz：d04 的 `U`/`V`（前40层）与 `U10/V10`，d01 的 `U/V`（前40层），共 **18×6=108 行比较、56,810,160 个元素**。全部逐位相等：`max|Δ|=0` 于每一变量；`n_mask=0`，`n_finite=n`，无 NaN/Inf；形状与 npz 一致。读取时使用 netCDF4 的自动掩码状态并同时记录 `np.ma.getmaskarray` 与非有限数。
- d04 U 形状 (40,99,121)、V (40,100,120)，u10/v10 (99,120)；d01 c_u (40,150,181)、c_v (40,151,180)。两组 U/V 是原生交错数组，缓存不做去交错；`U10/V10` 为质量点。d01 缓存中没有 U10，46 轮的 y0 10 m 是最低层 U/V 去交错后再用细端 sigma 标准化的代理量，不是 U10。
- 缓存提取不读 `COSALPHA/SINALPHA/MAPFAC_*`，也不做旋转或地图因子缩放；原变量单位 U/V/U10/V10 为 m s−1。`HGT` 单位为 m（`Terrain Height`），`PHB` 为 m2 s−2。水体 `water_fine` 来自静态清单的 MODIS `modis_landuse_20class_15s_with_lakes` 类别 17（water）与 21（lake）面积分数之和；这是旧静态处理、非本轮独立重读 geog 文件。

## 5. 第46轮执行证据的差异

- 交付脚本 sha256 `b2413ebe…` 与该次日志中运行的冻结脚本 `385638d9…` 不同。逐行 diff 只涉及 B0 重复统计的记账：旧版在循环内全表搜索 `method=="B0"` 追加 dup 行（造成 4 个 `dup_same_*` 检查为 false），新版删掉这些并在汇总后按 key 去重求和；没有改数据路径、掩码、前向或损失。对应最终日志 `checks_true=781`，`checks_false` 正是那 4 项；随后交付版以同一批原始输出重算 B0 记账后全过。这是应披露的**预注册后脚本/bookkeeping 修订**，不是新推理结果。
- 最终成功运行的日志首行 `PROGRESS 48 ... elapsed=351s`（此前是 `times` 审计阶段），本次会话调用没有 `--resume-times`；因此这次结果不是复用旧 `times.csv`。`--resume-times` 分支会清空 miss，这正是本轮要独立重查字段的原因。

## 6. 限制与未解决

- 只覆盖 18 时次并集（d01/d04）；未重读全 672 时次的全部头部，也未重读全部缓存；未加载模型做前向，未重算动态高度 LUT（引用第44/46轮冻结文件与摘要）。
- 两域头信息证明的是文件声明；不证明控制器实际反馈/信息泄漏（`FEEDBACK=1` 只是配置值），也不证明因果。
- 没有用 WRF 模式源码/namelist 解释 `START_DATE` 的 9 个值和 `SIMULATION_START_DATE` 的 7 个值；不能把它们分类为重启/续算/起报改变。
- 水体面积来自既有静态元数据，未在本轮从原始 geog 重算；`HGT` 单位从文件头取得。
- 本审计仅确认“缓存与原始抽样帧一致、配置/哈希与声称一致、两份脚本仅差 B0 记账”；不保证全月所有时次、全部数据切片或作者其余解释均正确。若需全量，另立任务。

## 7. 输出与复核

`results/phase10/v3_ysu_provenance_20270102T101908ZZ/`：`18hours`/`configs`/`headers`/`times`/`raw_vs_cache` CSVs，`summary.json`（90/90，另含 102 个键）。脚本 `scripts/outline/172_phase10_v3_ysu_provenance.py`，测试 `tests/test_phase10_v3_ysu_provenance.py`。本报告不含原始场、路径、凭据或论文。所有输入数据、静态和缓存均为项目自建/项目内产物，不是导师直接提供的新文件。
