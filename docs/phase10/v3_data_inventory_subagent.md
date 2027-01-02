# Phase 10 第 38 轮 — 只读数据盘点子代理摘要

**子代理**：`v3-data-inventory`（唯一一个；完成，已停止，不再续派）。
**授权范围**：两个先前已授权的数据根，只读元数据与 `Times`；未读场值，
未创建或写入任何文件，未训练、推理、扩容或提交。
**状态**：完成并回传。下面的来源只用别名，不含私有路径。

## 与基线（f4fbfa1）的差异

- 逐组比对：**35 组**（`case01_Shenzhen` 29 组、`case02_Typhoon_WindFarm`
  6 组）；新增 0、删除 0、组级变化 0；1015 项核对 **0 不符**。
- 目录内 3009 个 wrfout 文件（2573 + 436）与 2 个 namelist，0 个软链接。
  没有观测、`met_em`、`wrfinput`、`wrfbdy`、`geo_em` 等独立驱动文件。
  wrfout 最晚 mtime 2022-11-29。
- 未发现新增月份、观测、独立驱动、单向嵌套证据或新增 LES/台风域。下面
  的线索是旧有数据中被重新看见的内容，不是新增组。

## 日期、采样与分段（UTC）

| 组类 | 首→末 | 文件步长 / 帧距 |
|---|---|---|
| 主月 myj/ysu 四域 | 07-01 00:00→07-31 23:50 | d01–d03 1440/60 min；d04 60/10 min |
| 0713 三个 LES | 07-13 00:00→07-14 02:00 | 10/1 min |
| 0713 meso-myj/ysu 四域 | 07-11 00:00→07-14 23:50 | 同主月结构 |
| 0730 两个 LES | 07-30 01:00→07-31 01:59 | 60/1 min |
| 0730 meso-myj/ysu 四域 | 07-29 00:00→07-31 23:50 | 同主月结构 |
| case02 0910/0911 LES | 2009-09-10、09-11 各自 00:00→23:59 | 10/1 min |
| case02 meso_Muji 四域 | 2009-09-09 00:00→09-13 00:00 | d01–d03 360/60；d04 60/10 min |

- 0713 30 m LES 全 157 个文件的 `Times`：1561 个唯一 1-min 帧，无重复、
  相邻 +1 min；在当前目录/头层没有基线曾引用的约 4 h 丢失。
- 其余组只核了文件名/计数，**中间帧连续性未核**。
- 新线索（不是基线已确认）：主月 myj d01 逐文件出现 **8 段**、ysu d01
  **9 段**（分段由文件/变量集变化判断；未据此断言重启）；`meso_Muji`
  d01 8 段。0713 三个 LES 的变量集大小不同（82/82/223）。
- 唯一 namelist 候选在 0730 目录：`namelist.input_les.1d`（max_dom=1、
  feedback=0、restart=.true.）和 `namelist.input_SZ.6d`（max_dom=4 但
  数组 6 列、feedback=1、grid_fdda=1,0,0,0、sst_update=1）。mtime 在
  基线日期之前；它们不是已归档运行配置的证明，且 `grid_fdda` 与 wrfout
  首文件 `GRID_FDDA=0` 不一致。

## 字段与配对障碍

- 35 组均有 `U,V,W,U10,V10`、`PH,PHB,MU,MUB`、`T,THM,T2,TH2,Q2,QVAPOR,
  PSFC,P,PB,CLDFRA`、`ALBEDO,TSK`、`HFX,LH,QFX,GRDFLX,OLR`、`XLAT,XLONG`；
  `bottom_top=61`（stag 62）、`MAP_PROJ=3`、`TRUELAT1=TRUELAT2=30`、
  `PH/PHB` 齐全。
- 关键缺名：0713 `les_100m-myj`、`les_30m_gld-ysu` 缺 `HGT`、
  `COSALPHA/SINALPHA`、多种下垫面变量、`PBLH/EL_PBL`、`RAINCV/RAINNCV`、
  `ZNU/ZNW/ZETATOP`；case02 LES 缺旋转、LAI/TSLB/SMCREL/TMN、PBLH 等；
  主月 ysu 全月缺 `COSALPHA/SINALPHA` 和 `MAPFAC_*`；主月 myj 多段缺。
- 网格/中心：0713 的 100 m、30 m 与 d04 的中心互不相同；0730 100 m 与
  d04 中心也不同；只有网格比约为 9×/27×，需坐标重叠或重映射（未做）。
  case02 LES 与 `meso_Muji` d04 同中心，几何候选最直接，但为 2009 年
  9 月、`STAND_LON=110.48`，不能当作 case01 的独立月份。
- 时段：0713/0730 的 LES 窗口嵌在配套 meso 内；0730 25 h 与 Fold4
  窗一致但还需时间聚合。未读任何 Fold4 或评分文件。

## 未核事项

除 0713 30 m LES 外未逐帧核连续性；d02/d03 未逐文件扫；d04 仅边界与首尾
抽样。未做坐标重叠、聚合、掩膜、高度换算、旋转推导；未检 fill/有效值，
未读场值、统计、绘图、评分、日志或使用史。未跟随软链、未越授权根；
“根外不存在”不能断言，结论仅代表两个授权根当前可见内容。
