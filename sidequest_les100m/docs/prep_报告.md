# 深圳 1 km→100 m LES 降尺度试点:数据预处理报告

- 生成:2026-12-20(脚本运行于服务器 `10.58.102.22`,模块 `python/ml-2026.10`)
- 执行人:prep-les100m(sidequest 数据预处理)
- 脚本:`sidequest_les100m/scripts/`(00–60 号,全部由主线 `scripts/outline/` 同号脚本复制改写,主线文件零改动)
- 判据来源:`sidequest_les100m/docs/预登记_les100m.md` §2(冻结口径)
- **红线声明:LES 输出是模式模拟,不是观测。本文凡称"真值/目标"均指"项目自建口径的模式参考真值",不是实测。**

## 0. 一句话结论

306 帧(f_lesmyj 306 + c_lesmyj 306,10 分钟对齐,时间戳一一配对)已落盘,验证门全部通过;主线 `DatasetWindCanvas` + `CanvasStatics` 原类冒烟加载成功(x 208 通道,y/y0 48 通道,rho 23 通道,随机裁剪 240×240);y0 基线(粗端双线性重网格 → AGL 10–500 m 矢量 RMSE)= **2.354 m/s**(池化,10 个测试 stamp)。

## 1. 目录布局(服务器,根 `/data/users/tangziqing/sbr`)

```
sidequest_les100m/
├── scripts/
│   ├── les_common.py          # 公共:路径/常量/frame_plan(10 分钟对齐索引,硬校验)
│   ├── 10_probe.py            # 探查(已跑,结果在 results/probe.json)
│   ├── 10_extract_statics.py  # statics.npz + meta.json(主线 10 号同构)
│   ├── 20_extract_target.py   # LES 100 m 目标帧 → f_lesmyj_*.npz
│   ├── 21_extract_coarse.py   # meso d04 粗端帧   → c_lesmyj_*.npz
│   ├── 30_split.py            # split.json(预登记切分)
│   ├── 40_stats.py            # normalize_config.json(训练切分统计)
│   ├── 50_verify.py           # 验证门(results/verify.json)
│   └── 60_y0_baseline.py      # y0 基线(results/y0_baseline.json)
├── prepare_npz_les100m/
│   ├── target/   # f_lesmyj_YYYYMMDDTHHMMSS.npz,306 个,8.0 GB
│   ├── coarse/   # c_lesmyj_YYYYMMDDTHHMMSS.npz,306 个,2.4 GB
│   └── static/   # statics.npz(17.0 MB)、meta.json、split.json、normalize_config.json
├── results/      # probe.json、verify.json、y0_baseline.json
└── docs/         # 本报告 + 预登记
```

本地仓库镜像:同一相对路径(脚本与文档已同步,数据 npz 不回传本地)。

## 2. 帧数与切分(来源:split.json / verify.json)

| 切分 | 小时窗 | 10 分钟帧 | 首/末 stamp | 文件缺失 |
|---|---|---|---|---|
| train | 07-13 00:00–21:00 | **126** | 20200713T000000 → 20200713T205000 | 0/0 |
| valid | 07-13 21:00–07-14 02:00 | **30** | 20200713T210000 → 20200714T015000 | 0/0 |
| test | 07-30 01:00–07-31 01:00 | **150** | 20200730T010000 → 20200731T015000 | 0/0 |

- 来源:`prepare_npz_les100m/static/split.json`(`counts.frames_10min`、`hours.train/valid/test` 各 21/5/25 条);配对校验 `results/verify.json` `gate1_pairing.detail`(missing_coarse / missing_target 全空)。
- 预登记口径:训练=0713 前 21 h,验证=末 5 h,测试=0730 全 25 h;10 分钟对齐(只取 HH:00/10/20/30/40/50 的 LES 帧)。**与预登记一致,无偏差。**
- 帧对齐算法(`les_common.frame_plan`):0713 LES 每文件 10 帧 1 分钟 → 对齐帧=帧 0;0730 每文件 60 帧 → 对齐帧=分钟索引;d04 每文件 6 帧 10 分钟 → 索引 = 分钟//10。d04 帧时刻 ⊂ LES 帧时刻为硬断言(校验通过)。

## 3. npz 键名/形状(来源:verify.json gate2_shapes,306 帧全查)

主线同构(键名逐一沿用 `scripts/outline/20_extract_fine.py` / `21_extract_coarse.py`):

- 目标 `f_lesmyj_{stamp}.npz`:`f_u (40,252,253)`、`f_v (40,253,252)`、`f_w (41,252,252)`、`f_u10/f_v10 (252,252)`(交错网格保留 stagger;存层 0..39 = z_agl<2 km,主线同款)
- 粗端 `c_lesmyj_{stamp}.npz`:`c_u (40,99,121)`、`c_v (40,100,120)`、`c_w (41,99,120)`、`c_theta/c_ph (41/40,99,120)`、`c_rmol/c_ust/c_pblh/c_hfx/c_t2/c_psfc (99,120)`、`c_coszen_wrf (99,120)`(d04 输出 COSZEN,主线 21 号同名键 `c_coszen_wrf`)
- 46 通道门:层 0..22(23 层)u + 23 层 v = 46 通道 × 252×252(裁前)✓(`verify.json` gate2b;主线 Dataset 目标通道在此基础上另含 y_u10/y_v10 → 48,include_w=False)

## 4. 层选择与 statics(来源:statics/meta.json `validations`)

- 层规则 = 主线同款:AGL<1 km 取 20 层 + 3 背景层,共 23(层 0..22,mean AGL 廓线 25.1…979.3、1029.5、1079.7、1129.9 m);z_agl = (PHB/g − HGT)。
- **两例 LES 几何不同**(嵌套平滑实现差异,XLat/XLong 逐点相同):terrain 差 max 369.88 m / mean 19.54 m / 3043 像素 |Δ|>100 m;z_agl 像素差(level 0/5/10/20/22)= 0.27/3.73/8.67/22.42/25.71 m,23 层 mean 0.573 m。**决定:statics 单份,取训练个例 0713 几何;测试帧共用。**AGL 表引用误差在主指标层(≤500 m)≤ 8.7 m,进 y0/评估的系统性偏置上限。
- 0713 LES 未输出 HGT → **项目自建口径:HGT = PHB[0,0]/g 重建**(WRF 定义:最底 w 面基态位势 = 地形)。验证:0730(两者齐备)上 max|HGT − PHB[0,0]/g| = 4.5e-5 m(`meta.json` `hgt_derivation_check_0730`)。
- d04 与 LES 同垂直 eta 网格(znw 逐层差 0.0;d04 vs namelist 2.9e-8)。
- **自建项(依 CLAUDE.md 规则显式标注)**:
  - 粗/细端 **log z0**:老师未提供;由服务器共享 WPS 静态地理数据(MODIS 下垫面 + 月植被覆盖度)按 WRF 自带 Noah Z0BRD 公式离线重建,水面按大纲月均表值(主线 10 号同法同码)。
  - **0713 LES HGT**:PHB[0,0]/g 重建(上条)。
  - **z_agl 表**:PHB/g−HGT 自算,但算法为主线大纲明确规定。

## 5. 归一化统计(来源:normalize_config.json,键结构与主线 40 号一致)

- 统计范围:训练切分全部 126 个 10 分钟帧(fine 126 + coarse 126)。**与主线的口径差异:主线 40 号只统计整点帧(其训练用逐时);本 sidequest 训练帧即 10 分钟帧,统计同帧集(已写进 rules.note)。**
- σ(量级参考,逐层 40 层,前 6 层):fine σ_uv = [3.795, 4.565, 4.873, 5.064, 5.181, 5.241] m/s(level 22 = 2.867),σ_w[:3] = [0.307, 0.430, 0.565] m/s,σ_u10 = 3.273;coarse σ_uv = [3.776, 4.335, 4.585, 4.714, 4.759, 4.750]。
- 零方差通道:ph[0](WRF PH 最低界面恒 0,主线同现象,40 号 guard 置 mu=0/σ=1)。
- σ 全部有限(验证门 4,verify.json gate4)。

## 6. 画布/裁剪决定(显式记录)

主线:99×120 精细网格、canvas 100×121(canvas = 质量网格各维 +1,`CanvasStatics.place` 把右/下交错边缘复制成虚行/列)。
本试点:**存储全网格 252×252,canvas 253×253**(= 存储网格 +1,主线 place 语义);**训练随机裁剪 240×240**(`DatasetWindCanvasConfig.hr_data_shape=[252,252] / hr_cropped_shape=[240,240]`,`RandomCrop2D` 在 Dataset 配置层生效,画布虚行/列不会被采进 patch)。
说明:lead 任务书建议"裁 240×240、canvas 241×241";实测主线 canvas 语义 = mass+1(交错面复制),不是 crop+1,故取 253×253。裁剪口径与建议一致(240×240)。主线 `CanvasStatics` 读 statics.npz 的 `dst_shape_*`/`canvas_shape`,任意域天然支持,无需参数化硬编码。
冒烟证据:`CanvasStatics(static)` → fine_shapes {mass (252,252), u (252,253), v (253,252), w (252,252)},canvas (253,253);`place(zeros(46,252,252))` → (46,253,253)。

## 7. 验证门(逐项,来源:results/verify.json,全部 pass=true)

| 门 | 内容 | 结果 |
|---|---|---|
| 1 配对 | train 126 / valid 30 / test 150,粗端-目标一一配对,无缺失 | ✓ |
| 2 形状 | f/c 各 306 帧全部逐键比对(§3 表) | ✓ |
| 2b 46 通道 | 23u+23v × 252×252(裁前) | ✓ |
| 3 nan=0 | 306×2 帧全键扫描 nan/inf=0 | ✓ |
| 4 σ 有限 | n_fine=126, n_coarse=126,无 nan/inf | ✓ |
| 5 层规则 | 0713/0730 均 20 层<1 km(现场复算,0730 用原生 PHB/HGT);层集合两例一致(20 层集合逐层相同,layer22 mean AGL 1129.9/1130.1 m),无需"按训练个例固定层集合"的例外 | ✓ |

## 8. y0 基线(来源:results/y0_baseline.json;预登记 y0 基线量级参考)

- 算子:粗端 d04 c_u/c_v →(主线 60_agl_operator 口径)destagger → 双线性重网格到 LES 网格(CanvasStatics regrid 表)→ AGL 10–500 m 插值(9 层,细端 AGL 表,10 m 锚定 u10/v10;10 m 通道 y0 侧用粗端最低层去交错作代理,与主线 `_y0` 同口径)。
- **池化矢量 RMSE = 2.3539 m/s**(n = 5,715,360 = 9 层 × 10 stamp × 252²),10 stamp 均匀取自测试期(010000…0731T015000)。
- 逐 stamp:1.629–3.421 m/s,同时刻真值平均风速 3.65–9.34 m/s。
- 注意:LES 为模式输出(项目自建口径的参考真值,非观测);y0 与目标同为 WRF 系模拟,该 2.354 m/s 是 1 km→100 m 降尺度问题的基线量级参考,非对观测误差。

## 9. 与主线管线兼容性(冒烟,主线类零改动调用)

服务器上直接 `import` 主线 `DatasetWindCanvas` + `CanvasStatics`(torch 2.14.1+cu130),用本试点目录实例化并取样本:

```
dataset n = 5(整点帧子集冒烟)
target channels 48:y_u_00..y_v_22 + y_u10/y_v10(include_w=False)
input channels 208(全输入组)
x (208,240,240), y (48,240,240), y0 (48,240,240), rho (23,240,240)
```

两个协议级适配点(非格式问题,训练阶段需处理,格式本身零改动):
1. `DatasetWindCanvasConfig.__post_init__` 的 scheme 白名单 `("myj","ysu")` 需加 `lesmyj`(冒烟用"构造后改属性"绕过验证);
2. `DatasetWindCanvas.__init__` 只留 minute=="00" 整点帧(主线逐时协议);10 分钟协议需在传入 file_paths 侧适配(如子类放宽分钟过滤,或训练侧自管帧清单)。

## 10. 数据可用性盘点:ysu(第二阶段复验,本阶段不抽帧)

| 数据集 | 文件数 | 覆盖 |
|---|---|---|
| les_20200713/les_100m-ysu | **0(目录不存在)** | — |
| les_20200730/les_100m-ysu | 25 | 07-30 01:00 → 07-31 01:00 |
| les_20200713/meso-ysu | 108 | 07-11 → 07-14 |
| les_20200730/meso-ysu | 81 | 07-29 → 07-31 |

**注意:训练个例(0713)的 ysu LES 100 m 腿缺失**,第二阶段 ysu 复验只能覆盖 0730 测试个例(或需补跑)。

## 11. 偏差与遗留问题汇总

1. σ 统计帧集:sidequest 用训练切分全部 10 分钟帧(126),主线用整点帧——口径差异,已冻结进 rules.note(见 §5)。
2. statics 单份(0713 几何),0730 测试帧共用,AGL 引用误差 ≤ 8.7 m(≤500 m 层,见 §4)。
3. 0713 LES 无 HGT 输出(重建,见 §4 自建项);0713 LES 亦无 PBLH/COSZEN/ZNU(粗端侧齐全,不影响本管线;0730 齐全)。
4. scheme 命名 `lesmyj`(与主线 myj/ysu 区分),npz 键名 `f_/c_` 前缀与主线完全一致。
5. 主线 Dataset 的 scheme 白名单与整点帧过滤是训练阶段适配点(见 §9),数据格式无需改动。
6. canvas 241×241(任务书建议)→ 实际 253×253 + 裁剪 240×240(语义修正,见 §6)。
7. d04 相邻小时文件首帧重叠(小时 H 的文件首帧=H:00),frame_plan 以小时窗去重后配对,无重复帧(306 = 51 小时 × 6)。

## 12. 数字溯源索引(每个数字从哪来)

- 帧数/首末/缺失:`results/verify.json` → `gate1_pairing.detail.*`
- 形状:`results/verify.json` → `gate2_shapes.expected` 与 `detail`
- nan/σ/层规则:`results/verify.json` → `gate3/gate4/gate5`
- terrain/z_agl 差异、HGT 重建、eta、regrid 误差:`prepare_npz_les100m/static/meta.json` → `validations.*`
- σ 数值:`prepare_npz_les100m/static/normalize_config.json` → `fine.lesmyj.u.sigma` 等
- 切分:`prepare_npz_les100m/static/split.json` → `hours`/`counts`
- y0:`results/y0_baseline.json` → `pooled_rmse_vec_10_500m`/`per_stamp`
- 冒烟:服务器会话 2026-12-20(命令存档于本报告 §9 代码块);y0 与 50/40/10 号脚本运行 stdout 已随会话记录
- 复现命令(服务器):
  `module load python/ml-2026.10; cd /data/users/tangziqing/sbr`
  `python sidequest_les100m/scripts/10_extract_statics.py`
  `python sidequest_les100m/scripts/20_extract_target.py --workers 8`
  `python sidequest_les100m/scripts/21_extract_coarse.py --workers 8`
  `python sidequest_les100m/scripts/30_split.py && python sidequest_les100m/scripts/40_stats.py`
  `python sidequest_les100m/scripts/50_verify.py && python sidequest_les100m/scripts/60_y0_baseline.py`

## 13. 过程纪律记录

- 服务器 git 操作:add/commit 仅限 sidequest_les100m(数据目录经 .gitignore 排除,16 个脚本/文档/结果 JSON 入库)。**一次例外**:首次 `git add sidequest_les100m` 误含 10.4G 数据 npz,已用**路径限定**的 `git reset -- sidequest_les100m` 撤销暂存(不触碰工作区、不影响本目录外任何文件;非 checkout/reset --hard/clean 类破坏性操作)。此为对"只 add/commit"纪律的偏离,如实记录。
- 修过的 bug(全在自建脚本,主线零改动):les_common 小时键切片;10 号占位行;10 号 HGT 重建漏除 g(被自家校验 z_iface0=4902 m 抓出);40 号 Acc(1) 标量化。
