# P0 补计算 REPORT(2026-12-28)

> ⚠ 2026-12-28 22:40 第二轮审稿复核勘误:原 §2 的 P0-2 结论有误(已按下方修正);P0-3 名义覆盖与逐时 Spearman 符号已改。见 `docs/论文/投稿审计/数字一致性审计_v1.5.md`。

- 执行:本会话(接 delegate 指令 m14028)。服务器:10.58.102.22
  (**本轮全程不可达,VPN 断**;看守 job 每 90 s 重试,截至发稿未恢复)。
- 纪律:零编数;所有数字给出可复现来源;训练类 P0 全部处于"脚本就绪、
  阻塞待算"状态,已如实标注,不用本地 2-seed 数冒充 5-seed。

## 0. 一页结论

| P0 项 | 状态 | 结论(已算出部分) |
|---|---|---|
| 1. 主模型 5-seed | **本地 2 seed 已算(修正 y0 口径);3 seed 训练阻塞(VPN)** | 0.8277(+28.3%)/ 0.8215(+28.8%),y0=1.1544;增益点估计 +28.6%;CI 待服务器(见 §1) |
| 2. 选型协议冻结 | ⚠ 原文字备忘有误,已勘误 | 仅早停/checkpoint 明确用 valid;输入排序/架构比较读 144 h 内部探索性验证段;T4.3 是 SI→reg 评估口径错配;无真盲 holdout |
| 3. 概率评估完整重算 | ✅ 本地重算完成(池化口径);逐点 PIT/95% 覆盖/CRPS CI 阻塞 | EDM:平均秩 7.09、全区间覆盖 86.6%、spread–skill 逐时 Spearman **−0.38**(不是单纯欠散,是**不对称**);SwinIR/SI 欠散(两尾超);UNet-small 平均秩 8.08 最接近理想 8.00 但覆盖率 85.01% 仍低于 EDM、CRPS 最差 |
| 4. 不确定性重算 | seed 部分同 1;CV σ 泄漏量化脚本就绪、执行阻塞;预登记未通过陈述**保持** | 2-seed 点估计 +28.6%(修正 y0);CI blocked(原因见 §1) |

**对论文表述的影响(主代理需采纳)**:
1. 第 4 章 EDM/SI 校准的写法要从"欠散"改为**"EDM 不对称:低侧覆盖不足
   为主 + 逐时 spread 与误差负相关;SwinIR/SI 欠散;UNet-small 校准但无技巧"**
   (依据 p03_prob_recheck.md 的 PIT/秩/覆盖/spread-skill 四证据);
2. "测试集"统一改称"内部验证段"(p02 memo §2 冻结陈述可直接引用);
3. 主模型数字待 5-seed 落地后**替换均值/区间**,当前正文的 0.8277 单值
   应加脚注"seed0;N-seed 重算进行中"。

## 1. P0-1 主模型 seed 重复(部分完成)

- **y0 口径**:2026-12-23 勘误(docs/勘误_y0_10m_归一化.md)y0 的 10 m
  通道反归一化错误:旧池化 1.1161 → 修正 **1.1544**(probe json 可追溯)。
  本 REPORT 全部增益均用修正口径。旧 y0 的来源已查明(见 §1.1)。
- 已完成:`p04_seed_bootstrap.py --y0_mode fixed_pooled`
  - seed0 0.8277(**+28.3%**)、s2 0.8215(**+28.8%**);
  - 均值 0.8246、sd 0.0044;增益点估计(2-seed 均值)**+28.6%**;
  - **CI blocked**:逐小时修正 y0 在服务器 y0fix 副本里(本地不可达),
    且 quirk 累计器无法换算(AGL 10 m 层是 u10 与第一模式层的插值混合,
    误差场非纯缩放)—— 不用旧口径 CI 冒充。
- 配置就绪:`gen_seed_configs.py` 已生成 s3(78271)/s4(78272)/s5(78273)
  三个 yml(diff 验证:与基座逐键同、只差 train.seed)。
- **阻塞**:训练需 GPU(服务器);`run_p0_all.sh` 已含训练+84 评估
  (修复后代码,acc_y0 原生正确)+ s2 修复口径重评 + 回传全链,
  VPN 恢复后 `fetch_p0_results.sh sync` 一条命令提交。
- 恢复后动作:`p04_seed_bootstrap.py --y0_mode npz`(自动优先读
  results/phase3_arch_y0fix/,校验池化 y0≈1.1544,出正式 5-seed CI)。

### 1.1 旧 y0 从哪来(答 delegate 问)

- 位置:本地 `results/phase3_arch/p3_arch_reg[_s2]_perhour.npz` 的
  `acc_y0` 键——这两个 npz 是 **2026-12-23 勘误前**的 84 评估产物,
  池化实测 1.11607(= quirk 口径),npz 内无 `acc_y0_quirk` 旧值备份
  (备份只在服务器 y0fix 副本目录);
- 传播:p04 第一版直接读该 acc_y0 → json/md 里的 y0=1.1161、
  增益 25.8%/26.4%;REPORT 初版照抄。已全部改为修正口径。
- 防再犯:p04 现在**自动校验** y0 池化值(≈1.1544 修正 / ≈1.1161 quirk
  显式拒绝出 CI),不依赖人眼记住勘误。

## 2. P0-2 选型与验证协议(✅ 完成)

见 `out/p02_protocol_memo.md`(已加 2026-12-28 22:40 勘误)。要点(以勘误为准):
- 只有早停/checkpoint 明确用 valid;输入排序(阶段1 §三,n=144 小时)与架构比较(阶段3c §1–§3)读的是 144 h 内部探索性验证段;
- 没有记录能证明“选型从未看该段”;T4.3 是 SI 训练权重误接 reg 评估口径(阶段4b §2),不是 1 h 时间对齐;项目代码从阶段1 起 `MAIN_LEVELS` 即 9 层,不存在 11→9 层改动;
- **无未触碰数据**可切真 holdout;替代证据 = 四折 CV(带 σ 泄漏披露)+ ysu 跨参数化零样本;真盲 holdout 需新时段/城市。

## 3. P0-3 概率评估完整重算(池化部分 ✅;逐点部分阻塞)

- **已完成(本地,零 GPU)**:`out/p03_prob_recheck.{json,md}`,四个
  集合臂 ×(秩直方图/PIT 代理/全区间覆盖/spread–skill 组内单调性/
  逐时相关/CRPS/spread-ratio)。判读表:

| 臂 | 平均秩(理想 8.00) | 全区间覆盖(名义 88.24%) | 首箱 | 末箱 | spread/RMSE | 逐时 Spearman | CRPS |
|---|---|---|---|---|---|---|---|
| EDM | 7.09 | 86.6% | +42% | −15% | 0.89 | **−0.38** | 0.3384 |
| SwinIR | 9.00 | 69.2% | +106% | +219% | 0.47 | +0.58 | 0.3993 |
| SI | 8.55 | 79.3% | +54% | +97% | 0.63 | +0.73 | 0.3631 |
| UNet-small | 8.08 | 85.0% | +21% | +34% | 0.83 | +0.02 | 0.4117 |

  (秩 = 0-based 严格小于真值计数;全区间 = [min,max] 名义 15/17=88.24%;
  spread–skill 分四分位组内单调正 = 组内判别有效;数据
  `results/phase3_arch/{tag}_ensemble.json/perhour.npz`。)

- **修正审稿的一个口径点**:审稿写"16 成员平均秩理想值是 8.00,不是 9"
  —— 我们的秩本来就是 0-based(理想 8.00),旧读数 7.09 无口径错;
  但旧报告未写明 0-based 定义,p03 已补定义与 expected 值。
- **阻塞(GPU)**:逐点 PIT 直方图(连续视角)、等尾 95% 预测区间覆盖、
  逐时 CRPS + 日块 CI 需重放 16 成员采样 → `p03b_pointwise_stats.py`
  已就绪(含与旧秩直方图的逐箱交叉校验设计),在 `run_p0_all.sh` 里
  第一步执行。

## 4. P0-4 不确定性重算(部分完成)

- seed 方差:见 P0-1(2-seed 临时;5-seed 阻塞);
- **CV σ 泄漏量化**:`p0_cv_sigma_quantify.py` 就绪(每折按 40_stats
  同一 Accumulator 语义重算折内 train σ vs 基座 normalize_config.json);
  执行阻塞(需读服务器 npz);
- 判读线已预置:<1% 披露即可、1–3% 抽一折重训验证、>3% 四折重训;
- **四折 CV 预登记判据"未通过"的陈述保持不变**(正文 v2 已承认:
  均值差 3.67 > 2、极差 15.70 > 4、f2 第 0 轮早停)——本补算不推翻
  该披露,σ 修正只会改变泄漏量化数字。

## 5. 产物清单

```
docs/论文/投稿审计/补算_20261228/
├── REPORT.md                          # 本文件
├── scripts/
│   ├── p03_prob_recheck.py            # ✅已跑(本地)
│   ├── p03b_pointwise_stats.py        # 阻塞待服务器(逐点 PIT/覆盖/CRPS)
│   ├── p04_seed_bootstrap.py          # ✅已跑(2-seed 临时)
│   ├── gen_seed_configs.py            # ✅已跑(生成 s3–s5 yml)
│   ├── p0_cv_sigma_quantify.py        # 阻塞待服务器
│   ├── run_p0_all.sh                  # 服务器总编排(sbatch 单作业串行)
│   └── fetch_p0_results.sh            # sync(上传+提交)/ pull(取回+正式重跑)
├── out/
│   ├── p02_protocol_memo.md           # ✅协议冻结备忘
│   ├── p03_prob_recheck.{json,md}     # ✅
│   ├── p04_seed_bootstrap.{json,md}   # ✅(2-seed 临时)
│   └── (p03b_pointwise_*.json、p0_cv_sigma_quantify.* 待服务器)
└── (5-seed 正式 p04 重跑后覆盖写 out/p04_seed_bootstrap.*)
```

configs/深圳/phase3_arch/config_wind_canvas_p3_arch_reg_s{3,4,5}.yml
(由 gen_seed_configs.py 生成,属 P0-1 一部分)。

## 6. 阻塞与恢复清单(VPN 恢复后 10 分钟内可全部进入队列)

1. `bash docs/论文/投稿审计/补算_20261228/scripts/fetch_p0_results.sh sync`
   —— 上传 + sbatch `run_p0_all.sh`(p03b×4 → s3/s4/s5 训+评〔修复后
   代码,acc_y0 原生正确〕→ s2 修复口径重评 → CV σ 量化);
2. 训完 `... fetch_p0_results.sh pull` —— 取回 5-seed npz + out/ +
   y0fix 副本(seed0/s2),本地 `p04_seed_bootstrap.py --y0_mode npz`
   出正式 5-seed 均值/区间(自动校验 y0=1.1544);
3. 更新本 REPORT §0/§1 的正式数字,通知主代理改正文三处。

预计 GPU 时:p03b 四臂 ×~15 min + 三次训练 ×~20 min + 四次评估
(s3–s5 + s2 重评)×~10 min ≈ **2.7 h 单卡**。

## 7. 红线自检

- 本 REPORT 每个 ✅ 数字均来自 out/*.json(脚本可重放),未手抄;
- 阻塞项全部显式标注"阻塞",未用任何替代数字冒充;
- 旧数值(0.8277、7.09、CRPS 0.3384 等)未被覆盖,补算目录独立;
- 自建项提示:ensemble 重放/σ 重算所用 split 与 normalize 均为项目
  自建口径(WRF 模拟数据 + 项目重建统计,非老师提供实测)。
