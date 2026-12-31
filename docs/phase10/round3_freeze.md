# Phase 10 第三轮训练前冻结（27→1 km, seed 78269, 四折）

## 0　分支、边界与状态

- 工作分支 `experiment/phase10-round3`，从 `origin/research/phase10-round2-review`
  （起点 `c5c855d`）新建。`main`、论文、历史实验结果均不修改。
- 本轮只做 27→1 km、回归网络、seed 78269 的四折内部验证；不启动 D/E，
  不增跑其他 seed/跨度，不使用旧 `130_phase10_review.py` 的六天窗口，
  不使用与六天窗口绑定的旧 `132` 结果。
- 本文件与 `139_phase10_round3_results.py`、`140_phase10_round3_direct_shear.py`、
  `141_phase10_round3_diag.sh` 在服务器 check 之前提交。check 写入
  `$RUN/code.txt` 和 `$RUN/loaders.json`；从 check 到 eval 完成不再改变代码。
  若检查失败要改代码，另记差异并用新 RUN 重新冻结。

## 1　数据与折清单（沿用第二轮 D1，不重建）

- 唯一月份：2020-07。没有独立天气过程月份；四折均为同月内部验证。
  此前所有选型/训练/评估也使用这一份七月数据，不能称为独立盲测。
- 冻结清单：`results/phase10/round2_20261230T095638Z/d1/`，包括
  `fold_hours.csv`、`fold1..4` 的 `split.json`、`fold_b1_bias.csv`、
  `thresholds.csv`、`matches_with_ids.csv`、`fold_file_hashes.csv`、
  `excluded_hours.csv` 及逐折归一化统计（`fold*/normalize_config.json`）。
  不使用 24、133–135 重建清单。
- 四折实际 train/valid/test 小时数为 480/48/168、432/72/168、
  432/72/168、456/72/168；每折 test 168 h，四折合 672 h。
  测试窗口依次为 07-04–10、07-11–17、07-18–24、07-25–31。
- D1 的 24 h 隔离清单保持不变：train 与 valid/test 的间隔均 >24 h
  （`time_gaps.csv`、`leakage_checks.csv`）。不改隔离集、不关闭断言。
- 每折阈值、训练中位 V100、`group_fold` 与 B1 偏差均取该折的冻结文件：
  `fold{1..4}_d02_myj_weather_R.csv`、`fold_b1_bias.csv`。不跨折合并统计量。
- 四个静态目录、四个配置目录及归一化文件沿用第二轮（`configs/深圳/phase10_round2/`,
  `data/DL_result/...` 仅服务器）。check 记录实际文件哈希与入口，不符合即停。

## 2　模型与训练配置（不调参）

- 架构/损失/优化：WindCanvas 回归网络；L1；AdamW；学习率 0.0002；
  最多 150 轮；验证早停 40 轮；沿用随机裁剪验证；不据留出误差调参。
- 首折核对网络输入 72+95=167 通道、输出 72；检查非有限值、跳过批次。
- 每折记录最佳轮、验证损失、训练曲线、耗时、显存、checkpoint SHA256。
  现有同名结果目录触发保护，不自动续训/删除；遇到故障只可核对后恢复未完成折。
- 全部四份 checkpoint 过 `checkpoints.sha256` 后才统一评估。

## 3　预注册判据与结果表

1. **fold_metrics.csv**：每折及每 UTC 日报告 B0/模型水平风 RMSE、G、D_total、
   D_uniform、D_spatial、D_speed、D_turning。B1 按 `fold_b1_bias.csv` 的
   训练期域均误差重算总 MSE（`b1 = base_total − 2·(μu·base_mean_err_u +
   μv·base_mean_err_v) + μu² + μv²`）。B2 是可选，本轮不计算。
2. **turn.csv**：按 UTC 连接 `foldN_d02_myj_weather_R.csv` 的 `group_fold`，
   常规 − 高转向 = ΔD_spatial。八层等权；逐折报告 Δ 与两组基线难度；
   汇总为四折 Δ 等权均值、各折符号与留一折范围；合并所有小时只作诊断。
   按 C1 用训练中位速度×昼夜给出共同支持调整；另列 d01 敏感性。
3. **pairs.csv**：固定 `matches_with_ids.csv`，主表只取 d02、scope=fold、
   matched=True：近组 control、远组 utc；`D_spatial(control) − D_spatial(utc)`，
   先按远组 UTC 日平均、再 UTC 日等权。control_weight 是复用次数，不再乘。
   主表 83 对、14 个暴露日；剔除任一端 30–31 日为 51 对；scope=day 31 对；
   d01 与 d02 分开报告。同时报告有效日、不同对照数、逐日留一、风速差、
   昼夜、HFX、PBLH、转向分布；按相同日权重先聚合内积再求订正场余弦与幅度比。
   绝对收益差异要对照基线难度；若只在月底同现，不能归因于风型覆盖。
4. **shear.csv**（探索项）：7 个相邻层对及 30–100、100–500、30–500 m 三组，
   由 `acc_sh`/`acc_sh_y0` 的 `[:,1:8,0,:]`、`acc_agl`/`acc_y0` 的
   `[:,1:9,0,:]` 池化后开方；按折、逐日、全 28 天、剔除原六天后 22 天
   列两端 UV 降幅、切变降幅、误差场余弦。逐时逐层报告“两端 MSE 均下降而
   切变 MSE 上升”的分子/分母。用前缀的两个诊断场做一次直接内积复核
   （每折首个 UTC 测试小时；零范数记缺失），报告最大绝对差。
- 研究结论判据：不按格点做显著性检验；不把同折多小时当独立事件；
  逐折符号若变化就报告时段依赖，不外推动力学原因。全部分析是描述性内部复核。

## 4　资源与交付

- 服务器沿用第二轮 Python/数据链接，单卡预计 4.3–5.1 GPU 小时（历史线性外推，
  不是承诺），另计评估与数据读取；~25 GB 可用磁盘为检查门槛。不足则先回报。
- 公开分支只交脱敏汇总：冻结记录、命令、哈希、损失曲线、逐时/逐层汇总表、
  图源表、图、报告与脚本。原始风场、含逐格点 truth 的验证帧、静态网格、
  权重和完整服务器日志留在服务器。提交前核对 staged 清单；不得上传原始逐格点。
- 评估完成后先写 `REPORT.md`：明确哪些假设未获支持、22 天仍属同月且部分曾参与
  原始训练/分析、每折模型不同、不把新旧数字之差解释为训练分布效应。
