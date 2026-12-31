# Phase 10 round 3 — 27→1 km 四折内部验证

**工作分支**：`experiment/phase10-round3`，从 `origin/research/phase10-round2-review`（`c5c855d6e099084cc1d09a44468226f591a69bba`）建立。
**冻结提交**（检查、训练、评估时）：`b013e4425bc71116303a141bf9f7ec07a67829c4`。
**RUN**：`results/phase10/round3_20261231T115816Z/`。
**状态**：四折 27→1 km、seed 78269 已训练并统一评估；只做内部复核；未改 main 与论文，未扩种子/跨度，未启动 E。

## 0　先说未获支持的结果

1. **“高转向组相对于常规组的空间收益更低”没有复现。** `turn_summary.csv` 的四折等权
   Δ（D_spatial 常规 − 高转向）为 **+0.0662 m² s⁻²**，四折为
   +0.0212 / −0.3298 / +0.4225 / +0.1509，3 正 1 负；留一折区间
   [−0.0526, +0.1982] 含 0。按训练中位风速 × 昼夜重权后的均值仍为
   +0.0459；d01 敏感性均值 +0.0530，也含负折。该对比没有共同方向。
2. **四折增益不“稳定”。** 四折 G 为 31.38 / 36.56 / 30.63 / 22.54%，折等权
   均值 30.28%，极差 14.02 pp。逐日更宽（G 2.40–43.08%），不能只说均值。
3. **切变有正收益，但远不能等同水平风收益。** 30–500 m 的切变 G 为
   23.77 / 18.28 / 13.35 / 9.34%（折均值 16.18%）。在两端 MSE 均改善的
   4,533 个“小时×层对”中，有 482 个（**10.63%**）的切变 MSE 反而变差；
   fold 3/4 分别 15.2%/22.1%。300–500 m 的误差场余弦只有 0.45–0.52。
4. **B1 的域均偏差订正几乎没有帮助。** 四折 G_B1 只有 0.75 / 0.74 / 0.74 /
   0.36%（B0→B1 的 RMSE 仅降 0.0057–0.0114 m/s），不改变结论。
5. **没有独立月份，也没有独立盲测。** 数据只有 2020 年 7 月；本轮四折都用
   同一月的“已见/未见”组合，属内部复核。B2 未计算，W 未在本轮重算。

## 1　范围、数据与泄漏边界

- 沿用 `results/phase10/round2_20261230T095638Z/d1/` 的四折清单；没有用 24、
  133–135 重建，也没有重选阈值。四折 train/valid/test 为
  480/48/168、432/72/168、432/72/168、456/72/168 小时；四折 test 共
  672 h（逐折 168 h）。`loaders.json` / `loaders_train.json` 的四条记录
  与实际文件夹一致，`config_sha` 分别为 3721… / be7b… / 6c68… / 8f31…，
  `static_sha` 同为 b00b865…。
- 四折 test 的 UTC 从 07-04、07-11、07-18、07-25 00:00 UTC 起，各 7 天；
  7 月同一月，且这些时段在先前分析中已被部分看过。**它们不是独立天气
  过程**；各折模型也不同，不能把折间差异解释为训练分布效应。
- 距离、配对、误差分解、分层规则、AGL 几何和 10 m 单列口径均为项目自建。
  粗端 log z0 与逐层 z_agl 是项目自建（WPS 静态地理数据 + Noah 公式；
  PHB 导出）；不是导师提供的观测或官方真值。`d02` 是项目内的 WRF 1 km
  模拟，les 准观测也非实测。
- 10 m 勘误后的 `acc_y0` 已用于本轮所有指标；10 m 只单列，不进 30–500 m
  八层主指标。主指标：30–500 m 的 8 个 AGL 层、u/v 分量、同一有效掩码。
- 质控：每折 168 个 UTC 均出现一次、8 层、全域每层每小时 11,880 点；
  去边五格 9,790 点。四折 `budget_checks_*.json` 的
  `max_abs_closure` 最大 9.10e-15。无重复时间，无全 NaN/全零场。

## 2　训练、冻结与资源

- 训练命令：`bash scripts/outline/138_phase10_d1.sh train "$RUN"`；
  评估：`... eval "$RUN"`。check、train、eval 三个阶段共用同一个 RUN，
  check 记录的代码提交是 `b013e44`。check 后至 eval 结束没有改训练或评估
  代码；之后只修了后处理脚本 139/140，并新增 142（见第 7 节）。
- 四折均按预先约定用验证集早停（patience 40），没有据 test 选轮。

| fold | 起始 UTC | 结束 UTC | 最佳轮 | best_loss | 最后轮 | checkpoint SHA (前 12 位) |
|---|---:|---:|---:|---:|---:|---|
| 1 | 11:58:55 | 12:24:33 | 21 | 0.17471114 | 61 | 262d2ba2b2b1 |
| 2 | 12:24:40 | 12:47:39 | 17 | 0.16233681 | 57 | 048a95875207 |
| 3 | 12:47:46 | 13:14:32 | 28 | 0.15933195 | 68 | 06789acbd5b8 |
| 4 | 13:14:40 | 13:40:04 | 22 | 0.15511109 | 62 | f7dd330a520d |

- 总实际训练墙钟 1h41m（100.7 min，约 1.68 GPU·h），单卡
  NVIDIA RTX PRO 5000 Blackwell 48,935 MiB；训练前 `/data` 尚有 22 TB。
  这低于 4.3–5.1 GPU·h 的线性外推预算（预算不是承诺）。
- **缺记录**：没有逐折显存峰值日志（`resources_before_train.txt` 只记了
  可用容量），因此不能把“峰值显存”填成实测数；这是本轮交付缺口。
- 训练日志 4 份 `model_loss_history.csv` 数值全有限；各折最佳轮对应的
  best_loss 就是曲线的最小值。日志中的 “Skip post-train inference
  (regression step)” 是回归评估固定流程，不是跳过训练批次。没有非有限值或
  异常的跳过批次。四份 checkpoint 哈希已写入 `checkpoints.sha256` 与
  `training.sha256`。
- 软件：服务器 `/opt/hpc/miniforge/envs/ml-2026.10/bin/python`；环境、
  版本及路径见 `loaders.json`、冻结记录和服务器日志（完整日志留服务器）。

## 3　主结果：四折技能与误差分解

`results/fold_metrics.csv:scope=fold`（30–500 m，8 层，seed 78269）：

| fold | RMSE B0 | RMSE 模型 | G (%) | D | D_uniform | D_spatial | D_speed | D_turning |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.491 | 1.023 | 31.38 | 1.177 | 0.032 | 1.145 | 0.744 | 0.432 |
| 2 | 1.532 | 0.972 | 36.56 | 1.402 | 0.038 | 1.364 | 0.800 | 0.602 |
| 3 | 1.529 | 1.060 | 30.63 | 1.212 | 0.038 | 1.174 | 0.685 | 0.528 |
| 4 | 1.606 | 1.244 | 22.54 | 1.032 | 0.021 | 1.011 | 0.618 | 0.414 |
| 等权均值 | 1.539 | 1.075 | 30.28 | 1.206 | 0.032 | 1.174 | 0.712 | 0.494 |

- 四折 G 全部为正；D_spatial 占 D 的 97.3%（1.174/1.206），D_uniform 很小。
  另一套恒等式下 D_speed 与 D_turning 为 0.712 与 0.494（约 59%/41%）。
  28 个逐日 D_spatial 全部 >0，逐日 G 最小 2.40、最大 43.08%。详见
  `results/hourly_metrics.csv` 与 `fold_metrics.csv`（`scope=day`）。
- 去边（interior5）四折 G 为 32.17 / 38.14 / 31.81 / 23.31%，较全区域
  高 0.78–1.59 pp，D_spatial 同号；没有边界缓冲反转。
  `results/interior5_metrics.csv`，每折 168×8 行。
- 10 m 单列（不属于主指标）：G 45.05 / 43.44 / 35.77 / 28.72%，
  均值 38.25%；`results/tenm_metrics.csv`。
- B1 订正：G 0.75 / 0.74 / 0.74 / 0.36%。B2 按文档为可选，本轮未计算；
  W 也未在本轮重算。图 1（`figures/fig1_fold_skill.png`）和源表
  `figures/fig1_fold_skill_source.csv` 给出四折与 10 m/去边的对照。

## 4　C1：背景转向分组

`turn.csv`：常规组 D_spatial 减高转向组 D_spatial = Δ（正值越大表示
常规组收益更高）。

| fold | n_valid | n_high | 常规 | 高转向 | Δ | 折内留一日范围 | adjusted Δ | 支持率 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 165 | 12 | 153 | 12 | +0.0212 | [−0.112, +0.241] | +0.0283 | 0.982 |
| 2 | 165 | 33 | 132 | 33 | −0.3298 | [−0.472, −0.244] | −0.4053 | 0.758 |
| 3 | 147 | 37 | 110 | 37 | +0.4225 | [+0.313, +0.569] | +0.3537 | 1.000 |
| 4 | 156 | 72 | 84 | 72 | +0.1509 | [+0.050, +0.350] | +0.2068 | 1.000 |

- 合计有效 633 小时，其中高转向 154 小时；每折都是 7 个 UTC 日，
  高转向日数 5/7/6/7。四折等权均值为 **+0.0662**；留一折范围
  [−0.0526, +0.1982]；按小时合并仅作诊断，值 +0.1174，不用于推断。
- 按训练中位 V100 × 昼夜四格重权后均值 +0.0459；逐折支持率见上，
  fold 1 缺 `low_wind_day|low_wind_night`，fold 2 缺 `high_wind_night`。
  原始 Δ 与 d01 敏感性方向一致：d01 四折 Δ 为
  +0.1326 / −0.3453 / +0.4092 / +0.0155，均值 +0.0530。
- 基线难度：只有 fold 2 的高转向组 B0 RMSE 更高（1.706 对 1.492），
  fold 1/3/4 的高转向组反而更低（1.420/1.431/1.600 对 1.502/1.562/1.633）。
  高转向组并非一致更难；这支持“没有稳定负效应”，但也不能反过来说
  高转向更好。`turn_confound_cells.csv` 给了四格样本与 D_spatial。
- 阈值为各折训练段 R 的第 75 百分位：12.073 / 11.256 / 10.346 / 8.443°；
  训练 V100 中位移 6.869/7.455/8.173/8.506 m/s（见 `turn.csv`）。
  阈值没有用 A/B 或 test 调整。图 2 及源表见 `figures/fig2_*`。

## 5　匹配对照

沿用 `matches_with_ids.csv`，不重选匹配；`D_spatial(近/control) −
D_spatial(远/utc)`，按远组 UTC 日平均、再按日期等权（`pairs_summary.csv`）。

| 子集 | 对数 | 日 | 对照数 | 均值 Δ | 留一日区间 | 负日数 |
|---|---:|---:|---:|---:|---:|---:|
| d02 fold | 83 | 14 | 53 | +0.7282 | [0.6411, 0.7963] | 1 |
| d02 fold，去 30–31 | 51 | 12 | 31 | +0.5649 | [0.4755, 0.6306] | 1 |
| d02 day | 31 | 9 | 17 | +0.3357 | [0.1624, 0.4406] | 4 |
| d01 fold | 96 | 15 | 55 | +0.8932 | [0.8099, 0.9929] | 1 |
| d01 day | 27 | 10 | 17 | +0.6201 | [0.4601, 0.6953] | 2 |

- 所有子集均值均为正：剔除 30–31 日后仍 +0.5649；但 `scope=day` 的
  逐日等权只剩 +0.3357，且 9 天有 4 天为负。可见它是“日间有变化的
  描述性差异”，不是每日常见、也不是统计显著。
- d02 fold 的远组（utc）相对 control 的转向比例 0.446 对 0.325；HFX
  36.2 W m⁻²，PBLH 283.4 m，R 中位 7.79°；平均风速差 0.144 m/s
  （中位 0.062）。两组基线 MSE 为 2.015（far）对 2.889（control），
  模型 MSE 为 1.401 对 1.349；因此**基线难度本身不对称**，不能把 Δ
  归因于“风型覆盖/形态失配”。误差场余弦 0.616（far）对 0.715
  （control）、幅度比 0.704 对 0.805，提示远组误差形态更差。
- `pairs_covariates.csv` 有风速差、R、切变、HFX、PBLH 等全部协变量。
  `pairs.csv` 保留逐对与 `control_weight`；weight 已计入复用，没有再乘。
  图 4 与源表 `figures/fig4_*`。

## 6　新增探索：切变与误差场

`shear.csv` 用 acc_sh / acc_sh_y0 的 `[:,1:8,0,:]` 与 acc_agl 的层对
池化；`profiles` 里的 shear 行只表示切变矢量模误差，不能当作矢量
SSE，报告不把两者混用。用层对失配公式复核 error_cosine 后，四折
profile 复核最大相对差 5.7e-16；每折首个 test 时刻的误差场内积与累计量
直接核对通过（28 个 case，最大绝对差 3.69e-6，tolerance 1e-5；
`results/shear_checks.json`）。

| fold | 30–100 m G% | 100–500 m G% | 30–500 m G% | 30–500 error cos |
|---:|---:|---:|---:|---:|
| 1 | 27.53 | 15.78 | 23.77 | 0.914 |
| 2 | 19.72 | 15.98 | 18.28 | 0.909 |
| 3 | 13.50 | 13.13 | 13.35 | 0.908 |
| 4 | 9.32 | 9.37 | 9.34 | 0.920 |

- 全 28 天 pooling 的 30–500 m 切变 G 15.50%（30–100 17.07，
  100–500 13.03）；剔除原六天后的 22 天为 15.69%。量级远小于水平风 G。
- 全 28 天“两端 MSE 均改善”的 4,533 个“小时×层对”中，482 个切变 MSE
  上升（10.63%）；逐折 41/1176、39/1176、177/1163、225/1018（3.5/3.3/15.2/22.1%）。
  22 天是 3,634 中 309（8.50%）。`shear_worse_counts.csv`。
- 最差逐日（30–500 m）G 为 7-30 的 −2.33%、7-31 的 −1.62%。300–500 m
  折内 error cos 0.44–0.52，30–100 m 0.988–0.991。说明分层平均可同时
  有两端误差下降、梯度变差。AGL 插值带来层间相关，**不能据此断言具体
  动力过程**。图 3 与源表 `figures/fig3_*`。

## 7　验证与审计

- `d1/` 清单、切分与阈值沿用第二轮；各折的 test 小时只在自身折评估，
  没有跨折拼时间；test 日与 train 至少间隔 24 h。`docs/phase10/round3_freeze.md`
  在训练前记录判据；`loaders.json` 的四折 train/valid/test 计数与
  `d1/fold_hours.csv` 一致。
- 四折 `budget_checks` 的 n_hours=168、n_budget_rows=1344、
  n_region_rows=4032、n_profile_rows=13104；闭合误差最大 9.10e-15。
  全区域 11,880 点/层/小时，去边 9,790 点；n 已验证。
- 所有结果文件的主表：`fold_metrics.csv` 32 行（4 fold + 28 day）、
  `hourly_metrics.csv` 672 行、`turn.csv` 8 行、`pairs.csv`、
  `shear.csv` 340 行、`interior5_metrics.csv` 32 行、`tenm_metrics.csv`
  4 行、`profile_shear_check.csv` 56 行。
- 后处理/审计修正也在代码里：139 修正累计量切片（全层→主 8 层）、补齐
  interior5/10m/profile 复核；140 默认诊断路径改为 directcheck/diag，
  把 float32 断言容差设在 1e-5，记录 3.687e-6 的最大差，`passed=true`。
  这些发生在 eval 完成以后，不改变训练或评估数据；完整记录见
  `results/round3_results_notes.json`、`shear_checks.json`。
- 未对格点做显著性检验（规程明确禁止把格点当独立样本）。所有区间都是
  按日期/折的离一重采样描述，不是 p 值。

## 8　仍属缺口的项（不得补成“零”）

- `B2`（物理基线）未计算；`W` 未在这轮重算。
- 无逐折峰值显存记录（只知 GPU 容量与无 OOM）；完整服务器日志留服务器。
- 只有一个 2020-07 月份；没有独立验证月。22 天也不是真正独立。
- 4 个折之间模型不同；没有新的 seed 或跨度；不把不同折差异当训练效应。
- 10 m 单列只用于对照，不进入 8 层主指标；其数值不是对旧结果的重算。

## 9　文件与复现入口

| 文件/目录 | 内容 |
|---|---|
| `REPORT.md`, `commands.sh`, `manifest.json` | 本报告、复现入口、文件清单与哈希 |
| `results/fold_metrics.csv`, `hourly_metrics.csv`, `interior5_metrics.csv`, `tenm_metrics.csv` | 主表与补充切片 |
| `results/turn.csv`, `turn_summary.csv`, `turn_confound_cells.csv` | C1 分层与重权 |
| `results/pairs.csv`, `pairs_summary.csv`, `pairs_covariates.csv` | 匹配对照 |
| `results/shear.csv`, `shear_worse_counts.csv`, `shear_checks.json`, `shear_directcheck*` | 切变探索与验证 |
| `fold1..4/test/budget_*.csv`, `profiles_*.csv`, `*_summary.json` | 逐时汇总 |
| `fold1..4/model_loss_history.csv`, `checkpoints.sha256`, `training.sha256` | 训练曲线与哈希 |
| `figures/fig1..4*.png`, `*_source.csv` | 图与图源表 |
| `scripts/outline/139..142*` | 后处理、诊断与作图 |
| `docs/phase10/round3_freeze.md` | 训练前冻结记录（在分支历史中） |

公开分支不提交：`fold*/directcheck/diag/*.npz`（含逐格点 truth）、`*.log`
（完整服务器日志）、权重、原始风场、静态网格。服务器上的后处理产物保留。

复现顺序（服务器，无凭据）：

```bash
export PYTHON=/opt/hpc/miniforge/envs/ml-2026.10/bin/python
export DEVICE=cuda:0
RUN=results/phase10/round3_20261231T115816Z
bash scripts/outline/138_phase10_d1.sh check "$RUN"
bash scripts/outline/138_phase10_d1.sh train "$RUN"
test "$(wc -l < "$RUN/checkpoints.sha256")" -eq 4
bash scripts/outline/138_phase10_d1.sh eval "$RUN"
$PYTHON scripts/outline/139_phase10_round3_results.py --run "$RUN"
bash scripts/outline/141_phase10_round3_diag.sh "$RUN"
$PYTHON scripts/outline/140_phase10_round3_direct_shear.py --run "$RUN"
$PYTHON scripts/outline/142_phase10_round3_figures.py
```

`JOB_LOG` 与远端的完整 `train.log`/`eval.log` 没有上传。`manifest.json`
列出实际提交的文件、字节数与 SHA-256；推送前已核对 staged 清单，不包含
任何上述禁止文件。
