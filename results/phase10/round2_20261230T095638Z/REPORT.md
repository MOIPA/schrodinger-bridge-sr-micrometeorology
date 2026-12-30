# Phase 10 round 2 — D0、独立数据盘点、D1 预检

**分支**：`experiment/phase10-round2`（从 `origin/research/phase10-review` 的 `76a8250` 创建）。
**RUN**：`results/phase10/round2_20261230T095638Z/`。
**状态**：D0 通过；D1 预检通过；无独立月份；**未启动四折长训练、未修改论文、未修改 main。**

## 结论

- D0 的 144 h × 2 tag 冻结推理已按本轮规程重做。`p3_arch_reg`（9→1）和
  `p4_27to1_reg`（27→1）的 144 h `main_rmse_vec` 分别为 **0.8276708013** 和
  **1.0909134752 m/s**，与首轮同 tag 的冻结结果一致；对旧 array/summary 的
  100% 对账通过（`max_abs_diff=0`）。
- D0 的累计切变与单独从单帧构造的切变核对通过；内部 5 格与全域的六个
  D_spatial / Δ 符号全部一致，未出现边界缓冲反转。
- 服务器数据仅覆盖 **2020-07-01 至 2020-07-31 UTC**，没有第二个独立天气过程
  月份（`freeze.md`）。因此本轮只做七月内部交叉验证的 D1 清单，不把任何折
  称为独立盲测。
- D1 的 4 折隔离 `split.json`、逐折归一化、阈值、匹配 ID、输入形状、时间差
  和资源预算均已生成并检查；`d1/dry_run_checks.json:pass=true`。按指示未运行
  四折训练。

## 1. D0 冻结推理与验证

实际 RUN 的记录：

- `tests.log`：`python tests/test_phase10_review.py`，4 tests OK。
- `b0/`：`84_ensemble_eval.py --mode reg --tags p3_arch_reg,p4_27to1_reg --split test
  --weights model --n_ensemble 1 --phase10_budget_dir $RUN/b0 --out_dir $RUN/b0`；
  每 tag 144 h。
  - `p3_arch_reg_summary.json:main_rmse_vec = 0.8276708013269034`
  - `p4_27to1_reg_summary.json:main_rmse_vec = 1.0909134751527108`
  - 输出含 `budget_hourly_*` (1,152 行/tag)、`budget_interior5_*`
    (`144×8`/tag)、`budget_regions_*`、`profiles_*`、per-hour 向量 NPZ。
- `before/` 与 `review/` 是 `130_phase10_review.py` 分别在 b0 生成前和生成后
  的任务输出；`review.log` 以 “Checks passed for both spans and seeds.” 结束。
- `validation/` 是 `132_phase10_d0_validation.py --run $RUN` 的机器可读结果：

| 核对项 | 结果 |
|---|---|
| array reconciliation（acc_agl/acc_y0/acc_sh/计数，两 km） | 8 行全 pass；`exact_equal=True`；`max_abs_diff=0.0` |
| 单帧独立切变（2 km × 2 stamps × refs × 11 分层） | 88 行全 pass；最大绝对 SSE 差 `7.1e-15`，最大相对差 `3.3e-16` |
| interior5 vs full（2 km × 3 windows，种子 78269） | 6 行 `same_sign=True` |

- `acc_sh` 与 `acc_sh_y0` 的逐元素 counts 数组完全相同（`array_reconciliation.csv`
  的 `acc_sh_vs_acc_sh_y0_counts`），同掩码、同层对。
- interior5 的 Δ（`usual − high`, D_spatial）为：
  9 km: A `−0.06954`, B `+0.05608`, AB `+0.22382`；
  27 km: A `−0.99969`, B `−0.02852`, AB `+0.11767`；
  各值与全域同号（`interior5_vs_full.csv:same_sign` 全 True）。内部区域
  `D_spatial` 的 A−B 也均为正（9 km `0.5549`、27 km `1.2902`，由
  `interior5_summary.csv` 的 A/B 两行相减可得；未加“水陆分区”，不可相加）。
- 切变基线（与 `review/b2_shear_summary.csv` 对照）见
  `validation/shear_baselines.csv`。一个明确的负结果：27 km、seed 78269、
  B 窗口，模型层对切变 RMSE 比 B0 差 **−0.4753%**（`shear_B0` 反而更好）；
  其余 11 个 km×seed×window 的 `gain_vs_B0_pct` 为正、
  `shear_gain_vs_B2_pct` 全为正。没有把它藏掉。
- `validation/interior5_lodo_range.csv` 给出逐日留一的区间；`validation.log`
  和 `d0_validation_summary.json` 保存原始判定。

## 2. 独立数据盘点

已查服务器既定 fine / coarse_d01 数据目录：

- fine `prepare_npz_outline_fine`：4,464 个，`2020-07-01 00:00` 到 `2020-07-31 23:50`，
  即 744 个整点 × 6 个 10-min 框；coarse_d01：744 个整点。
- 没有 2020-08 及以后文件，也没有第二个月；无法为“新月份 C1”建立冻结清单。
- 本轮没有打开任何新目标、新误差；`freeze.md` 列出缺项。
- **负结果/限制**：七月只有 31 天、一个天气过程集合；即使 D1 四折正常，
  也不能宣称独立样本验证，只算内部复核。

## 3. D1 预检

完整细节在 `dry_run.md`，机器可读底稿为 `d1/dry_run_checks.json`。

- 4 折的 `d1/folds/fold{1..4}/split.json` 按 `131` 的 `fold_hours.csv` 逐时重建，
  含 `hours` 与连续 `blocks`，`excluded_hours` 另存。每来源 744 h 对账：
  train/valid/test/excluded = 480/48/168/48；432/72/168/72；432/72/168/72；
  456/72/168/48（fold 1–4）。
- 三组最小间隔分别为（fold 1–4，train–valid / train–test / valid–test）：
  (217,25,25)、(25,25,169)、(25,25,337)、(25,25,505) h；全部 >24 h。
  四折 test 共 672 个唯一整点，且互不相交。
- 4 折阈值（d02）：12.0733 / 11.2558 / 10.3460 / 8.4429°；
  train 中位 V100：6.8691 / 7.4550 / 8.1727 / 8.5055 m/s；
  d01 的阈值与中位值见 `d1/thresholds.csv`（共 8 行）。
- `d1/matches_with_ids.csv`：398 行，其中 237 行有匹配（d01 123、d02 114；
  `scope` fold/day 各 199 行）；含唯一 `match_id`、`matched`、`control_weight`。
- 各折用 `40_stats.py --schemes myj` 只在该折 train 上重估 normalization：
  fine/coarse n=480/432/432/456；与旧 528 h 的 σ_uv 最大相对变化为
  fine 14.78%/5.09%/13.17%/12.82%，coarse 4.84%/2.86%/2.03%/3.64%
  （证明未复用旧统计）。`40_stats` 首次因 NumPy 2.5 的 `float(1-element array)`
  报错，已用一行的 `float(np.asarray(...).reshape(-1)[0])` 修复后四折成功；
  这是本轮唯一的代码兼容性失败，未放宽任何数值检查。
- 4 份派生 yml 已生成，只修改三行 data 路径（statics、normalize、split）并加
  注释；新 config stem 带 `_p10r2_foldN`，服务器上同名旧 run 目录数为 0，
  不会续训旧 checkpoint。详见 `dry_run.md` §3、`d1/dry_run_checks.json:configs`。
- 资源预算（详见 `dry_run.md` §5）：同配置历史 78 epoch 39.63 min、best 38、
  epochs=150/save_interval=10/patience=40。150 epoch 外推单折 528 h 约 76 min；
  按四折 train 小时数缩放约 4.3 GPU·h（不缩放保守上界约 5.1）。磁盘按满
  150 epoch 约 5.4 GB/折、四折约 22 GB（早停在 78 epoch 约 12 GB）。未启动。

## 4. 负结果与未做

- 独立月份：不存在（`freeze.md`）；因此没有独立样本的 C1 结果。
- 切变基线：27 km / seed 78269 / B 比 B0 差 0.475%（见 §1）。
- D1 四折长训练、新目标评估、论文修改：按指示未做；本轮不启动 E。
- D0 的 `interior5` 仅证明符号与全域一致，不替代独立复现；C1 仍只对七月
  有效。
- 旧的 round-1 结果、论文、`results/` 中旧 RUN 未被改写。

## 5. 文件清单

- 运行与报告：`REPORT.md`、`dry_run.md`、`freeze.md`、`commands.sh`、`manifest.json`
- 数据/结果：`b0/`、`before/`、`review/`、`validation/`、`validate_fields/`、
  `validate_eval/`、`feasibility/`、`d1/`
- 代码：`scripts/outline/132_phase10_d0_validation.py`、
  `133_phase10_d1_preflight.py`、`134_phase10_d1_configs.py`、
  `135_phase10_d1_dryrun_checks.py`，以及 `84_ensemble_eval.py` 和 `40_stats.py`
  的本轮小改；`configs/深圳/phase10_round2/` 四份派生 yml。
- 日志：`tests.log`、`b0.log`、`review.log`、`validation.log`、`d1_preflight.log`。
