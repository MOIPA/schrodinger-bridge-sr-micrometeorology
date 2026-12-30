# Phase 10 round 2 — D1 预检（dry run）

**状态：预检通过；按本轮要求，未启动四折长训练，未修改论文，未查看任何新月份目标。**

- 分支：`experiment/phase10-round2`（自 `origin/research/phase10-review` 的 `76a8250` 建立）
- RUN：`results/phase10/round2_20261230T095638Z/`
- 机器可读检查：`d1/dry_run_checks.json`（`conclusion.pass=true`）
- 本轮没有独立月份可用；详见 `freeze.md`。以下全部为七月既有数据的内部预检。

## 1. 数据覆盖与时间清单

服务器共享目录中，目标/粗端逐时文件只覆盖 **2020-07-01 00:00 至 2020-07-31 23:00 UTC**，无第二个月份：

- `prepare_npz_outline_fine`（d04，myj）：4,464 个文件 = 744 个整点框 × 6 个分钟框（:00、:10、…、:50）；31 天 × 24 h × 6。
- `prepare_npz_outline_coarse_d01`（d01，myj）：744 个整点文件；无 10-min 文件。
- 744 个整点全部存在；逐折 `40_stats` 日志实际读到的 fine/coarse 帧数分别严格等于该折 `train` 小时数（480/432/432/456），**缺帧 0**。
- 模型的数据集按同一 UTC stamp 配对 fine 与 coarse，**不做滑窗**；fine 的 3,720 个 10-min 文件从未送入模式，`40_stats` 也只收 `:00`。因此本轮训练用的仍是整点数据，不存在“小时内的 10-min 文件被滑窗重复使用”的泄漏。
- `d1/fold_hours.csv` 有 5,952 行 = 2 个来源（d01_myj、d02_myj）× 4 折 × 744 h，逐行给出 role；两来源的 role 完全一致。按来源合计：train 480/432/432/456，valid 48/72/72/72，test 168×4，excluded 48/72/72/48。

## 2. 折划分与泄漏检查

按 `round2.md` 的 4 折表与 `131_phase10_support.py` 的 `fold_hours.csv` 逐时重建，日期均为 UTC：

| 折 | test | train | valid | excluded | 最小 train–valid | 最小 train–test | 最小 valid–test |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | 07-04…07-10 | 480 | 48 | 48 | 217 h | 25 h | 25 h |
| 2 | 07-11…07-17 | 432 | 72 | 72 | 25 h | 25 h | 169 h |
| 3 | 07-18…07-24 | 432 | 72 | 72 | 25 h | 25 h | 337 h |
| 4 | 07-25…07-31 | 456 | 72 | 48 | 25 h | 25 h | 505 h |

- 三个组间最小时间差**全部 >24 h**（最小值为 25 h；由 `fold_hours.csv` 时间戳独立复算一致，见 `d1/dry_run_checks.json:min_gaps_recomputed`）。`d1/time_gaps.csv` 的 `n_train/n_valid/n_test/n_excluded` 与上表一致。
- `d1/leakage_checks.csv`：4 折均 `n_hours=744`、`n_used=696/672/672/696`（每来源）、`capacity=1.0`、`all_used_hours_accounted=True`、`min_gap_gt_24h=True`。
- 四折的 test 集两两不相交，并集为 672 个唯一整点（2020-07-04 00:00 → 07-31 23:00，恰好 28 天），见 `dry_run_checks.json:test_sets_disjoint/test_union_hours`。每折 test 168 h。
- valid 已按规程从原 valid（1–3 日）去掉紧邻 test 的一天（折 1 保留 48 h，其余 72 h）；`excluded` 单独留档，不属于 `split.hours`。四个 split 的 `hours` 与 `blocks` 按 744 小时逐项对账，`role`、`split` 计数一致；`split.json` 中 `hours` 只含 train/valid/test，另外保留 `excluded_hours` 字段。
- 四折之间共享原数据（因此不是四个独立盲测集），但每折 test 只在该折被声明为 test；本轮没有把跨折相同小时混入训练。**这是内部交叉验证，不构成独立样本验证。**

## 3. 折内统计、路径与唯一性

- 4 份派生配置：`configs/深圳/phase10_round2/fold{1..4}/config_wind_canvas_p4_27to1_reg_p10r2_fold{1..4}.yml`。相对原 `configs/深圳/phase4/config_wind_canvas_p4_27to1_reg.yml` 只改 3 个 data 路径（statics_dir、normalize_json、split_manifest）并加头注释；完整 diff 已在执行记录中检查。tag 保留 `p4_` 前缀。
- 训练脚本由 config 文件名 stem 派生运行目录：`data/DL_result/ExperimentSchrodingerBridgeWindCanvas/<config_stem>/checkpoint.pth`（`scripts/train_regression_model.py` 76–132 行）。新 stem 均以 `_p10r2_fold{1..4}` 结尾；服务器上匹配 `*p10r2*` 的已有 run 目录数为 **0**，故不会加载旧 checkpoint；新的 4 个目录在首次启动前不存在。
- 每折 `static/` 有 `split.json`、`normalize_config.json`、`statics.npz`，路径与 4 份 yml 的 `statics_dir` / `normalize_json` / `split_manifest` 一致（见 `d1/dry_run_checks.json:configs`）。输入的 SHA-256 记在 `d1/fold_file_hashes.csv`；冻结权重、statics、base config 的 SHA-256 记在 `d1/dry_run_checks.json:input_hashes`。
- 归一化由 `40_stats.py --static_dir <fold>/static --schemes myj` 只在该折 train 小时上估计：fine/coarse 的 `n_samples` = 480/480、432/432、432/432、456/456。旧完整月（528 h）统计未复用：与旧 `normalize.json` 相比，fine σ_uv 最大相对变化为 **14.78%/5.09%/13.17%/12.82%**（fold 1–4），coarse 为 4.84%/2.86%/2.03%/3.64%。每折 σ 图输出到该折自己的 `results/outline/sigma_profiles.png`，不覆盖旧图。
- `statics.npz` 只含几何/下垫面/回归权重等时不变字段（regrid_idx/w、agl_targets、zagl、hgt、xlat/xlong、znu/znw、frac、urban/water/vegfra/shd*/logz0）。**不含**逐时 `u/v/w/theta/ph/coszen/rmol/ust/pblh/hfx/t2/psfc`；后一组只从按 fold role 过滤后的逐时文件读取。未发现把全月动态量当静态量用的字段。
- 输入形状（服务器实读）：fine `f_u (40,99,121), f_v (40,100,120), f_w (41,99,120), f_u10/f_v10 (99,120)`；d01 coarse `c_u (40,150,181), c_v (40,151,180), c_w (41,150,180), c_theta (40,150,180), c_ph (41,150,180)`，二维量 `(150,180)`。配置 `hr_data_shape [99,120]`、`hr_cropped_shape [96,112]`、`target_levels 0–22`。`statics.npz` 的 `zagl_mass_fine (40,99,120)`、`zagl_mass_coarse (40,150,180)`。

## 4. 逐折阈值、候选取样与 B1

- `d1/thresholds.csv` 8 行（4 折 × d01/d02_myj）；R 只用同一连续块前 3 h（跨块前 3 h 为 NaN），有效 R 仅 train 小时，阈值是 train 分布 Q75（NumPy linear）。主诊断 d02：
  - fold 1: n_valid_R 699，n_train_valid 450，阈值 12.0733°，train V100 中位 6.8691 m/s
  - fold 2: 693 / 399 / 11.2558° / 7.4550
  - fold 3: 693 / 417 / 10.3460° / 8.1727
  - fold 4: 702 / 442 / 8.4429° / 8.5055
  - d01 的阈值分别为 11.8611°、10.9963°、10.1715°、8.2997°；R 缺失原因只有 `no_same_block_prev3h` 与 `weak_endpoint_lt2`。
- `d1/matches_with_ids.csv` 398 行，237 行有对照；按 `source`：d01 214 行/123 匹配、d02 184 行/114 匹配；`scope`（fold/day）各 199 行。每行新增唯一 `match_id`（`F{fold}_{d01,d02}_{scope}_{i:04d}`）、`matched` 与 `control_weight`（1–7，均值 2.44）。未匹配行保留空值。
- `d1/fold_b1_bias.csv` 64 行（4 折 × 2 km × 8 层）。B1 使用原 528 h train 与新 b0 144 h（并集，因折内 train 可能含原 test 时次），按新 fold role 过滤后以 n 加权 `base_mean_err_u/v` 作为 mu_u/mu_v；每折 n_hours 为 480/432/432/456。范围：9 km |mu_v| ≤0.023 m/s；27 km mu_v −0.206…−0.074（各折均负），mu_u −0.040…0.041。此即 D1 重算的 B1，不沿用旧全月 B1 偏差。

## 5. 资源预算（不使用 GPU 的预检阶段，仅规划）

- 同架构 `p4_27to1_reg_s2` 的既有 log：78 epoch，best 38，总耗时 **39.63 min**（约 0.66 GPU·h）；配置 `epochs=150`、`save_interval=10`、`early_stopping_patience=40`。按 39.63 min/78 epoch 线性外推，528 h 数据走满 150 epoch ≈76.2 min；按各折 train 小时数（480/432/432/456 相对 528）缩放合计 ≈**4.3 GPU·h**，按不缩放的保守上界 ≈5.1 GPU·h。尚未含评估。
- 磁盘：已完成的 78-epoch 运行目录 3.0 GB = `checkpoint.pth` 908 MB + 8 个 `model_weight_*.pth`（每 10 epoch，303 MB 各）。若走满 150 epoch，保守按 15 个快照 => 约 5.4 GB/折，四折约 **22 GB**；若与历史同样在第 78 epoch 附近早停，则约 3.0 GB/折、12 GB。建议先留 25 GB 磁盘。
- 本次 D0 已完成的 144 h × 2 tag 冻结推理 wall time 70.52 s（`/usr/bin/time -v`，最大 RSS 2.30 GB，CPU 241%）；这是评估时间参考，不是训练预算。
- 启动四折长训练前还需要用户/下一轮确认；本轮按指令**没有**执行 `train_regression_model.py`。

## 6. 未做 / 缺项

- 无独立月份（`freeze.md`），故不启动 “独立时段 C1”；本轮所有数值均为七月内部复核。
- 未执行 D1 四折训练（按要求），未生成 D1 的留出误差。
- 未修改论文、`results/` 旧结果或 main。

---

执行记录见 `commands.sh`；测试日志 `tests.log`；D0 证据 `b0/`、`validation/`、`review/`；本文件的机器可读底稿 `d1/dry_run_checks.json`。
