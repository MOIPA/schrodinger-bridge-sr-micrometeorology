# Phase 10 v2 垂直切变辅助损失:实现、CPU 小样本与 NumPy 对照

**初稿 v1 · 2027-01-01 · 只读 CPU**

- 分支：`experiment/phase10-v2-shear-check`，基线 `71d41f03b4f1109721d7317796a2c4e7d610fff9`。
- 范围：实现一个可选的 V2 相邻层垂直切变辅助损失，并只在四折 train split
  的首帧上做 CPU 小样本数值核对；不训练、不更新权重、不推理、不读测试集分数、
  不改旧 RUN。
- 本项是项目自行实现（自建）：切变目标的高度对、归一化标尺、权重 λ=0.05 及
  有效性 mask 都由本项目按第 35 轮约定写出，不是导师提供的现成损失函数。

## 0　结论摘要

1. 新模块 `src/dl_train/v2_shear_loss.py` 实现 `V2ShearAuxLoss`。它在
   **30–50、50–70、70–100、100–150、150–200、200–300、300–500 m** 七对
   相邻层上，对预测风与真值风的垂直切变误差取 L1：
   `L_v2 = 0.05 × mean_valid((|Δe_u/Δz| + |Δe_v/Δz|)) / 0.02`。
   `v2_shear_weight` 默认 0；λ=0 时不构造该损失，旧训练路径不变。
2. `DatasetWindCanvas` 在 `nan_to_num` 前另存一个 `v2_shear_uv_valid`
   （48×96×112，顺序 U23/V23/U10/V10，y 与 y0 对应通道都有限才 True）。
   该 mask 与 AGL 索引邻点存在性、`-1/-2` 的 10 m 锚点可用性、插值权重有限性
   一起决定有效“点×层对”。不能把有限值直接当成有效值。
3. 四折 train 首帧固定 crop（种子 1000+fold）：每折 `n_valid_pairs=73 815`
   （=7×95×111）；4 折共 **295 260** 个有效层对，mask 全部为 True。
   `torch_loss` 分别为 **0.010260486、0.009377077、0.009224852、0.009286791**。
   预测状态取 `y0`（零残差基线），不是模型预测。
4. 独立 NumPy 路径（`split_denorm` 风格反标准化 → `destagger_canvas` →
   `agl_fields` → 逐对手算 7 对切变）与 Torch 前向：
   4 个固定 crop 的 loss 最大绝对差 **1.75e−9**；28 个 fold×pair 的 u/v MAE
   差在 float32 显示精度内为 0。另做 4 折×3 个随机 crop（12 个样本），
   n_valid 都是 73 815，loss 最大绝对差 **1.63e−9**。16 个样本的 pre-fill
   mask 都全 True。该结论只覆盖这些帧，不是全月结论。
5. 8 项单测通过：零误差、共模误差、已知梯度、有效计数、边界/锚点/NaN 掩蔽、
   梯度检查、λ=0 原路径与 aux 接线、配置互斥。两条环境（本地 torch 2.6、
   服务器 py3.13）均通过。**没有**做 GPU 计时、训练或验证集评估，因此不能
   据本报告声称“训练后更准”或给出吞吐/显存数字。
6. 自建限制：有效 mask 不是完整缺测 QC，只来自 y/y0 的有限性及 AGL 表存在性；
   本样本没有出现缺失填充，所以“mask 生效”的负向路径只由合成单测验证。
   `u10/v10` 共用 `fn['u10']['sigma']` 沿用原 `DatasetWindCanvas` 口径。

## 1　接口与改动

### 1.1 新损失

`src/dl_train/v2_shear_loss.py:22-25` 定义高层常量：

```python
V2_SHEAR_HEIGHTS_M = (30, 50, 70, 100, 150, 200, 300, 500)
V2_SHEAR_DZ_M = (20, 20, 30, 50, 50, 100, 200)
V2_SHEAR_NORMALIZER = 2.0 * 0.01
V2_SHEAR_DEFAULT_WEIGHT = 0.05
```

`V2ShearAuxLoss.from_dataset(dataset, weight=0.05)`（`src/dl_train/v2_shear_loss.py:80`）
从 `dataset.fn` 的 `u/v/u10` sigma 构造。`forward(pred, y0, y1, batch)` 中
`state_pred = y0 + pred`；对 u、v 分别：
1. 按 sigma 反标准化到物理 m/s，并按 `destagger_canvas` 的同一规则去交错；
2. 用 `agl_interp_batched` 按传入的 `agl_idx_m`、`agl_w_m` 做 AGL 11 层插值；
3. 取 TARGET_AGL 第 1..8 层（30..500 m），算相邻差 `/dz` 与真值之差；
4. `_pair_valid`（`src/dl_train/v2_shear_loss.py:123`）筛出有效点；
5. `torch.where` 把无效位置置 0，除以有效计数后乘 λ / 0.02。

`forward(..., return_parts=True)` 额外返回 `n_valid_pairs`、逐对
`u_shear_error`/`v_shear_error` 供核验。只取 7 对，不包含原八对评估中的
10–30 m 第 0 对；原 `accum_hour_shear` 的 L2/RMSE 口径也**没有**拿来替代本轮 L1。

### 1.2 mask 与接线

- `src/dl_data/dataset_wind_canvas.py:489`：在 crop 之后、`nan_to_num` 之前，把
  `y` 和 `y0` 的 U、V、U10、V10 通道拼成 48 通道 bool 掩码
  `v2_shear_uv_valid`，不参与数值填充。
- `src/dl_train/reg_optim_helper.py:31` 的 `optimize_reg` 新增可选
  `v2_shear_loss` 回调；只在 train 分支（AMP 与非 AMP）调用，valid/test 不调用。
  `loss_channels` 与 `v2_shear_loss` 同给时 `ValueError`。
- `src/dl_config/base_config.py:71` 新增 `BaseLossConfig.v2_shear_weight=0.0`。
- `scripts/train_regression_model.py:125-135` 读取权重；λ>0 时要求
  `train.loss.channels is None` 和 `data.return_agl_tables=True`，并在
  `optimize_reg(..., v2_shear_loss=v2_shear_aux)` 接线。
- 有效性条件（`_pair_valid`）：`v2_shear_uv_valid` 的 U/V 层均为 True；
  `agl_idx_m` 两端都在 `[-2, n_levels-2]`；`agl_w_m` 两端有限；若任一端
  `idx<=-1` 需要 U10 与 V10 的 `valid10` 都为 True。任一端无效则该层对无效。

## 2　CPU 小样本设计

- 数据：四折 train split 中**按文件名最早**的一帧；它们的 `n_train_hours`
  分别是 fold1=480、fold2=432、fold3=432、fold4=456，
  对应 `f_myj_20200712T000000.npz`（fold1）、
  `f_myj_20200705T000000.npz`（fold2–4）。
- 固定 crop：`torch.manual_seed(1000+fold)`，先取 `top=randint(0,4)`、
  后取 `left=randint(0,9)`；四折分别 (1,3)、(3,4)、(1,5)、(2,6)。
  用 `full_y[:, top:top+96, left:left+112] == item["y"]` 全等核对
  （`all_fold_fixed_crop_aligned=true`）。
- 预测：`pred=0`，即 `state_pred=y0`；这只是把 y0 基线送进损失函数，
  **不是模型预测**，不读 checkpoint、不使用 GPU。
- 随机 crop 一致性：每折另有 3 个种子（`7000+100*seed+fold`，seed=0,1,2），
  共 12 个样本，逐个重跑 Torch→NumPy 对照。
- 输入文件与结果均脱敏：只存 fold 编号、UTC 时间戳、crop 索引和聚合统计，
  不存路径、原始场或服务器凭据。

## 3　结果

`v2_shear_cpu_samples.csv`（固定 crop）：

| fold | 首帧 UTC | n_train_hours | top,left | n_valid_pairs | torch_loss | numpy_loss | abs diff |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | 2020-07-12 00 | 480 | 1,3 | 73 815 | 0.010260486 | 0.010260484 | 1.63e−9 |
| 2 | 2020-07-05 00 | 432 | 3,4 | 73 815 | 0.009377077 | 0.009377075 | 1.75e−9 |
| 3 | 2020-07-05 00 | 432 | 1,5 | 73 815 | 0.009224852 | 0.009224850 | 1.40e−9 |
| 4 | 2020-07-05 00 | 456 | 2,6 | 73 815 | 0.009286791 | 0.009286791 | 3.49e−10 |

逐对文件 `v2_shear_cpu_pairs.csv` 有 28 行（4 折×7 对）。每对各 10 545 个
有效点（95×111），u 的 MAE 范围 0.001077–0.002337 m s−1、v 的 MAE 范围
0.001177–0.004728 m s−1；Torch 与 NumPy 的逐对 u/v MAE 逐项相同
（`abs_diff_mae_u=v=0`）。12 个随机 crop 的 loss 在
0.009224852–0.010329075 之间，全部 n_valid=73 815，最大 loss 差 1.63e−9。
合并检查：`max_abs_loss_diff_torch_numpy=1.7462e−9`，
`max_abs_mae_diff_torch_numpy=0.0`，`n_masks_checked=16`，
`all_valid_mask_all_true=true`，`asserts_pass=true`（阈值 1e−4）。

## 4　单测与合成校验

`tests/test_phase10_v2_shear_loss.py` 8 项：

1. 零误差 → loss=0；
2. 全层共模误差（u/v 各加同一常数）→ 切变误差为 0；
3. 已知线性风廓线 → per-pair 误差 1 m/s per 1 m → loss=2.5（λ=0.05 / 0.02）；
4. 有效 point-pair 计数 7×4×4=112；
5. AGL 索引 `-3`/无 10 m 锚点的边界排除、无效点含 NaN 时数值安全；
6. `torch.autograd.gradcheck`（float64，fast_mode）与方向差商通过；
7. `optimize_reg`：λ=0 不调用 aux、valid 分支不调用、train 分支加入 1.25；
8. `loss_channels` 互斥报错；默认 `BaseLossConfig.v2_shear_weight == 0`。

本地 `python -m unittest tests.test_phase10_v2_shear_loss -q` 与服务器
`/opt/hpc/miniforge/envs/ml-2026.10/bin/python` 下均为 **8 passed**；
未改模型、未优化任何权重（测试中的小网络仅作接线用，无训练 epoch）。

## 5　限制与资源风险

- 只做了 CPU 小样本（4 固定 crop + 12 随机 crop），没有做 GPU 计时/显存测量，
  也没有训练。主网络与切变辅助项的相对开销仍是未知数；实际训练前应先用
  一个 train batch 计时并观察显存。不得把本轮数值当成训练收益。
- 4 个固定 crop 的 `v2_shear_uv_valid` 全 True，16 个 crop 也全 True。
  因此 mask 真正排除缺测的路径只在合成单测中验证，不能宣称“全月无缺测”。
- 样本用 y0 作为预测状态（零残差），不是模型输出；这只是跨实现一致性核验。
- 本报告的 sigma、AGL 插值表、重网格权重、`c_*`/`weather_hourly` 全为项目
  自行生成（自建），模拟源是 WRF 输出而非观测；不将自建统计当外部真值。
- 未读论文、未读测试集分数、未改旧 RUN、未跑推理/训练。

## 6　数字来源

- 固定 crop、n_valid、loss：`results/phase10/v2_shear_cpu_20270101T042803Z/v2_shear_cpu_samples.csv`
  与 `.../v2_shear_cpu_checks.json`。
- 逐对误差与 MAE：`.../v2_shear_cpu_pairs.csv`。
- 随机 crop：`.../v2_shear_cpu_crop_consistency.csv`。
- 运行日志：`.../run.log`。
- 阈值（0.05、0.02、7 对）与 `max_abs_*`：`src/dl_train/v2_shear_loss.py` 与
  `.../v2_shear_cpu_checks.json`。
