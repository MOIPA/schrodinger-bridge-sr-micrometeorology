# Phase 10 v2 垂直切变辅助损失 CPU 小样本输出

- 分支：`experiment/phase10-v2-shear-check`，基线 `71d41f03b4f1109721d7317796a2c4e7d610fff9`。
- 报告：`docs/phase10/v2_shear_loss_report.md`。
- 只读、CPU、不训练、不推理。每个预测状态取 `y0`（零残差），不是模型输出。

## 文件

| 文件 | 行数 | 内容 |
|---|---:|---|
| `v2_shear_cpu_samples.csv` | 4 | 四折 train 首帧、固定 crop、n_valid 与 Torch/NumPy loss |
| `v2_shear_cpu_pairs.csv` | 28 | 4 折×7 对：预测/真值切变、torch/numpy 逐对 MAE、RMSE |
| `v2_shear_cpu_crop_consistency.csv` | 12 | 4 折×3 随机 crop 的 n_valid 与 Torch/NumPy loss |
| `v2_shear_cpu_checks.json` | — | 汇总阈值、最大差与检查标志 |
| `manifest.json` | — | 本轮全部交付文件的 SHA-256 与字节数（仓库根） |

## 关键核对

- 固定 crop 4 个、随机 crop 12 个，`n_valid_pairs` 都是 **73 815**（=7×95×111）。
- 16 个样本的 `v2_shear_uv_valid` 掩码都全 True；掩码在 `nan_to_num` 之前生成，
  防止有限填充值被当有效。
- 4 个固定 crop 的 Torch/NumPy loss 最大绝对差 **1.75e−9**；28 个 fold×pair
  的逐对 MAE 差在 float32 显示精度内为 0；12 个随机 crop 的最大差 **1.63e−9**。
- 单测 8 项通过（本地 torch 2.6 / 服务器 py3.13 各一遍）。

## 自建与限制

- 切变损失、lambda、归一化标尺、重网格/AGL 表与有效 mask 均为项目自建
  （自建自算），不是导师提供的现成文件；模拟源是 WRF 输出而非观测。
- 只覆盖 4 个首帧固定 crop + 12 个随机 crop；mask 在这 16 个样本全 True，
  不能外推成全月无缺测；未做 GPU 计时、未训练、不读测试集分数。
- `u10/v10` 共用 `fn['u10']['sigma']`，沿用原 `DatasetWindCanvas` 口径。
