# Phase 10 v2 垂直切变辅助损失:第 36 轮有效点、设备与 AMP 修复

**初稿 v1 · 2027-01-01 · 只读 CPU 与单卡一次前向/反传**

- 分支：`experiment/phase10-v2-shear-fix`，基线 `bdd9274ba7d682987a60c904a362da8192e470b3`。
- 来源：第 35 轮 `experiment/phase10-v2-shear-check` 的自建辅助损失及 CPU 小样本
  （`docs/phase10/v2_shear_loss_report.md`）；本轮只修实现、补测试和做一次
  GPU smoke，不训练、不更新权重、不读测试集分数、不改旧 RUN。
- 自建说明：`V2ShearAuxLoss` 的高度对、归一化标尺、λ=0.05 与有效性 mask
  均为项目按任务口径自行实现，不是导师提供的现成损失函数。数据只来自既有的
  四折 **train** split、固定 crop 和既有权重初始化；本轮没有建立新的数据口径。
- 没有做 subagent、超参搜索或训练；没有改 L1 主损失、验证选模和固定权重。

## 0　结论摘要

1. 第 35 轮 `_pair_valid` 把去交错前的 U 邻点与 V 邻点错误地当成同一格，且
   未按实际 AGL idx 和零权重端点追踪全部必需源。本轮重写为：U 的东/西两个
   U 邻点取布尔与，V 的南/北两个 V 邻点取布尔与；对每一目标层，依
   `w·lo + (1−w)·hi` 只要求 `w>0` 的下端点和 `w<1` 的上端点；`-1` 按权重
   分别要求场 0 与 U10/V10，`-2` 恒要求 U10/V10。索引/权重表先整体校验，
   非有限、非整、越界或权重越界直接 `ValueError`，不静默修正。
2. 用户给出的 B1（23 层、3×3 画布、`idx[k]=k+3`、`w=.5`）反例现已满足：
   无缺测 28；仅 U[层4,行0,列2] 或 V[4,2,0] 缺时 **27**（旧 28）；
   仅 U[1,0,0] 缺时 **28**（旧 27）。层对计数按 27 个有效点乘 7 对核验。
3. 14 项单测全部通过（本地含 1 项 CUDA-only skip；服务器 14/14，含 GPU）。
   覆盖不可见源不影响 loss/梯度、非法表拒绝、AMP 下 FP32、CPU batch
   张量与 CUDA state 的混合设备、λ=0 原路径、随机裁切与原加载器顺序一致性。
4. 独立 `154` 对照：四折 train 同 seed 的 `return_agl_tables=False/True`
   在 x/y/y0/rho 上完全相等（8 个 item 检查），同一个 fold1 的 3 个
   shuffled batch 也完全相等。用修后代码重跑 `153`，16 个样本的 loss、
   逐对 MAE 与第 35 轮逐字节相同（最大 loss 差仍 1.746e−9），说明真实
   train 样本的 mask 全 True、此修复不改变当前验证数字。
5. 服务器 GPU0 空闲时，用原 fold1 train loader 的第一个 batch（B=2）和
   临时初始化网络，在 AMP 下做了一次前向+反传（**无 optimizer、无 step、
   无权重保存、无 test split**）。loss 0.326189，辅助项 FP32，梯度非零；
   参数 sha256 前后相同，峰值 allocated 0.911 GiB / reserved 1.072 GiB，
   forward（含辅助项）0.498 s、backward 0.295 s，总 1.22 s（另有批量装载
   0.425 s）；`timeout 300 s` 内完成。这是 smoke，不是训练效果证据。

## 1　修复内容

文件 `src/dl_train/v2_shear_loss.py`：

- `_check_tables`（新增）：要求 4 维同形、第二维 11、idx 有限且取整、
  `-2 ≤ idx ≤ n_levels−2`、权重有限且 `0 ≤ w ≤ 1`；在取裁切前对全表校验。
- `_target_valid`（新增）：按 `w·lo + (1−w)·hi` 追踪端点。用 `w>0` 判断
  是否要下端、用 `w<1` 判断是否要上端；`-1` 的端点 0 与 10m 锚点分别
  按其权重必要性判断，`-2` 无论如何都要求 10m 锚点。
- `_pair_valid`（重写）：先按原 `_destagger` 的公式做
  `valid_um = valid_u[..., :ny, :nx] & valid_u[..., :ny, 1:nx+1]`、
  `valid_vm = valid_v[..., :ny, :nx] & valid_v[..., 1:ny+1, :nx]`，再对
  两端目标层取 `_target_valid`，最后返回第 1..8 层之间的七对。
- `_zero_invalid_state`（新增）：在插值前用 `torch.where` 将无效 U/V
  源置零，避免 `0×NaN` 或有误的零权重点仍进入插值；真实有效性仍由
  `_target_valid` 的布尔量决定。
- 设备与精度：`agl_idx_m`、`agl_w_m`、`v2_shear_uv_valid` 移到 state 所在
  设备；state 与权重转换到 `self.sigma_u` 的 dtype（float32），AMP 下辅助
  项不再是半精度；`torch.where` 的零改由 `ep.new_zeros(())` 创建。
- 注释：`V2_SHEAR_NORMALIZER` 行把没有依据的 “RAMPS 标尺” 改为
  “2 × 0.01 s⁻¹ 的设计尺度”。数值 0.02 和 λ 默认 0.05 未改。

未改动的部分：L1 主损失、验证选模、`v2_shear_weight` 默认 0、仅在 train
分支调用辅助项、`loss_channels` 与辅助项互斥、以及第 35 轮由 dataset 在
`nan_to_num` 之前保存的 `v2_shear_uv_valid` 语义。

## 2　反例与机制核对

B1 设定为 23 个质量层、3×3 画布（去交错后 2×2）、`idx[k]=k+3`、`w=.5`，
因此每个有效点 7 对、满有效共 4×7=28 对。修后测试
`test_destagger_source_counterexamples` 的四条断言为：

| B1 情形 | 正确 | 旧实现 | 修后 |
|---|---:|---:|---:|
| 无缺测 | 28 | 28 | 28 |
| 仅 U[层4,行0,列2] 缺 | 27 | 28 | **27** |
| 仅 V[层4,行2,列0] 缺 | 27 | 28 | **27** |
| 仅 U[层1,行0,列0] 缺 | 28 | 27 | **28** |

另有三类定向测试：`test_only_nonzero_weight_endpoints_are_required` 将
`w` 从 .5→0→1 逐步改，确认只有零权重端的源不必有效；
`test_minus1_and_minus2_use_10m_by_weight` 验证 `-1` 时 U10 权重端点与
`-2` 恒需 10m；`test_illegal_tables_are_rejected` 覆盖 -3、上界、非整 idx、
负权重、>1 权重与 NaN 权重。`test_invalid_source_does_not_affect_loss_or_gradient`
把被判无效的源分别置 0 与置 NaN，loss 与全部上游梯度逐位相同，且该点梯度为 0。

## 3　独立对照与回归

- `tests/test_phase10_v2_shear_loss.py` 共 14 项；本地 `torch 2.6` 通过
  13 项、1 项 CUDA skip；授权服务器上的同一测试 **14/14 通过**。
- `scripts/outline/154_phase10_v2_shear_control.py` 建两套 fold 1–4
  train dataset：`return_agl_tables=False/True`；新路径仅多出
  `agl_idx_i/agl_idx_m/agl_w_i/agl_w_m/v2_shear_uv_valid`，x/y/y0/rho
  完全相同（`n_item_checks=8`）。同 seed 建两个 shuffled loader 的 3 个
  batch 亦全等（`n_order_batches=3`，`sample_order` 一致）。
- 以修后 `153_phase10_v2_shear_cpu_check.py` 在服务器重跑到
  `results/phase10/v2_shear_fix_cpu_20270101T100336Z`：4 个固定 crop 与
  12 个随机 crop 的 checks/samples/pairs/crop_consistency 与第 35 轮的
  对应文件 `diff` 无差异。n_valid=73 815，`max_abs_loss_diff_torch_numpy`
  1.7462e−9，`max_abs_mae_diff_torch_numpy=0.0`，16 个 mask 全 True。
  即：本轮修复只扩大了合成反例的覆盖，没有改变当前真实 sample 的数字。

## 4　GPU 单 batch smoke

运行前资源确认：`nvidia-smi` 显示空闲 GPU0（2 MiB 占用、0% 利用），
`squeue -u tangziqing` 为空；仅在 GPU0 上、`timeout 300 s` 下运行，使用
`torch 2.14.1+cu130` 与 NVIDIA RTX PRO 5000 Blackwell。配置为 fold1 原
train loader（`return_agl_tables=True`、`v2_shear_weight=.05`、AMP），
`cfg.loader.num_workers=0` 仅避免多进程噪声；batch 仍是原 loader 的第一个
shuffled batch，B=2，y 形状 (2,72,96,112)，`set_seeds(78269)` 下临时
初始化 `make_model`。没有 optimizer、没有 `.step()`、没有保存模型、没有
访问 test split。

`results/phase10/v2_shear_fix_gpu_20270101T100509Z/gpu_smoke.json` 的实测：

| 量 | 值 |
|---|---:|
| base L1 | 0.3064896762371063 |
| aux loss | 0.0196995809674263 |
| total loss | 0.326189249753952 |
| aux dtype | torch.float32 |
| 参数总数 / 有梯度张量 | 79 258 440 / 310 |
| 非零梯度元素 / 总梯度元素 | 41 544 / 79 258 440 |
| 梯度范数 | 0.3265179036783575 |
| 参数 sha256 前 = 后 | a8cc1760…f04c8d |
| 峰值 allocated / reserved | 0.9112 / 1.0723 GiB |
| 载入 .425 s；前向含 aux .498 s；反传 .295 s；合计 1.218 s | 见 JSON |

第一次尝试在统计梯度范数时因 `torch.sqrt(sum(float(...)))` 的标量类型错误
提前退出；该次已做前向与反传，但没有写结果、没有 optimizer/step。修正为
`math.sqrt` 后重跑才得到上表；两者都没有更新参数。这个失败不影响上述
“参数未更新”检查，过程记录在服务器日志中，不进入提交物。

## 5　限制与未做

- 只验证实现与一次性 GPU smoke，**不**声称训练精度提高，不做全量训练、
  验证集选模或性能比较，不改旧 RUN；没有新结果说明切变损失在全月数据上
  的收益。
- 16 个真实 CPU 样本的 pre-fill mask 全 True，因此 B1 的反例和非法表 /
  无效点路径的覆盖面来自合成单测；不把“全 True”当作“无缺测”。
- 3×3 画布、23 层只用于 B1 反例，不是实际 96×112×23 的替代结论。
- GPU 数字是一个未训练初始化网络的单 batch、AMP smoke（`forward_seconds`
  包含 aux），显存值在 `reset_peak_memory_stats` 之后测；不是吞吐基准。
- 不发布原始场、服务器路径或私有凭据；本轮代码与结果只含公开可复核的
  聚合统计和脱敏字段。

## 6　文件与复现

- 代码：`src/dl_train/v2_shear_loss.py`、`tests/test_phase10_v2_shear_loss.py`
  （修）；`scripts/outline/154_phase10_v2_shear_control.py`、
  `scripts/outline/155_phase10_v2_shear_gpu_smoke.py`（新增）。
- 结果：`results/phase10/v2_shear_fix_cpu_20270101T100336Z/`、
  `results/phase10/v2_shear_fix_control_20270101T100336Z/`、
  `results/phase10/v2_shear_fix_gpu_20270101T100509Z/`，均由根目录
  `commands.sh` 的公开入口说明重现；manifest 记录各文件 sha256。
- 本轮测试命令：`python -m unittest tests.test_phase10_v2_shear_loss -q`。
  数据根由调用者通过 `SBR_DATA_ROOT` 提供，服务器路径不写入仓库。
