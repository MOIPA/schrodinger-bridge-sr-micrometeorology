# P0-4 种子方差传播 bootstrap(主模型 p3_arch_reg)

y0 口径 = **修正后(12-23 勘误)**(mode=fixed_pooled;来源:results/phase4/y0_quirk_probe.json (p3_arch_reg.y0_pooled_fixed; 勘误后重算) 服务器侧修正副本 results/phase3_arch_y0fix/p3_arch_reg_perhour.npz)。
seed 数 = 2(临时:服务器训练不可用);日块数 = 6。

| seed | 主指标 RMSE | 增益 vs y0(修正口径) |
|---|---|---|
| p3_arch_reg | 0.8277 | +28.3% |
| p3_arch_reg_s2 | 0.8215 | +28.8% |

- y0(插值基线,修正口径)RMSE = **1.1544**
- seed 均值 RMSE = **0.8246**,sd = 0.0044
- 增益点估计(seed 均值)**+28.6%**

**CI blocked**:fixed_pooled 模式没有逐小时修正 y0(服务器不可达,quirk acc_y0 无法换算成 fixed:AGL 10 m 层是 u10 通道与第一模式层的插值混合,误差场非纯缩放,见 docs/勘误_y0_10m_归一化.md §1)。逐 seed 增益为精确点估计;CI 待服务器恢复后 --y0_mode npz。
