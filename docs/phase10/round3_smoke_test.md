# 阶段 10 第三轮结果脚本的合成数据自检

日期：2026-12-31  
脚本：`scripts/outline/139_phase10_round3_results.py`  
状态：仅为本地代码自检，**不是实验结果，不可引用任何数值**。

服务器连接受阻期间，用 `results/phase10/round2_20261230T095638Z/d1/` 的真实折
标签构造了一个 `/tmp/phase10_synth_run`：四折各 168 小时、8 层、每层每小时
11880 个样本，预算列之间满足 `D = D_uniform + D_spatial = D_speed +
D_turning`，累加器的总量与预算总量一致，并带满足几何恒等式的合成切变。
该目录只用于跑通读取、合并、加权和输出路径，不保存、也不代表真实 27→1 km
模型的结果。

自检发现并修正了 3 个会在真正拿到四折 eval 后才暴露的问题：

1. `fold_metrics` 中 `b1 - g["model_total"]` 按 pandas 标签对齐：合并后的 `b1`
   是 0..n-1 的新 RangeIndex，而 `g` 保留 groupby 的原索引标签，相减会把长度
   从 192 扩成 384。改为按位置对齐的 `.to_numpy()`，并加注释。
2. `shear_analysis` 中 `np.concatenate(...).strftime(...)` 会对 ndarray 调用
   datetime 方法。改为先 `pd.to_datetime(...)` 再格式化。
3. `dates.day.isin(...).to_numpy()` 在 numpy 日期数组上不存在。改为
   `np.isin(np.asarray(dates.day), ...)` 的布尔数组。
4. 另将 `dates` 显式 `DatetimeIndex`，保证 `all28`/`day22` 的日期筛选稳定。

修正后 `python3 scripts/outline/139_phase10_round3_results.py --run
/tmp/phase10_synth_run` 退出码 0：`fold_metrics`=32 行（4 个 fold + 28 个
day），`hourly_metrics`=672 行，`turn`=8 行（4 fold × 2 source），
`pairs`=288 行（83+51+31+96+27 五个子集），`shear`=340 行，
`turn_confound_cells`=16、`pairs_summary`=5、`pairs_covariates`=83、
`shear_worse_counts`=42 行。主表 83 行等预注册断言通过。

未对真实 eval 输出运行；未修改 `results/` 下任何既有数据；该自检结果在
提交信息中单独说明，不计入科学结论。
