# 第37轮：v2 切变约束四折训练冻结记录

冻结时间：2027-01-01 10:17:55 UTC。分支 `experiment/phase10-v2-shear-run`，基线代码
`13ee1857587ad3a3f182839f3cc4dddcb26fd818`（第36轮修复并验证后的代码）。本提交只新增
派生配置、启动器和检查器，不改训练/评估程序；相对基线的功能性配置差异只有
`data.return_agl_tables=True` 和 `train.loss.v2_shear_weight=0.05`（逐行差异见
`docs/phase10/v2_shear_run_config.diff`）。全部运行时文件 SHA-256 见
`docs/phase10/v2_shear_run_freeze.json`。

**公开化说明（2027-01-01）**：4 个派生 YAML 的 `data.coarse_dir`、`statics_dir`、
`normalize_json`、`split_manifest` 含集群本地路径，因此**不随公开分支发布**；
其 SHA-256 仍记录在 freeze JSON 的 `files` 中（只有哈希，无路径）。公开的
`v2_shear_run_config.diff` 给出全部功能性差异。复现时请把上述四项换成自己的
数据根；配置数值未改。SHA-256 的预期值按原配置计算。

- 四个 tag：`p4_v2shear27to1_fold{1,2,3,4}`；配置在
  `configs/深圳/phase10_v2_shear_run/phase4/`，输出在
  `data/DL_result/ExperimentSchrodingerBridgeWindCanvas/config_wind_canvas_p4_v2shear27to1_foldN/`，
  与第3轮的旧 tag/旧目录分开，禁止自动续训。
- 不变的训练设置（逐折来自 7383ddc 的 `phase10_round2` 配置）：seed 78269、batch 2、
  150 轮上限、验证全通道 L1 早停 patience 40、use_amp=false、网络与优化器及随机裁切不变。
  仅数据配置增加 AGL 表开关，损失配置增加 v2 切变权重 0.05。
- 四折 split/normalize 与 `round2_.../d1/fold_file_hashes.csv` 的 SHA-256 一致；四折文件
  数（train/valid/test）为 480/48/168、432/72/168、432/72/168、456/72/168。测试集只做
  清单/计数核对，不在训练前读内容。
- 检查顺序：提交本冻结记录 → `157_phase10_v2_shear_run.sh check <run>`（CPU，写
  `code.txt`、复验配置差异、哈希、输入顺序、AGL 表和同裁切）→ 独立进程 `158_..._smoke.py`
  取第1折首个训练 batch 做一次前向反传（不建优化器、不 step、不存权重）→ 四折顺序
  `train` → 逐折 `84_ensemble_eval.py --weights model` 原测试协议。check 到 eval 前不提交
  改写代码；如任何一项失败即停并报告。
- 单卡时间硬限：**235 分钟**（从本轮第一个 GPU 动作起算，含 smoke 和终评）。执行前检查
  队列/显卡；资源异常、错位、非有限、跳批或失去公平对照时立即停止，不扩容、不调参。

运行目录：`results/phase10/v2_shear_run_20270101T101755Z/`。
