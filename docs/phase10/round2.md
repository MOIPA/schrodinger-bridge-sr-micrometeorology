# 第二轮执行单｜背景风型覆盖与局地订正

> 给执行 agent　从 `origin/research/phase10-review` 新建 `experiment/phase10-round2`。先读[复核](round1_review.md)及[规程 D](protocol.md)。本次完成 D0、独立数据盘点、D1 的清单生成与资源估计，提交后回传 GitHub 链接。旧结果只读。先不启动四折长训练、不改论文。若有独立数据，先冻结可用期与方案，暂不打开新目标和误差。D0 受阻仍可继续清单与预检。

**科学问题**　深圳低层风场在风速相近、昼夜相同的条件下，训练中较少出现的背景风矢量，是否伴随较低的空间订正收益和较差的订正形态吻合度？竞争解释包括风速覆盖不足、基线本身更容易、域均偏差、日变化、边界效应和单次天气主导。距训练样本的距离、配对和判断标准均为项目自建，非老师提供。这是看过历史结果后提出的新假设，保留 C1 快速转向检验的原地位。所有七月数据仅供内部复核。

## D0　一次冻结推理补两个缺口

1. 服务器从本分支新建工作分支，打开首轮相同 Python 环境，核对路径、原 tag 配置、checkpoint 哈希、静态表和 split。记录 git SHA、环境、GPU 和计时。当前 130 仅识别原 2020-07 两段。不要把旧 commands.sh 改个目录就用于新月份，121、125–129 等含固定时间或输出路径。
2. 从仓库根目录执行。目录名必须唯一，失败重试另开目录。先确认默认 data 链接指向原实验，模型权重选 model。

```bash
set -euo pipefail
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
RUN="$PWD/results/phase10/round2_$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$RUN"
mkdir "$RUN/b0"
git rev-parse HEAD > "$RUN/commit.txt"
python tests/test_phase10_review.py
python scripts/outline/131_phase10_support.py --out "$RUN/feasibility"
python scripts/outline/130_phase10_review.py --out "$RUN/before"
/usr/bin/time -v python scripts/outline/84_ensemble_eval.py --mode reg \
  --tags p3_arch_reg,p4_27to1_reg --split test --device cuda:0 \
  --weights model --n_ensemble 1 --phase10_budget_dir "$RUN/b0" \
  --out_dir "$RUN/b0" 2>&1 | tee "$RUN/b0.log"
python scripts/outline/130_phase10_review.py --out "$RUN/review" --b0-dir "$RUN/b0"
```

3. 每 tag 144 h。确认 acc_sh_y0、acc_sh 使用同一掩码、同层对。130 会核对旧主种子 acc_y0、acc_agl、acc_sh 的全域计数及逐时平方和（rtol 1e−5，atol 1e−10）。若失败，保存首个偏离的时刻、层与最大偏差，查权重、归一化、硬件和数值精度，禁止放宽容差后静默合并。B0 与种子无关，两种子复用核验后的 B0。另用两个单帧独立构造 (U上−U下,V上−V下)/Δz 对照累计器。按七对层池化，报模型相对 B0、B2 的 RMSE 和降幅。
4. 新导出的 budget_interior5_*.csv 已从四边各去掉 5 格。每个 tag 144×8 行，逐层应有 89×110=9,790 点。按 UTC 连接首轮 d02 分组。全样本按 A、B 计算 D、D_spatial、D_uniform、G；有效转向子集另算 Δ。与全域同口径比较符号和大小，逐日留一。内部区域与水陆分区有重叠，禁止相加。若内部区域 D_spatial 反号或 A−B 反号，优先排查边界插值和缓冲区。

## D1　冻结数据与预检

**优先获取独立天气过程。** 查清所有可用时段、起报、spin-up、网格、MYJ 配置、层数、静态版本、缺测和先前调参使用记录。需要同时存在 d01、d02 和 d04 的小时数据或可可靠生成相同输入的原文件。把确切 UTC 和剔除原因、训练样本哈希、主权重、阈值及评估代码提交到 freeze.md 后再看新目标。新月份沿用原训练统计量和样本库。按规程 D 先检验 C1，再做下述新对照。新时期禁止套用 130、131 固定的七月清单。

**若仍仅有七月。** 131 只读取首轮 weather_hourly 的粗端风和昼夜，不读取 d04 目标和模型误差。预检见[折表](../../results/phase10/review_eaa961a/feasibility/fold_summary.csv)、[逐时角色](../../results/phase10/review_eaa961a/feasibility/fold_hours.csv)和[匹配清单](../../results/phase10/review_eaa961a/feasibility/matches.csv)。d02 为共同诊断，不加入 27 km 网络。d01 复做敏感性。日期均为 UTC。

| 折 | 测试日 | train / valid / test / 隔离 h | 矢量远且速度近 h | 两者均近 h |
|---|---|---|---:|---:|
| 1 | 04–10 | 480 / 48 / 168 / 48 | 11 | 93 |
| 2 | 11–17 | 432 / 72 / 168 / 72 | 2 | 156 |
| 3 | 18–24 | 432 / 72 / 168 / 72 | 33 | 94 |
| 4 | 25–31 | 456 / 72 / 168 / 48 | 46 | 78 |

- 比对服务器原始清单。原 valid 为 1–3 日，test 每折 7 天。按规程 D 从 train 排除距离原 valid 或 test 不超过 24 h 的样本，valid 从自身去掉紧邻 test 的一天。预检脚本用完整日实现。若存在滑窗或起报重叠，另查输入的实际时间覆盖。必须列出实际使用的全部原文件时刻，含小时内 10 min 文件。
- 为每折建立隔离目录，按 fold_hours.csv 的 role 重建 split.json，excluded 单独留档。连续日期块含 idx、start、end、split，与 hours 完全对账。不得直接用 24 复制的旧统计量。每折只复用经确认与训练时段无关的静态网格。用 [40_stats](../../scripts/outline/40_stats.py) 在各折 train 独立估计归一化，隔离附带绘图路径。按折重算 R、训练中位风速、B1，跨块前 3 h 的 R 置缺。检查是否有全月计算的动态输入被当作静态量使用。
- 用 [27 km 原配置](../../configs/深圳/phase4/config_wind_canvas_p4_27to1_reg.yml) 派生四份 yml，tag 保留 p4_ 前缀，显式指定折目录、split_manifest、normalize_json、唯一 run 和 checkpoint 目录，不续训旧权重。先交 dry_run.md，附三组间最小时间差、缺帧、输入形状、统计文件与路径核验、预计单折 GPU 小时和磁盘需求。新清单、阈值与匹配 ID 单独提交。缺项列明原因。

## D1 后续训练与检验规则

先核对预算再跑。优先 27→1、78269 四折，四折全部报告，沿用原验证早停和训练上限。逐折使用以下命令，实际路径写入可复现脚本。评估入口须先在小样本核对折号和 test manifest，输出不得落回原目录。

```bash
python scripts/outline/40_stats.py --fine_dir "$FINE" --coarse_dir "$COARSE" --static_dir "$FOLD" --schemes myj
python scripts/train_regression_model.py --config_path "$CFG" --device cuda:0
python scripts/outline/84_ensemble_eval.py --mode reg --tags "$TAG" --split test \
  --cfg_root "$CFG_ROOT" --ck_root "$CK_ROOT" --device cuda:0 --weights model \
  --n_ensemble 1 --out_dir "$EVAL" --phase10_budget_dir "$EVAL"
```

全月 672 个唯一留出小时。保存每折最佳轮、验证曲线、逐时八层表、矢量切变、内部区域表。9 km 与第二种子作为后续方向核验。折间共享训练样本，不能据此宣称独立盲测。

### 在看留出误差前确定对照

1. 从 c_u、c_v 生成 d02 的 100 m 域均向量 x，速度取 ‖x‖。每个测试小时到每个不同训练 UTC 日，分别求最小 ‖x−y‖ 与最小 |‖x‖−‖y‖|。将各日最小值排序，各取第三小。这样同一日的连续小时不会重复充当三个相似日。单位 m/s。
2. 训练小时逐个排除自身所在整日，重复上述计算。两种距离分别用训练分布 Q75（linear）作界，严格大于为远。只在速度距离近的样本中对比矢量远和近，保留另两组的样本数及描述。距离是训练覆盖的代理量，未分离方向、垂直切变、环流和地表通量的独立效应。
3. 同折测试集内，每个矢量远小时选择一个昼夜相同、风速差 ≤1 m/s 的矢量近小时。按风速差最小、UTC 最早打破平局，允许复用并记录权重。不匹配时保留空值。同日限制独立重做。按现有 d02 清单，同折为 83/92 对，涉及 53 个不同对照小时，同日仅 31/92 对，涉及 17 个不同对照小时。不可当作 83 或 31 次独立试验。第 2 折仅 2 个候选暴露小时，单列。
4. 主分析仍逐折给 C1 的 Δ。新增对照计算每对 D_spatial(近)−D_spatial(远)，先对八层池化，再按远组 UTC 日平均，最后按有配对的日等权。并列基线与模型空间 MSE、空间相对降幅、域均项、全场 G。比较两组按相同日权重聚合内积后的 ρ 和 a，零范数记 NA。记录各折、各日、逐日留一、去掉 30–31 日、同日配对及 d01 结果。另表检查风速差、R、100–500 m 切变、PBLH 与 HFX 的组间分布。复用对照按配对权重计入。
5. 若远组绝对收益下降但相对降幅和 ρ 保持，优先考虑基线难度变化。若三者都下降且同日限制、去月底后仍保持，支持进一步独立复核“形态失配”解释。若符号依赖月底、无共同支持或集中于单个过程，报告无法区分。七月只作描述。独立样本 C1 沿用规程 D 的连续块重采样和最低报告条件。配对诊断先按过程展示，不能把共享对照当独立样本。

## 回传

在新 RUN 内提交 REPORT.md、freeze.md 或缺数清单、dry_run.md、命令、输入哈希、测试日志、修正图源表和逐时小表。告知分支与 SHA，列出失败项和负结果。模型、原始场、密钥不上库。本轮不启动 E。若仅有单月，优先补同区域同配置、覆盖多个风向和多次天气过程的独立时段。
