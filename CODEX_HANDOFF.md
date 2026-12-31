# 本地 Codex 交接｜深圳 WRF 三维风场降尺度

**当前任务是接手第三轮四折验证的科研复核。** 这份交接基于 GitHub 的 `experiment/phase10-round3` 提交 `b013e44`。当时只见方案冻结和合成数据自检，未见真实四折结果。服务器是否已经运行，需要接手时重新核对。本文所在分支 `research/local-codex-handoff` 仅增加交接材料。

## 1　第一次打开目录

**可直接交给本地 Codex 的第一条消息**

> 请接手本项目的科研复核，先读根目录 CODEX_HANDOFF.md、AGENTS.md 和 CLAUDE.md。核对本地未提交改动和 GitHub 上 experiment/phase10-round3 的最新提交，对比 b013e44。先告诉我已有的真实实验结果、还缺哪些证据、你接下来会检查什么。若真实结果已经推送，直接独立复算并写出审阅报告。若只有冻结方案和合成自检，先查工作 agent 的执行进度，复核第三轮诊断脚本，给出最小修正建议。不要重复开训、切换运行中的工作目录、修改论文或覆盖历史结果。后续研究通过 GitHub 分支协作，中文回复。

**本地先做只读核对。** 云端对话、登录状态、服务器访问权限、未提交文件不会随 Git 迁移。先确认 origin 指向 [MOIPA/schrodinger-bridge-sr-micrometeorology](https://github.com/MOIPA/schrodinger-bridge-sr-micrometeorology)。不要把含认证信息的远端地址贴进报告。

```bash
git status --short --branch
git log -1 --oneline
git remote get-url origin
git ls-remote --heads origin "refs/heads/experiment/phase10-*" "refs/heads/research/*"
git fetch origin experiment/phase10-round3
git log --oneline b013e44..FETCH_HEAD
git diff --stat b013e44...FETCH_HEAD
git ls-tree -r --name-only FETCH_HEAD -- results/phase10
```

最后四条应连着执行，中途另一次 fetch 会改变 FETCH_HEAD。若本地仅拉过 main，可先按下方方法取得交接分支。若远端改名、浅克隆缺历史或访问失败，明确指出缺口，不用旧快照代替最新结论。工作 agent 也可能把结果推到新分支，按实际提交核对。

| 核对到的状态 | 本地下一步 |
|---|---|
| 只有 `a2ca787`、`b013e44` 或仅有代码改动 | 查看工作 agent 的最新回报。有权限时只读核对运行目录的 code.txt、loaders.json、训练日志、四份权重摘要及 test 输出。暂无服务器权限时向研究者说明缺少的状态，先做 CPU 检查。 |
| 服务器已有 RUN，训练或评估在进行 | 记录分支、实际 SHA、RUN 名和已完成折数。保留原工作树、进程和权重，让执行方继续。完成一折不等于其余折也完成。 |
| 仅部分折完成或脚本报错 | 先分清是数据、训练、评估还是汇总失败。能复用的权重和累计量留在原处。修复汇总问题无需重新训练。 |
| 已推送真实四折结果 | 从实际结果提交另建独立审阅分支，按第 4 节复算。报告中注明输入 SHA、运行目录、可重现范围、缺项和下一轮建议。 |

### Git 工作目录如何选择

已有本地仓库时，可在原目录执行以下命令创建**并列工作树**。适用于只抓取 main 的克隆，也不会切换原工作树。目标目录和新分支名须尚未使用。若已在交接分支，直接打开即可。

```bash
git fetch origin research/local-codex-handoff
git worktree add -b local/phase10-handoff ../wind-codex FETCH_HEAD
```

在本地 Codex 打开新目录 `../wind-codex`。若接手时第三轮已有新结果，先确认提交，再从该结果提交建立审阅分支。交接分支与后续实验可能各有新提交，保留本文件可用原工作树或 `git show local/phase10-handoff:CODEX_HANDOFF.md`。不要强推、清空未提交改动或为了获得文档合并整条实验链到 main。

## 2　研究者的目标与分工

研究者是大气科学专业学生，希望把已有降尺度实验组织成可发表的科学问题。重点关注空间结构在不同天气条件下的恢复能力、证据是否充分和结论的适用范围。负结果也应进入论文判断。当前任务不涉及专利修改。

- **本地 Codex** 读代码和论文、质疑结论、复算小表、设计可证伪的实验。需要新增实验时，在 Git 写清数据划分、命令、预期产物、算力、验收和失败条件，返回分支、SHA 和可转发的执行指令。
- **工作 agent** 在具备数据、静态表、权重和 GPU 的服务器执行，回传脱敏报告、汇总表、脚本和提交号。研究者在两端传递任务与结果。云端子代理不会自动迁移到本地。
- **研究者** 决定论文主张和资源投入。沿用独立实验分支与审阅分支，保留 main 和论文 v2.2，直至研究者明确安排合并或改稿。

## 3　先理解证据，再看模型

深圳 2020 年 7 月 WRF MYJ，d01、d02、d03、d04 的水平网格距分别为 27、9、3、1 km。阶段 10 用 9 和 27 km 输入重建 d04 风场。当前主线是 WindCanvas 残差回归，模型给出相对水平插值基线 B0 的订正。不能将本阶段结果直接归给薛定谔桥或扩散模型。d04 是模拟参照，稿件另有站点验证，二者证据范围不同。

模型输出 U、V 各 23 个模式层，W 有 24 个界面层，外加两条 10 m 诊断风通道，共 72 通道。当前主指标只用 30、50、70、100、150、200、300、500 m AGL 八层，10 m 单列。[10 m 归一化勘误](docs/勘误_y0_10m_归一化.md)解释了为什么不能混用旧基线。84 脚本摘要的 main_rmse_vec 含 10 m。

**来源声明**　粗端 log z0 来自 WPS 地表数据与 Noah 公式的离线重建，离地高度来自 PHB/g−HGT。两者均为项目自建，非老师提供的现成字段。[静态量提取代码](scripts/outline/10_extract_statics.py)及 [项目规则](CLAUDE.md)给出依据。天气标签、风型距离、匹配、误差余弦和探索性分层也为项目自建。对外报告须标注来源并追溯数字。

| 科学问题 | 已有证据与局限 |
|---|---|
| 水平风改善来自哪里？ | [首轮复核](docs/phase10/round1_review.md)与[诊断表](results/phase10/review_eaa961a/diagnostics.csv)显示，27→1 km 主种子相对 B0 的八层矢量 RMSE 降幅从 A 段 40.41% 降至 B 段 4.74%。去域均后的空间项解释了两段 MSE 收益差的约 93.5%。该项包含所有非均匀尺度。 |
| 快速转向是否伴随收益下降？ | A 为 7 月 16–19 日、B 为 30–31 日，均为 UTC。[分组表](results/phase10/review_eaa961a/turn.csv)中 27 km 两个种子均出现合并与分段符号反转。不能仅看合并结果。 |
| 背景风型覆盖是否有关？ | [覆盖表](results/phase10/review_eaa961a/exposure.csv)显示 B 的 48 h 中有 44 h 的 100 m 域均 U 低于训练最小值，域均风矢量模长均在训练范围内。仅为事后线索，不能归因于某个天气系统。 |
| 水平风改善能否保证切变改善？ | [第二轮复核](docs/phase10/round2_review.md)、[分层表](results/phase10/review_36aac6d/bands.csv)及[图](results/phase10/review_36aac6d/wind_shear.png)显示 B 段 27 km 两个种子的 100–500 m 矢量切变 RMSE 对 B0 分别升高 5.16%、3.17%。100 m 分界在看过六日结果后选定，属于探索项。 |

A、B 两段共六天。七月四折仍是同月内部验证，各折共享部分训练样本。服务器此前盘点仅见该月。若新增未用于选模的同配置月份，优先按[规程 D](docs/phase10/protocol.md)冻结时间和排除规则，再查看目标和误差。

## 4　第三轮收到真实结果后怎样验收

先读[第三轮执行单](docs/phase10/round3.md)、[冻结方案](docs/phase10/round3_freeze.md)和[合成自检说明](docs/phase10/round3_smoke_test.md)。冻结文件中“不启动 D/E”的文字与同页四折任务有歧义。具体执行范围按第三轮执行单和冻结清单交叉核对，仅 27→1 km、种子 78269 的四折内部验证，不增跑 E、第二种子或另一跨度。任何范围变化写入实际运行记录。

1. **身份和样本**　核对实际代码 SHA、训练配置、验证最优轮与各折权重哈希。按 [D1 固定清单](results/phase10/round2_20261230T095638Z/d1/) 验证每折 168 h，合计 672 个唯一 UTC，覆盖 7 月 4–31 日。训练与验证、测试之间最小间隔超过 24 h。每折使用自身训练统计、阈值和 B1 偏差。不得使用 24、133–135 重建或覆盖冻结清单。
2. **主检验 C1**　D_spatial = 去域均后 B0 的 MSE 减模型 MSE。Δ = 常规组平均 D_spatial 减高转向组平均 D_spatial。正值符合原假设。用每折 d02 标签，先分折再四折等权，附留一折范围、共同支持、速度×昼夜调整及 d01 敏感性。按[折表](results/phase10/review_36aac6d/fold_audit.csv)核对 d02 有效 633 h。合并小时只作诊断。
3. **风型匹配**　[固定配对](results/phase10/round2_20261230T095638Z/d1/matches_with_ids.csv)中 d02 折内匹配 83 对，14 个暴露日，53 个不同对照小时。按近组减远组、远组 UTC 日等权，control_weight 不重复相乘。去掉任一端在 30–31 日的配对后剩 51 对，同日限制 31 对。比较基线难度、空间相对降幅、订正场余弦和幅度比。
4. **垂直结构**　比较七个相邻高度层对的矢量切变 RMSE，单位 s⁻¹。按全 28 日和剔除 A、B 后的 22 日分列，报告两端风改善而切变恶化的分子和分母。不要把旧 profiles.csv 的切变模长误差当作矢量切变。22 日也属于历史同月。分开看层间误差余弦与订正场余弦。
5. **证据强度**　给出逐折数据、反向结果、缺项与可重现范围。缺少累计量时只核验可复算部分。勿把格点、相邻高度或复用的对照时次视为独立样本。先讨论时段依赖，再判断是否值得追加实验。

### 已知的脚本检查点

下列提示对应 `b013e44`，后续提交可能已修复。这里只记录问题，没有改动冻结代码。

- [141](scripts/outline/141_phase10_round3_diag.sh) 写到每折 `directcheck/diag`，[140](scripts/outline/140_phase10_round3_direct_shear.py) 默认读 `test/diag`。先核对四个首时次文件实际位置。140 的 `--diag-root` 是共用目录，不能直接指向某一折。检查输出 `shear_checks.json` 的 passed 字段和 28 个层对记录，不能仅凭进程退出码判断。
- 140 用 float64 重算单层误差，再按很严的容差对照[累计器](scripts/outline/agl_eval_common.py)。本次以第二轮 validate_fields 和 validate_eval 的四份同帧存档交叉检查，按 140 计算 e 和 e_acc，四份均未通过其首个 allclose。应先核对是否同一帧和同一批次，再核对浮点运算顺序与累加精度，记录差值及容差依据。该发现仅针对历史帧，尚未验证第三轮。不要通过改变冻结判据消除失败。
- [139](scripts/outline/139_phase10_round3_results.py) 输出汇总表到 RUN/results。复核配对天气协变量时，注意 R_far、R_control 使用旧月表的 R，按折的 R_fold 和 group_fold 要按当折 UTC 另核。139 主要处理全域，去边五格的结论需另查 budget_interior5。重复汇总应使用输入副本和新目录。
- 如果第三轮已经开始，维持运行工作树不变。把诊断修正放在独立审阅分支并记录输入 SHA 与修正 SHA。结果计算问题与训练本身是否失效分开判断。

## 5　哪些可在本地运行

在仓库根目录选用 Python 3.12、NumPy、pandas、Matplotlib 可重放以下 CPU 检查。无需服务器权重或 GPU。第三行建立新临时目录，不改历史 RUN。

```bash
python tests/test_phase10_review.py
python tests/test_phase10_round2.py
python -c "import subprocess,sys,tempfile,pathlib; out=pathlib.Path(tempfile.mkdtemp())/'review'; print(out); subprocess.run([sys.executable,'scripts/outline/136_phase10_round2_review.py','--out',str(out)],check=True)"
```

136 读取仓库中的真实历史累计量及折清单，按模拟文件名检查划分路径。第二轮清单 104 项中 92 项有文件，另 [12 份日志](results/phase10/review_36aac6d/missing_logs.txt)未提交。该检查不能证明服务器加载或四折训练通过。

[137 真实加载检查](scripts/outline/137_phase10_server_check.py)与[138 三阶段入口](scripts/outline/138_phase10_d1.sh)供服务器工作 agent 使用。内含 Linux 数据路径、静态表和独立结果目录要求。check 会写 code.txt，训练与评估会检查 HEAD。不要拿交接分支替换既有 RUN 的冻结提交。若确认没有启动且需要开始，先读第三轮执行单和已有冻结记录，保留一次检查、一次训练、一次正式评估的可追溯关系。

## 6　历史地图及下一次交接

| 主题 | 去哪里找 |
|---|---|
| 项目总体与导师要求 | [导师大纲](docs/导师大纲_任务计划与论文大纲.md)、[阶段 0 协议](docs/大纲阶段0_协议冻结.md)、[历史总表](docs/当前状态_20261130.md)。根 README 和早期交接有旧路线。 |
| 论文 | [v2.2 写作进度与各章索引](docs/论文/README_写作进度.md)，main 基线 `70ebe45`。阶段 10 的新诊断尚未写入这份正文。 |
| 第一轮 | 方案 `06335b0` → [实验报告](results/phase10/20261230T070756Z/REPORT.md) `eaa961a` → [复核与图表勘误](docs/phase10/round1_review.md) `76a8250`。 |
| 第二轮 | [实验报告](results/phase10/round2_20261230T095638Z/REPORT.md) `36aac6d` → [复核与加载修正](docs/phase10/round2_review.md) `c5c855d`。 |
| 第三轮 | 冻结 `a2ca787` → 合成自检修正 `b013e44`。以新提交中实际 RUN 和报告更新状态。 |
| 专利 | [仓库内交底材料](专利/README.md)。律师小修稿另行私下保存，不能拿仓库草案当律师定稿。 |

仓库为公开仓库。仅提交经过核对的文档、代码、脱敏日志摘要和统计表。不要提交凭据、私有往来、逐格点场、权重或完整服务器日志。第二轮曾提交逐格点诊断样本，公开范围待负责人确认，不要复制扩散或自行改写历史。下一次交接写清**最后核验 SHA、实际 RUN、已通过检查、未解决问题和下一步**，并更新入口，避免状态只留在对话中。
