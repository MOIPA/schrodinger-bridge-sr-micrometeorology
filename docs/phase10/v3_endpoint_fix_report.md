# 第 40 轮：V3-04 B0 端点误差来源修复简报

**性质**：本地 CPU、只读的事后重算，修复第 39 轮 `scripts/outline/162_phase10_v3_endpoint.py:103` 的 B0 端点来源错误。输入仍是已冻结的第 3 轮与第 37 轮档案及同一批 672 个测试小时；本轮没有访问服务器，没有训练、推理、调参或改动任何旧 RUN，也没有读取论文稿件。第 39 轮全部文件保持原样，仅作为历史记录；其中所有由错误 B0 派生的数值（B0 幅度项、B0 对齐项、B0 余弦、B0 最小值/最大值与相应汇总）自本报告起**撤回**，引用时应改引本轮。

## 1. 错误与修复

第 39 轮的 `build_hourly()` 中，B0 端点范数取了旧模型的 `acc_agl`，而 B0 切变项乘的是基线 `acc_sh_y0` 的 SSE：

```python
# 第 39 轮（错误）：B0 的两端来自旧模型，而非基线
"b0": _terms(old["acc_agl"], old["acc_sh_y0"])

# 第 40 轮（修复）
"b0": _terms(old["acc_y0"], old["acc_sh_y0"])
```

`acc_agl` 与 `acc_y0` 不是同一组数：`acc_y0` 是基线（插值）误差，`acc_sh_y0` 是基线切变误差。误配使 B0 的幅度项、对齐项和余弦失真；例如全期 30–500 m 的错误 B0 幅度项为 `62.661170`（恰与旧模型 `old_amplitude` 相同，这是误配的直接痕迹），正确值应为 `168.752722`。B0 的 `vec_mse` 一直来自 `acc_sh_y0`，本轮没有变。

修复只改这一处来源；第 39 轮脚本 `162` 未改。本轮脚本为 `scripts/outline/163_phase10_v3_endpoint_fix.py`，输出到新目录 `results/phase10/v3_endpoint_fix_20270102T063748Z/`。第 39 轮输出目录（`results/phase10/v3_endpoint_20270102T054800Z/`）原样保留。

## 2. 修复后的 B0 数值

下表给出全期（672 小时、4,704 个“小时×层对”单元）四种层带上界的 B0 累积量（单位 `s⁻²`；SSE 型，未除点数）。全期每个 30–500 m 单元有 `n=11,880` 个格点。

| 层带 | B0 `vec_mse` | B0 `amplitude` | B0 `alignment` |
|---|---:|---:|---:|
| 30–500 m | 3149.550981 | 168.752722 | 2980.798260 |
| 70–500 m | 1643.093618 | 126.375750 | 1516.717868 |
| 100–500 m | 1208.239784 | 108.204533 | 1100.035251 |
| 200–500 m | 551.543132 | 48.096130 | 503.447002 |

以全期 30–500 m 计，旧−新模型的 `ΔQ=210.295222`、`ΔM=−4.177209`、`ΔA=214.472431` 与第 39 轮完全相同（这些量没有使用错误 B0）。修复后的 B0 余弦不再越界：全期 30–500 m 的 B0 余弦最小 `0.223723`、最大 `0.999304`（第 39 轮错误值为 `−0.457827`/`0.998908`），最小对齐项 `0.072082`，零分母 0，非有限 0，`<−1` 和 `>+1` 计数均为 0。所有 scope 的 B0 余弦见 `v3_endpoint_cos_summary.csv`。

## 3. 单位与列名澄清

第 39 轮沿用的列名 `*_vec_mse`、`*_amplitude`、`*_alignment` 是**对 `n` 个格点求和后的 SSE**（单位 `s⁻²`），不是均方误差（MSE），也不应再除以 `n` 后才当作总量。为了可与第 39 轮逐列核对，本轮保留这些历史列名，但在 `v3_endpoint_summary.json` 的 `round40_correction.unit_note` 与本报告明确标注其含义；同时新增：

- `{b0,old,new}_rms_lower`、`_rms_upper`：`r/√n`，单位 m s⁻¹；
- `{b0,old,new}_vec_mse_per_point`、`_amplitude_per_point`、`_alignment_per_point`：`SSE/n`，单位 s⁻²。

例如 30–500 m 全期 B0 的 `vec_mse=3149.550981 s⁻²` 对应每格点 `0.000265... s⁻²`；`rms_lower=√(SSE_lower/n)`。逐行还给出 `row_check_n_obs_11880`、`row_check_hour`、`row_check_pair`、`row_check_layer_pair`、`row_check_denominator_positive`、`row_check_cos_in_unit_interval` 六个布尔字段，4,704 行全部为 True。

## 4. 未变部分与独立验证

- **旧/新模型及全部下游结论未变**：逐列比较第 39 与第 40 轮 `v3_endpoint_hourly.csv`，旧、新模型六组列（`r_lower/r_upper/vec_mse/amplitude/alignment/cos_uncentered`）最大绝对差均为 `0.0`；`v3_endpoint_common_qualification.csv`（21 行）、`v3_endpoint_common_transitions.csv`（189 行）、`v3_endpoint_strict_categories.csv`（42 行）逐表完全相同；`v3_endpoint_scopes.csv` 除 B0 三列外与第 39 轮相同。修复没有改旧、新模型的资格、joint/中性/严格反转计数：门槛 0 的全期共同资格仍为 4,444，旧→新 joint 4,015→4,138、严格反转 429→306。
- **独立复算（不是只查闭合）**：`independent_b0_validation()` 从原始 `acc_y0` 与 `acc_sh_y0` 的 SSE 重新构造 `r_lower`、`r_upper`、`vec_mse`、`amplitude`、`alignment` 与未裁剪余弦，再与表中 4,704 行、77 个 scope 行及 7 个 scope 的余弦摘要比对；逐行最大绝对差为 0.0，scope 最大差为 `4.55e−13`（浮点求和次序误差），余弦差 0.0，`all_pass=true`（`v3_endpoint_fix_independent_checks.json`）。
- **自动检查**：`v3_endpoint_checks.json` 共 39 项全部 True，含 `row_checks_all_true`、`independent_b0_validation_all_pass`、`b0_round39_wrong_source_detected`、`b0_r_lower_matches_acc_y0`。其中 `b0_round39_wrong_source_detected` 明确比较了“B0 取 `acc_agl` 的旧值”与正确的区别。
- **测试**：`tests/test_phase10_v3_endpoint_fix.py` 7 项通过；连同第 39 轮 `tests.test_phase10_v3_endpoint` 共 18 项通过。新增合成集成测试构造 `acc_y0 ≠ acc_agl`（`acc_y0` 端点 SSE=4，模型端点 SSE=1/9）的输入，断言 B0 严格跟随 `acc_y0`，而把模型输入乘 9 后全部 `b0_*` 列完全不变；其他测试覆盖余弦、资格计数、按 `n` 归一与独立验证。

## 5. 限制与复现

1. 仍是**同一批已看过的 672 个测试小时**上的事后描述性分析，不是对新样本的独立验证，也没有置信区间或因果含义。修复只纠正数值来源，不改变第 39 轮关于“端点误差分解是代数恒等式、不是机制/因果证据”的限制。
2. 第 39 轮的 B0 绝对值及由它派生的余弦/最小值/最大值**不可再引用**；旧文件保留用于审计但不应与新表混用。旧/新模型列的数值、资格与反转结论仍与本轮一致。
3. 没有访问服务器、没有训练/推理、没有使用子代理。输入档案与第 39 轮完全相同，仅本地 CPU。

复现：

```bash
python3 -m unittest tests.test_phase10_v3_endpoint tests.test_phase10_v3_endpoint_fix -q
python3 scripts/outline/163_phase10_v3_endpoint_fix.py --out results/phase10/v3_endpoint_fix_20270102T063748Z
```

产物：`v3_endpoint_hourly.csv`（4,704 行 × 新归一/行检查列）、`v3_endpoint_scopes.csv`（77 行）、`v3_endpoint_common_qualification.csv`、`v3_endpoint_common_transitions.csv`、`v3_endpoint_strict_categories.csv`、`v3_endpoint_cos_summary.csv`、`v3_endpoint_v2_denominator.csv`、`v3_endpoint_checks.json`（39 项）、`v3_endpoint_fix_independent_checks.json`、`v3_endpoint_summary.json`、`v3_endpoint_schema.json`。
