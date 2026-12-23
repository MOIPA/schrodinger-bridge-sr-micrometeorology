# A3b 报告:采样温度校准修 A3 生成式臂欠离散(α*)

- 日期:2026-12-23;执行代理:cal-les100m;判据来源:[预登记_A3_离散校准.md](预登记_A3_离散校准.md)(**先冻结、后看数**,本文 §3 对号)
- 干预对象:A3 两步法生成臂(冻结 A1 骨干 + EDMCorrector 残差头)的**采样温度**;不重训、不改主线 `src/`
- 真值口径:LES 模式输出为参考真值,**项目自建口径(非观测)**,与 A3 报告一致(自建项红线:显式标注)
- 数字红线:本文每个数字注明来源 json 键;主数字抄源 json,派生量抄 `results/a3b_derived.json`(由 `scripts/78_report_numbers_a3b.py` 计算,内含表达式)

---

## 1. 一句话结论

给 EDM 采样初值噪声乘温度 α(=1.4,valid 上 |spread/RMSE−1| 最小)后,test 单次读数:CRPS 0.9972→0.9399(−5.75%)、集合均值 RMSE 2.5171→2.4942(−0.91%)、spread/RMSE 0.4414→0.5889(×1.334)、秩直方图端桶 2.58×/4.33×→1.72×/3.06×——**欠离散显著减轻、CRPS 与 RMSE 同时小改善、守门全过**,但 test 比率仍 <1(残存欠离散,见 §7 局限)。

## 2. 干预定义(预登记 §1 对号)

读码结论(`scripts/75_ensemble_eval_edm.py` → `src/dl_model/edm_correction.py`):A3 采样是**确定性 ODE**(Karras 2022 预条件 + Heun 二阶,steps=24,σ: 80→0.002→0),积分过程**无逐步注噪**;16 成员的随机性唯一来源是初值噪声(同批同 seed 局部 CPU generator,`sample_seed=1000`,与 a3_summary.json `sample_protocol` 一致)。

因此温度干预收敛为:**初值噪声 × α**(r_init = α·σ_max·ε),α=1 时同 seed 逐位复现 α=1 现状。实现:`scripts/75_ensemble_eval_edm.py` 新增 `--temp`(默认 1.0)与 `sample_edm_with_temp()`——逐行复制主线 `EDMCorrector.sample()`、唯一改动初值噪声幅度,ODE 积分调用主线函数零分叉;每个 α 运行内嵌自检(temp=1.0 与主线 `sample()` 逐位一致)。

## 3. 预登记判据对号(§3–§5)

| 预登记条款(冻结) | 执行结果(键) | 判读 |
|---|---|---|
| §3 选择:α\*=argmin\|spread/RMSE−1\|,仅 valid 30 帧扫 α∈{1.0,1.2,1.4,1.7,2.0,2.4} | α\*=**1.4**,`a3b_temp_sweep.json:alpha_star`,|dev|=0.0061(`a3b_derived.json:valid.alpha_star_abs_dev`) | 唯一最近 1 的 α,无并列 |
| §4 门 A:CRPS(α\*)≤1.05×CRPS(1.0) | 0.5078 ≤ 0.5286(`a3b_temp_sweep.json:gates.gate_a_crps`),劣化仅 +0.86%(`a3b_derived.json:valid.crps_pct_alpha_star_vs_alpha1`) | **PASS** |
| §4 门 B:RMSE(α\*)≤1.10×A1 同切分 valid 确定性读数 | 1.4160 ≤ 1.4917(`gates.gate_b_rmse`),+4.41%(`valid.rmse_pct_alpha_star_vs_a1_valid`) | **PASS** |
| §4 参照(非门):A1 test 2.4523、1.10 线 2.6975 | test 实测 2.4942 < 2.6975(`a3b_derived.json:test.rmse_line_1p10_of_a1`) | 一致 |
| §5:test 只跑**一次** α\* | job 960 单次,α 从 `a3b_temp_sweep.json` 机械读入(sbatch afterok 链,§8) | 守门不可绕行 |

门 B 口径说明(预登记已写明):委托原文引 A1 test 2.4523,但门 B 比较的是 valid 切分读数,跨切分绝对线不可比,故按**同切分 A1 valid 确定性读数** 1.3561(`a3b_temp_sweep.json:det_valid_rmse_vec`)执行;A1 test 2.4523 及 2.6975 线作为参照读数并记录。

## 4. valid 温度扫描(30 帧,N=16,seed 协议不变)

源:`results/a3b_temp_sweep.json:sweep`(逐 α 完整 json 在 `results/a3b_valid/a3b_t<α>_summary.json`):

| α | spread/RMSE | CRPS(fair, 风速) | 集合均值 RMSE(矢量) | det RMSE(A1 臂) |
|---|---|---|---|---|
| 1.0 | 0.7386 | 0.5035 | 1.4022 | 1.3561 |
| 1.2 | 0.8644 | 0.5021 | 1.4067 | 1.3561 |
| **1.4** | **1.0061** | 0.5078 | 1.4160 | 1.3561 |
| 1.7 | 1.2386 | 0.5326 | 1.4388 | 1.3561 |
| 2.0 | 1.4832 | 0.5781 | 1.4720 | 1.3561 |
| 2.4 | 1.8006 | 0.6691 | 1.5302 | 1.3561 |

- spread 随 α 近似线性放大的同时,CRPS 在 α≈1.2 处有浅谷(0.5021),α\*=1.4 处仅 +0.86%——离散度修正的 CRPS 代价在本网格内可忽略
- **det 臂六个 α 读数逐位一致**(`a3b_temp_sweep.json:det_arm_consistent_across_alphas`=True,1.356120077492267):温度不触碰确定性臂的机检证据
- 注意:valid(训练日 07-13 夜间子集)在 α=1 时比率即 0.7386,test(07-30 全天)为 0.4414——欠离散幅度本身随切分/个例变化,§7 局限据此

## 5. test 单次读数(α\*=1.4,150 帧,N=16)

主数字抄 `results/a3b_summary.json`,对照列抄 `results/a3_summary.json`(α=1),派生量抄 `results/a3b_derived.json:test.*`:

| 指标(A3 报告口径) | A3b(α=1.4) | A3(α=1) | 相对变化 |
|---|---|---|---|
| 集合均值矢量 RMSE `main_rmse_vec` | 2.4942 | 2.5171 | −0.91%(`rmse_pct_vs_a3_alpha1`);vs A1 det 2.4523 为 +1.71%(`rmse_pct_vs_a1`),< +10% 线 |
| CRPS fair Hersbach 风速 `crps_speed_main` | **0.9399** | 0.9972 | −5.75%(`crps_pct_vs_a3_alpha1`);vs A1 det MAE 1.2957 为 −27.46%(`crps_pct_vs_det_a1`) |
| 集合 MAE 风速 `mae_speed_ens_main` | 1.3010 | — | vs det 1.2957:+0.40%(`mae_ens_pct_vs_det`) |
| spread(矢量)`spread_vec_mean_main` | 1.4687 | 1.1111 | +32.19%(`spread_vec_pct_vs_a3_alpha1`) |
| **spread/RMSE** `spread_rmse_ratio` | **0.5889** | 0.4414 | ×1.334(`spread_ratio_gain_factor`) |
| 秩均值 `rank_mean_main` | 8.863 | 8.991 | 向理想 8.0 靠近 |

秩直方图(17 桶,均匀期望倍数;`a3b_derived.json:test.rank_a3b` / `rank_a3_alpha1`,源 `rank_hist_main_pooled` ÷ `rank_expected_count_per_bin`):

| 桶位置 | α=1 | α=1.4 |
|---|---|---|
| 桶 0(成员整体偏低侧) | 2.582× | **1.725×** |
| 桶 16(成员整体偏高侧) | 4.333× | **3.062×** |
| 桶 6–10 均值(中部) | 0.517× | **0.691×** |

spread–skill(`spread_skill_main`,误差分箱:RMSE_vec vs spread_mean;源 a3b / a3):

| 误差分箱 | α=1:(RMSE, spread) | α=1.4:(RMSE, spread) |
|---|---|---|
| 1 | (2.312, 0.837) | (2.374, 1.177) |
| 2 | (2.404, 1.006) | (2.444, 1.374) |
| 3 | (2.529, 1.158) | (2.517, 1.531) |
| 4 | (2.797, 1.443) | (2.635, 1.793) |

离散度仍随误差分箱单调上升(条件分辨率保留),幅度整体抬升;最高误差桶 1.79 仍低于对应 RMSE 2.63——欠离散残存。

**bootstrap(A3 报告协议不变:块=小时,2000 次,seed 0)**,`results/a3b_crps_bootstrap.json`(α=1 对照抄 `a3_crps_bootstrap.json`):

- Δ = det − edm = **0.3558**,95% CI [0.3357, 0.3764],相对 det **−27.46%**(`delta`/`delta_ci95`/`delta_pct_of_det`),显著(CI 不含 0,`significant`,25 个日块)
- α=1 对照:Δ=0.2985,CI [0.2832, 0.3138],−23.04%;增益 +0.0573(`a3b_derived.json:test.boot_delta_gain`)

## 6. 工程发现(数字红线第 4 条:复核结论入报告)

1. **逐位一致自检 ×8 全过**:冒烟 1 次 + valid 6 α + test 1 次,每次运行内嵌 "temp=1.0 与主线 EDMCorrector.sample 逐位一致" 自检(见 `logs/a3b_sweep.out`、`logs/a3b_test.out`),温度实现与主线零分叉的逐次机检证据。
2. **det 臂逐位一致**:valid 扫描 6 个 α 的 `det_main_rmse_vec` 全部为 1.356120077492267;test 的 `det_main_rmse_vec` 2.45228946353312 与 A3 报告 A1 读数逐位一致——确定性臂完全不受采样温度影响。
3. **两处独立计算交叉印证** CRPS 相对改善:bootstrap 侧 `delta_pct_of_det`=27.46115571310145 与 summary 侧 `crps_pct_vs_det_a1`=−27.461158833671117(不同表达式同源数字,差 3×10⁻⁶,数值舍入级)。
4. **守门执行的不可绕行性**:α 的 test 运行不是人读数后手动提交,而是 sbatch `--dependency=afterok` 链(959 扫描+选 α → 960 test),960 的脚本从 `a3b_temp_sweep.json` 机械读 `alpha_star` 并 `assert gate_pass`——若门不过,链即断,test 无法跑。
5. spread(§5 spread_vec_mean_main)与秩直方图(§5 端桶/中部倍数)互相自洽:spread 放大 1.32 倍 ⇔ 秩直方图中部桶填充 0.517×→0.691×、端桶回缩——两个独立统计量同向,排除"单项数字偏好看"的风险。

## 7. 局限(如实)

1. **温度是采样侧校准,不改模型本身**:欠离散的结构性原因(σ_d=0.549391508102417 为在线估计的全局标量、训练仅 126 帧 07-13 等)未动;若要求 test 比率≈1,本结果说明单靠全局温度不足,建议后续重训侧逐通道/条件 σ_d(**仅建议,本次不做,预登记红线**)。
2. **valid→test 校准不完全迁移**:valid(训练日夜间弱风子集)α=1 比率 0.7386,test(07-30 强风跨日)0.4414——欠离散幅度随个例变化,单一全局 α\* 在 valid 校到 1.006,test 仍 0.589;U 形减轻(端桶 2.58×/4.33×→1.72×/3.06×)但未消除。
3. **单例 150 帧外推未验证**:test 为一个 LES 个例;其他个例/季节未测。
4. **集合 MAE 仍略差于确定性臂**(+0.40%,`mae_ens_pct_vs_det`),集合优势体现在 CRPS(分布形状)而非均值点精度。
5. 集合成员 16 个的秩直方图本身自选效应(Hersbach fair 口径)与 N 无关的形状偏差无法由温度消除。

## 8. 复现锚点

- 采样/评估:`scripts/75_ensemble_eval_edm.py`(`--temp`,新增 `sample_edm_with_temp()`);选择器:`scripts/77_temp_select_a3b.py`(§3/§4 机械执行);报告数字:`scripts/78_report_numbers_a3b.py`
- sbatch:`ops/sb_70_smoke_a3b.sh`(job 958)→ `ops/sb_73_temp_sweep_a3b.sh`(job 959)→ `ops/sb_74_temp_test_a3b.sh`(job 960,afterok 链);日志 `logs/a3b_smoke.out`、`logs/a3b_sweep.out`、`logs/a3b_test.out`
- 结果 json:`results/a3b_temp_sweep.json`(扫描+门)、`results/a3b_valid/a3b_t<α>_summary.json`(逐 α,含 `_perhour.npz`)、`results/a3b_summary.json` + `results/a3b_perhour.npz`(test 单次)、`results/a3b_crps_bootstrap.json`、`results/a3b_derived.json`(派生)
- 预登记:`docs/预登记_A3_离散校准.md`(本报告 §3 的判据来源;git 提交消息含"A3b 采样温度校准",见 git log)
