#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""sidequest_les100m · 78 号:A3b 报告派生数字生成器(数字红线:脚本算,报告抄键)。

读 results/ 下五个 json(a3 / a3b 主摘要、双侧 bootstrap、温度扫描),计算报告中
用到的全部派生量(相对变化、秩直方图端桶倍数、spread–skill 摘要),写出
a3b_derived.json —— 报告中的每个派生数字均抄本文件键,主数字抄源 json 键。

用法(任意有 python 的环境,纯 json 派生,无模型计算):
  python sidequest_les100m/scripts/78_report_numbers_a3b.py \
      --results_dir sidequest_les100m/results
"""
import argparse
import json
import os


def rank_profile(summary):
    """秩直方图摘要:端桶与中部桶相对均匀期望的倍数(0 索引,N+1=17 桶)。"""
    rh = summary["rank_hist_main_pooled"]
    exp = summary["rank_expected_count_per_bin"]
    n_bins = summary["rank_n_bins"]
    mid = list(range((n_bins - 1) // 2 - 2, (n_bins - 1) // 2 + 3))  # 6..10(17 桶)
    return {
        "bin0_multiple": rh[0] / exp,
        "bin1_multiple": rh[1] / exp,
        "bin_last_multiple": rh[-1] / exp,
        "bin_secondlast_multiple": rh[-2] / exp,
        "mid_bins_mean_multiple": sum(rh[i] for i in mid) / (len(mid) * exp),
        "mid_bins_range": [mid[0], mid[-1]],
    }


def pct(x, y):
    """x 相对 y 的百分变化(如 -5.75 表示 x 比 y 低 5.75%)。"""
    return 100.0 * (x / y - 1.0)


def main():
    ap = argparse.ArgumentParser(description="A3b 报告派生数字生成器")
    ap.add_argument("--results_dir", required=True)
    args = ap.parse_args()
    rd = args.results_dir

    a3 = json.load(open(os.path.join(rd, "a3_summary.json")))
    a3b = json.load(open(os.path.join(rd, "a3b_summary.json")))
    a3b_sweep = json.load(open(os.path.join(rd, "a3b_temp_sweep.json")))
    boot_a3 = json.load(open(os.path.join(rd, "a3_crps_bootstrap.json")))
    boot_a3b = json.load(open(os.path.join(rd, "a3b_crps_bootstrap.json")))

    # 守门读数(预登记 §4;源:a3b_temp_sweep.json gates 段)
    g = a3b_sweep["gates"]
    gate_a, gate_b = g["gate_a_crps"], g["gate_b_rmse"]
    v14 = next(r for r in a3b_sweep["sweep"] if r["alpha"] == a3b_sweep["alpha_star"])
    v10 = next(r for r in a3b_sweep["sweep"] if r["alpha"] == 1.0)

    out = {
        "note": "A3b 报告派生数字;全部由脚本计算,主数字源键见各段 source 字段;"
                "报告抄本文件键(数字红线:可复现表达式)",
        "alpha_star": a3b_sweep["alpha_star"],
        "gate_pass": a3b_sweep["gate_pass"],
        "valid": {
            "source": "a3b_temp_sweep.json(sweep / gates)",
            "alpha_star_ratio": v14["spread_rmse_ratio"],
            "alpha_star_abs_dev": abs(v14["spread_rmse_ratio"] - 1.0),
            "baseline_ratio_alpha1": v10["spread_rmse_ratio"],
            "crps_pct_alpha_star_vs_alpha1": pct(v14["crps_speed_main"],
                                                 v10["crps_speed_main"]),
            "rmse_pct_alpha_star_vs_a1_valid": pct(v14["main_rmse_vec"],
                                                   v10["det_main_rmse_vec"]),
            "gate_a_line": gate_a["line"],
            "gate_a_pass": gate_a["pass"],
            "gate_b_line": gate_b["line"],
            "gate_b_pass": gate_b["pass"],
            "det_arm_consistent": a3b_sweep["det_arm_consistent_across_alphas"],
            "a1_test_reference_line_1p10": a3b_sweep["reference_a1_test"]["line_1p10"],
        },
        "test": {
            "source": "a3b_summary.json / a3_summary.json / a3b_crps_bootstrap.json "
                      "/ a3_crps_bootstrap.json",
            "rmse_pct_vs_a1": pct(a3b["main_rmse_vec"], a3b["det_main_rmse_vec"]),
            "rmse_pct_vs_a3_alpha1": pct(a3b["main_rmse_vec"], a3["main_rmse_vec"]),
            "rmse_line_1p10_of_a1": 1.10 * a3b["det_main_rmse_vec"],
            "crps_pct_vs_det_a1": pct(a3b["crps_speed_main"], a3b["mae_speed_det_main"]),
            "crps_pct_vs_a3_alpha1": pct(a3b["crps_speed_main"], a3["crps_speed_main"]),
            "spread_ratio_gain_factor": (a3b["spread_rmse_ratio"]
                                         / a3["spread_rmse_ratio"]),
            "spread_vec_pct_vs_a3_alpha1": pct(a3b["spread_vec_mean_main"],
                                               a3["spread_vec_mean_main"]),
            "rank_a3b": rank_profile(a3b),
            "rank_a3_alpha1": rank_profile(a3),
            "boot_delta_pct_a3b": boot_a3b["delta_pct_of_det"],
            "boot_delta_pct_a3_alpha1": boot_a3["delta_pct_of_det"],
            "boot_delta_gain": boot_a3b["delta"] - boot_a3["delta"],
            "mae_ens_pct_vs_det": pct(a3b["mae_speed_ens_main"],
                                      a3b["mae_speed_det_main"]),
            "spread_skill_a3b": [[b["rmse_vec"], b["spread_mean"]]
                                 for b in a3b["spread_skill_main"]],
            "spread_skill_a3_alpha1": [[b["rmse_vec"], b["spread_mean"]]
                                       for b in a3["spread_skill_main"]],
        },
        "truth_note": "LES 为模式输出,参考真值为项目自建口径(非观测)",
    }

    path = os.path.join(rd, "a3b_derived.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(json.dumps(out, indent=1, ensure_ascii=False))
    print("写出 {}".format(path))


if __name__ == "__main__":
    main()
