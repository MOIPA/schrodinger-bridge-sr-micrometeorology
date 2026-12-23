#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""sidequest_les100m · 77 号:A3b 温度扫描汇总 + 选择规则 + 守门(预登记执行器)。

读预登记 docs/预登记_A3_离散校准.md(冻结于看数字前),机械执行其 §3/§4:
- 输入:75 号逐 α 的 valid summary json(results/a3b_valid/a3b_t<α>_summary.json,
  同链路同键;α=1.0 为现状基线臂);
- §3 选择:α* = argmin |spread_rmse_ratio − 1|,并列取较小 α;
- §4 守门:门 A(CRPS 劣化 ≤ 5% vs α=1.0)、门 B(集合均值 RMSE 劣化 ≤ +10% vs
  A1 同切分 det 臂 det_main_rmse_vec);A1 test 2.4523 / 线 2.6975 仅作参照读数;
- 任一门不过 → exit 3(非零退出码挡住 sb_74 的 afterok 依赖,test 不被调度),
  同时把 verdict 写入 a3b_temp_sweep.json;
- 附带一致性核:各 α 的 det 臂读数应逐位一致(采样用局部 generator,det 臂
  不依赖温度;若不一致给出警告——不挡门,但写入 json 的 consistency 字段)。

用法(任意有 python 的环境,纯 json 聚合,无模型计算):
  python sidequest_les100m/scripts/77_temp_select_a3b.py \
      --sweep_dir sidequest_les100m/results/a3b_valid \
      --alphas 1.0 1.2 1.4 1.7 2.0 2.4 \
      --out sidequest_les100m/results/a3b_temp_sweep.json
"""
import argparse
import json
import os
import sys

# 参照读数(非门):A1 test 读数与其 1.10 线,出处 a3_summary.json / A3 报告 §4.1
A1_TEST_RMSE = 2.45228946353312
A1_TEST_LINE = 1.10 * A1_TEST_RMSE


def main():
    ap = argparse.ArgumentParser(description="A3b 温度扫描汇总 + 选择 + 守门(预登记执行器)")
    ap.add_argument("--sweep_dir", required=True,
                    help="75 号逐 α valid 产物目录(a3b_t<α>_summary.json)")
    ap.add_argument("--alphas", type=float, nargs="+",
                    default=[1.0, 1.2, 1.4, 1.7, 2.0, 2.4],
                    help="冻结网格(预登记 §2;默认值即冻结值)")
    ap.add_argument("--out", required=True, help="输出 a3b_temp_sweep.json")
    ap.add_argument("--crps_gate_factor", type=float, default=1.05,
                    help="门 A:CRPS 劣化上限因子(预登记 §4 冻结 1.05)")
    ap.add_argument("--rmse_gate_factor", type=float, default=1.10,
                    help="门 B:集合均值 RMSE 劣化上限因子(预登记 §4 冻结 1.10)")
    args = ap.parse_args()

    if 1.0 not in args.alphas:
        raise SystemExit("网格必须含 1.0(基线臂,预登记 §2)")

    rows = []
    for a in args.alphas:
        p = os.path.join(args.sweep_dir, "a3b_t{}_summary.json".format(a))
        if not os.path.isfile(p):
            raise SystemExit("缺 {} 的扫描产物: {}".format(a, p))
        with open(p) as f:
            s = json.load(f)
        assert s.get("split") == "valid", "{} 不是 valid 切分产物".format(p)
        assert s.get("sample_temp") == a, \
            "{} sample_temp={} != α={}".format(p, s.get("sample_temp"), a)
        assert s.get("n_ensemble") == 16 and s.get("sample_seed") == 1000, \
            "{} 的 N/seed 协议与 a3_summary.json 不一致".format(p)
        rows.append({
            "alpha": float(a),
            "spread_rmse_ratio": float(s["spread_rmse_ratio"]),
            "crps_speed_main": float(s["crps_speed_main"]),
            "main_rmse_vec": float(s["main_rmse_vec"]),
            "det_main_rmse_vec": float(s["det_main_rmse_vec"]),
            "spread_vec_mean_main": float(s["spread_vec_mean_main"]),
            "rank_mean_main": float(s["rank_mean_main"]),
            "n_frames": int(s["n_frames"]),
        })

    base = next(r for r in rows if r["alpha"] == 1.0)
    det_valid = base["det_main_rmse_vec"]           # A1 同切分读数(det 臂)
    n_frames = base["n_frames"]

    # ---- det 臂一致性核(各 α 应逐位一致;温度不触碰 det 臂) ----
    det_vals = sorted(set(r["det_main_rmse_vec"] for r in rows))
    det_consistent = len(det_vals) == 1

    # ---- §3 选择规则(冻结):argmin |ratio − 1|,并列取较小 α ----
    best = min(rows, key=lambda r: (abs(r["spread_rmse_ratio"] - 1.0), r["alpha"]))
    alpha_star = best["alpha"]

    # ---- §4 守门(冻结) ----
    gate_a = best["crps_speed_main"] <= args.crps_gate_factor * base["crps_speed_main"]
    gate_b = best["main_rmse_vec"] <= args.rmse_gate_factor * det_valid
    gates_pass = bool(gate_a and gate_b)

    out = {
        "arm": "a3b_temp", "split": "valid", "n_frames": n_frames,
        "n_ensemble": 16,
        "seed_protocol": "seed = 1000 + 100003*batch_idx(局部 generator,a3_summary.json 同款)",
        "grid": [float(a) for a in args.alphas],
        "pre_registration": "sidequest_les100m/docs/预登记_A3_离散校准.md(§2 网格 / §3 选择 / §4 守门)",
        "sweep": rows,
        "baseline_alpha_1.0": {
            "spread_rmse_ratio": base["spread_rmse_ratio"],
            "crps_speed_main": base["crps_speed_main"],
            "main_rmse_vec": base["main_rmse_vec"],
        },
        "det_arm_consistent_across_alphas": det_consistent,
        "det_valid_rmse_vec": det_valid,
        "det_valid_note": "A1 同切分 valid 读数(75 号同一循环 det 臂,det_main_rmse_vec);"
                          "门 B 基准(预登记 §4)",
        "reference_a1_test": {
            "det_main_rmse_vec_test": A1_TEST_RMSE,
            "line_1p10": A1_TEST_LINE,
            "note": "参照读数(非门):A1 test 读数 2.4523(a3_summary.json "
                    "det_main_rmse_vec)与其 1.10 线;委托消息原文引用,跨切分不可作门",
        },
        "selection_rule": "argmin |spread_rmse_ratio − 1|,并列取较小 α(预登记 §3)",
        "alpha_star": alpha_star,
        "alpha_star_abs_dev": abs(best["spread_rmse_ratio"] - 1.0),
        "alpha_star_valid": {
            "spread_rmse_ratio": best["spread_rmse_ratio"],
            "crps_speed_main": best["crps_speed_main"],
            "main_rmse_vec": best["main_rmse_vec"],
        },
        "gates": {
            "gate_a_crps": {
                "rule": "crps_speed_main(α*) ≤ {} × crps_speed_main(α=1.0)"
                        .format(args.crps_gate_factor),
                "alpha_star_crps": best["crps_speed_main"],
                "baseline_crps": base["crps_speed_main"],
                "line": args.crps_gate_factor * base["crps_speed_main"],
                "pass": bool(gate_a),
            },
            "gate_b_rmse": {
                "rule": "main_rmse_vec(α*) ≤ {} × A1 同切分 det_main_rmse_vec(valid)"
                        .format(args.rmse_gate_factor),
                "alpha_star_rmse": best["main_rmse_vec"],
                "a1_valid_rmse": det_valid,
                "line": args.rmse_gate_factor * det_valid,
                "pass": bool(gate_b),
            },
        },
        "verdict": "PASS:守门通过,执行预登记 §5(test 单次 α*)"
                   if gates_pass else
                   "FAIL:温度校准不可行(守门未过),不上 test,建议重训",
        "gate_pass": gates_pass,
    }

    with open(args.out, "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)

    print("== A3b 温度扫描汇总(valid,{} 帧,N=16)==".format(n_frames))
    print("{:>5} {:>18} {:>14} {:>14} {:>14}".format(
        "α", "spread/RMSE", "CRPS", "ens RMSE", "det RMSE"))
    for r in rows:
        print("{:5.1f} {:18.4f} {:14.4f} {:14.4f} {:14.4f}".format(
            r["alpha"], r["spread_rmse_ratio"], r["crps_speed_main"],
            r["main_rmse_vec"], r["det_main_rmse_vec"]))
    print("det 臂各 α 一致: {}".format(det_consistent))
    print("α* = {}(|ratio−1| = {:.4f})".format(alpha_star, out["alpha_star_abs_dev"]))
    print("门 A(CRPS×{}): {:.4f} ≤ {:.4f} → {}".format(
        args.crps_gate_factor, best["crps_speed_main"],
        args.crps_gate_factor * base["crps_speed_main"], "PASS" if gate_a else "FAIL"))
    print("门 B(RMSE×{}): {:.4f} ≤ {:.4f}(A1 valid)→ {}".format(
        args.rmse_gate_factor, best["main_rmse_vec"],
        args.rmse_gate_factor * det_valid, "PASS" if gate_b else "FAIL"))
    print("参照(非门):A1 test {} / 1.10 线 {:.4f}".format(A1_TEST_RMSE, A1_TEST_LINE))
    print("verdict: {}".format(out["verdict"]))
    print("写出 {}".format(args.out))
    if not gates_pass:
        sys.exit(3)


if __name__ == "__main__":
    main()
