# -*- coding: utf-8 -*-
"""120_phase8_10m_route.py — 阶段 8 单层 10 m 监督对照的统计汇总(纯 numpy)。

预注册见 docs/阶段报告/阶段8_单层10m路线.md(判据写于训练之前)。
本脚本只读已有 perhour npz,不训练、不写已有 results:

  * 新臂(10m-only):结果目录里的 `p8_*_10monly_s*_perhour.npz`
  * 已有主臂: p4_27to1_reg 的 s1–s4(acc_agl 不变);
              修正后的 10 m y0 统一取 results/phase4_y0fix/p4_27to1_reg_perhour.npz
              (新臂自己的 acc_y0 要与之逐小时一致,脚本先验证)

输出(默认):
  results/phase8_10m/phase8_10m_metrics.json   —— 全部数字 + 元数据
以及控制台 Markdown 表(可直接抄进报告)。

用法(服务器,仓库根):
  python scripts/outline/120_phase8_10m_route.py \
      --out_json results/phase8_10m/phase8_10m_metrics.json
"""
import argparse
import json
import os
import sys

import numpy as np

AGL = [10, 30, 50, 70, 100, 150, 200, 300, 500, 700, 1000]
N_MAIN_LEVELS = 9          # 10–500 m,主指标
STRATUM_ALL = 0            # 分层维 0 = 'all'
SE_IDX = 1                 # 指标维 1 = 平方误差和
N_IDX = 0                  # 指标维 0 = 计数


# --------------------------------------------------------------------------
# 同一 24 h 块 bootstrap 口径(与 93_skill_span_curve.py 的 iter_blocks 相同)
# --------------------------------------------------------------------------
def block_indices(n_hours, block=24, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    starts = np.arange(0, n_hours - block + 1, 1)
    if len(starts) == 0:
        starts = np.arange(0, max(n_hours - block, 0) + 1, 1)
    n_blocks = int(np.ceil(n_hours / block))
    out = []
    for _ in range(n_boot):
        pick = rng.choice(starts, size=n_blocks, replace=True)
        out.append(np.concatenate([np.arange(s, s + block) for s in pick])[:n_hours])
    return out


def ci(vals, lo=2.5, hi=97.5):
    return [float(np.percentile(vals, lo)), float(np.percentile(vals, hi))]


def load_perhour(path):
    z = np.load(path, allow_pickle=True)
    return {k: z[k] for k in z.files}


def hourly_se_n(acc, endpoint):
    """把 (hour, level, stratum, metric) 逐层池化成 (小时,) 的 SE 和 计数。"""
    a = acc[:, :, STRATUM_ALL, :]
    if endpoint == "pool":
        a = a[:, :N_MAIN_LEVELS, :]
    elif endpoint == "10m":
        a = a[:, :1, :]
    else:
        raise ValueError(endpoint)
    return a[..., SE_IDX].sum(axis=1), a[..., N_IDX].sum(axis=1)


def rmse_from(se, n, idx=None):
    if idx is None:
        return float(np.sqrt(se.sum() / n.sum()))
    return float(np.sqrt(se[idx].sum() / n[idx].sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase8_dir", default="results/phase8_10m")
    ap.add_argument("--main_perhour", default=None,
                    help="逗号分隔的 4 个主臂 perhour 路径;默认按本仓库约定找")
    ap.add_argument("--y0_ref", default="results/phase4_y0fix/p4_27to1_reg_perhour.npz",
                    help="修正后 10 m y0 的 perhour(acc_y0 fixed)")
    ap.add_argument("--block", type=int, default=24)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_json", default="results/phase8_10m/phase8_10m_metrics.json")
    ap.add_argument("--out_md", default=None)
    ap.add_argument("--arms", default=None,
                    help="逗号分隔的 10m-only tag;默认找 phase8_dir 下所有 p8_*_10monly_s*")
    ap.add_argument("--exclude_seeds", default="",
                    help="逗号分隔的 seed 编号;从新臂与主臂同时剔除(敏感性分析,如剔掉"
                         "训练中断的 s1 只留 3 个有效 seed)。默认空=用全部")
    args = ap.parse_args()

    # ---- 找新臂 -----------------------------------------------------------
    d = args.phase8_dir
    if args.arms:
        tags = args.arms.split(",")
    else:
        tags = sorted(f[:-len("_perhour.npz")] for f in os.listdir(d)
                      if f.endswith("_perhour.npz") and "_10monly_s" in f)
    if not tags:
        raise SystemExit("没有找到 phase8 perhour npz:" + d)
    new = []
    for t in tags:
        p = os.path.join(d, t + "_perhour.npz")
        z = load_perhour(p)
        # tag 的 _sN 是 seed 序号(1..4),对应的 train.seed 排队为 78268+N
        seed = 78268 + int(t.rsplit("_s", 1)[1])
        new.append({"tag": t, "seed": seed, "path": p, "acc": z["acc_agl"],
                    "y0": z.get("acc_y0")})
    new.sort(key=lambda r: r["seed"])

    # ---- 主臂(已有)--------------------------------------------------------
    if args.main_perhour:
        mp = args.main_perhour.split(",")
    else:
        mp = ["results/phase4_y0fix/p4_27to1_reg_perhour.npz",
              "results/phase6/p4_27to1_reg_s2_perhour.npz",
              "results/phase4/p4_27to1_reg_s3_perhour.npz",
              "results/phase4/p4_27to1_reg_s4_perhour.npz"]
    main = []
    for i, p in enumerate(mp):
        z = load_perhour(p)
        main.append({"tag": os.path.basename(p)[:-len("_perhour.npz")],
                     "seed": [78269, 78270, 78271, 78272][i],
                     "path": p, "acc": z["acc_agl"], "y0": z.get("acc_y0")})

    # ---- 可选:按 seed 同时剔除(如只留 3 个有效完成 seed) -----------------
    excluded = sorted(int(x) for x in args.exclude_seeds.split(",") if x.strip())
    if excluded:
        new = [a for a in new if a["seed"] not in excluded]
        main = [a for a in main if a["seed"] not in excluded]
        if not new or not main:
            raise SystemExit("exclude_seeds 之后臂为空:" + str(excluded))

    # ---- y0 修正口径:统一参考副本 -----------------------------------------
    yref = load_perhour(args.y0_ref)
    y0 = yref["acc_y0"]
    ref_hours = [str(h) for h in yref["hours"]] if "hours" in yref else None
    # hours 一致性(所有文件都有 hours 时强制)
    for a in new + main:
        zz = load_perhour(a["path"])
        if "hours" in zz and ref_hours is not None:
            h = [str(x) for x in zz["hours"]]
            if h != ref_hours:
                raise SystemExit("hours 不一致:" + a["path"])
    # 新臂自己的 acc_y0 必须就是修正后的 y0(84 已用 split_denorm_y0)
    for a in new:
        if a["y0"] is None:
            raise SystemExit("新臂 npz 缺 acc_y0: " + a["path"])
        if a["y0"].shape != y0.shape:
            raise SystemExit("acc_y0 shape 不一致: " + a["path"])
        rel = float(np.nanmax(np.abs(a["y0"] - y0)) / max(1e-12, np.nanmax(np.abs(y0))))
        if rel > 1e-9:
            raise SystemExit("新臂 acc_y0 不是修正口径(相对差 %.3g): %s" % (rel, a["path"]))

    hours = y0.shape[0]
    y0_end = {e: hourly_se_n(y0, e) for e in ("pool", "10m")}

    # ---- 逐臂逐 seed 的点估计 ---------------------------------------------
    def stats_for(acc, idx=None):
        out = {}
        for e in ("pool", "10m"):
            se, n = hourly_se_n(acc, e)
            r = rmse_from(se, n, idx)
            y = rmse_from(*y0_end[e], idx)
            out[e] = {"rmse": r, "y0": y, "gain_pct": (1.0 - r / y) * 100.0,
                      "se": float(se[idx].sum() if idx is not None else se.sum()),
                      "n": float(n[idx].sum() if idx is not None else n.sum())}
        return out

    # ---- 一次生成共享的 bootstrap 小时索引 ---------------------------------
    boots = block_indices(hours, args.block, args.n_boot, args.seed)
    # 预存每 seed / endpoint 的 (se,n) 数组以便快速重算
    for a in new + main:
        a["hse"] = {e: hourly_se_n(a["acc"], e) for e in ("pool", "10m")}

    def boot_rmse(a, e):
        se, n = a["hse"][e]
        return np.array([np.sqrt(se[i].sum() / n[i].sum()) for i in boots])

    y0_boot = {e: np.array([np.sqrt(y0_end[e][0][i].sum() / y0_end[e][1][i].sum())
                            for i in boots]) for e in ("pool", "10m")}
    for a in new + main:
        a["boot"] = {e: boot_rmse(a, e) for e in ("pool", "10m")}

    def summarize(arms, label):
        rows = []
        for a in arms:
            st = stats_for(a["acc"])
            rec = {"tag": a["tag"], "seed": a["seed"], "perhour": a["path"]}
            for e in ("pool", "10m"):
                rec[e] = {
                    "rmse": st[e]["rmse"], "y0": st[e]["y0"], "gain_pct": st[e]["gain_pct"],
                    "rmse_ci": ci(a["boot"][e]),
                    "gain_ci": ci((1 - a["boot"][e] / y0_boot[e]) * 100),
                    "n": st[e]["n"],
                }
            rows.append(rec)
        agg = {"label": label, "n_seeds": len(arms), "seeds": rows}
        for e in ("pool", "10m"):
            rmse_seed = np.array([r[e]["rmse"] for r in rows])
            rmse_boot = np.mean([a["boot"][e] for a in arms], axis=0)
            g_boot = (1 - rmse_boot / y0_boot[e]) * 100
            y = rows[0][e]["y0"]
            agg[e] = {
                "rmse_seed_mean": float(rmse_seed.mean()),
                "rmse_seed_range": [float(rmse_seed.min()), float(rmse_seed.max())],
                "rmse_seed_sd": float(rmse_seed.std(ddof=1)) if len(rows) > 1 else None,
                "y0": y,
                "gain_pct_from_seed_mean": float((1 - rmse_seed.mean() / y) * 100),
                "rmse_boot_mean_ci": ci(rmse_boot),
                "gain_boot_mean_ci": ci(g_boot),
            }
        return agg

    new_agg = summarize(new, "27to1_10m_only")
    main_agg = summarize(main, "27to1_main(72ch)")

    # ---- 配对比较(同 seed 编号配对、同 bootstrap 小时索引)-----------------
    pairs = sorted(set(a["seed"] for a in new) & set(a["seed"] for a in main))
    new_by = {a["seed"]: a for a in new}
    main_by = {a["seed"]: a for a in main}
    comp = {"n_seed_pairs": len(pairs), "seed_pairs": pairs}
    for e in ("pool", "10m"):
        per = []
        for s in pairs:
            a, m = new_by[s], main_by[s]
            per.append({"seed": s,
                        "rmse_new": stats_for(a["acc"])[e]["rmse"],
                        "rmse_main": stats_for(m["acc"])[e]["rmse"],
                        "delta_rmse": stats_for(a["acc"])[e]["rmse"] - stats_for(m["acc"])[e]["rmse"]})
        d_boot = np.mean([new_by[s]["boot"][e] - main_by[s]["boot"][e] for s in pairs], axis=0)
        gd_boot = np.mean([(1 - new_by[s]["boot"][e] / y0_boot[e]) -
                           (1 - main_by[s]["boot"][e] / y0_boot[e]) for s in pairs], axis=0) * 100
        comp[e] = {"delta_rmse": float(np.mean([x["delta_rmse"] for x in per])),
                   "delta_rmse_ci": ci(d_boot),
                   "per_seed": per,
                   "gain_diff_pp": float(np.mean(gd_boot)),
                   "gain_diff_boot_ci": ci(gd_boot)}

    # ---- 逐层剖面(描述性)--------------------------------------------------
    lv = {}
    for e in range(len(AGL)):
        def lv_rmse(a):
            se = a["acc"][:, e, STRATUM_ALL, SE_IDX].sum()
            n = a["acc"][:, e, STRATUM_ALL, N_IDX].sum()
            return float(np.sqrt(se / n))
        yse = y0[:, e, STRATUM_ALL, SE_IDX].sum()
        yn = y0[:, e, STRATUM_ALL, N_IDX].sum()
        y = float(np.sqrt(yse / yn))
        row = {"agl": AGL[e], "y0": y}
        for lab, arms in (("10m_only", new), ("main", main)):
            r = float(np.mean([lv_rmse(a) for a in arms]))
            row[lab] = {"rmse_seed_mean": r, "gain_pct": (1 - r / y) * 100}
        lv[e] = row

    # ---- 预注册判据(机械执行) ----------------------------------------------
    g10 = new_agg["10m"]["gain_boot_mean_ci"]
    d10 = comp["10m"]["delta_rmse_ci"]
    dpool = comp["pool"]["delta_rmse_ci"]
    verdict = {
        "P1_gain10_vs_y0":
            "gain>0 可分辨" if g10[0] > 0 else
            ("明确更差" if g10[1] < 0 else "分辨不出"),
        "P2_delta10_vs_main":
            "10m-only 显著优于 main" if d10[1] < 0 else
            ("main 显著优于 10m-only" if d10[0] > 0 else "分辨不出"),
        "P3_deltapool_vs_main":
            "显著损害池化主指标" if dpool[0] > 0 else "池化主指标上分辨不出差异",
        "P1_ci": g10, "P2_ci": d10, "P3_ci": dpool,
    }

    out = {
        "meta": {
            "script": os.path.abspath(__file__),
            "prereg": "docs/阶段报告/阶段8_单层10m路线.md",
            "n_hours": int(hours),
            "block_hours": args.block, "n_boot": args.n_boot, "bootstrap_seed": args.seed,
            "levels_agl": AGL, "main_levels": "0..8 (10-500 m)",
            "stratum_all_index": STRATUM_ALL,
            "y0_ref_fixed": args.y0_ref,
            "new_arms": [a["tag"] for a in new],
            "main_arms": [a["tag"] for a in main],
            "excluded_seeds": excluded,
            "metric_formula": "RMSE=sqrt(sum(acc[...,1])/sum(acc[...,0])); 10m=level0;"
                              " pool=levels0..8; gain=1-RMSE/RMSE_y0",
        },
        "arms": {"27to1_10m_only": new_agg, "27to1_main": main_agg},
        "comparison": comp,
        "per_level": lv,
        "verdict": verdict,
    }
    if args.out_json:
        os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print("[json]", args.out_json)

    # ---- 控制台 Markdown ---------------------------------------------------
    md = []
    md.append("### 逐 seed\n")
    md.append("| 臂 | seed | 池化 RMSE | 池化 y0 | 池化增益 | 10 m RMSE | 10 m y0 | 10 m 增益 |")
    md.append("|---|---|---|---|---|---|---|---|")
    for lab, agg in (("27→1 10m-only", new_agg), ("27→1 main", main_agg)):
        for r in agg["seeds"]:
            md.append("| {} | {} | {:.4f} | {:.4f} | {:+.1f}% | {:.4f} | {:.4f} | {:+.1f}% |".format(
                lab, r["seed"], r["pool"]["rmse"], r["pool"]["y0"], r["pool"]["gain_pct"],
                r["10m"]["rmse"], r["10m"]["y0"], r["10m"]["gain_pct"]))
    md.append("\n### seed 平均 + 24 h 块 bootstrap CI\n")
    for lab, agg in (("27→1 10m-only", new_agg), ("27→1 main", main_agg)):
        for e, nm in (("pool", "池化"), ("10m", "10 m")):
            a = agg[e]
            md.append("- {} {}: RMSE {:.4f} CI[{:.4f},{:.4f}], gain {:+.1f}% CI[{:+.1f},{:+.1f}], "
                      "seed range RMSE [{:.4f},{:.4f}] ({})".format(
                          lab, nm, a["rmse_seed_mean"], a["rmse_boot_mean_ci"][0],
                          a["rmse_boot_mean_ci"][1], a["gain_pct_from_seed_mean"],
                          a["gain_boot_mean_ci"][0], a["gain_boot_mean_ci"][1],
                          a["rmse_seed_range"][0], a["rmse_seed_range"][1], agg["n_seeds"]))
    md.append("\n### 与 main 的配对差(负 = 10m-only 更小)\n")
    for e, nm in (("pool", "池化"), ("10m", "10 m")):
        c = comp[e]
        md.append("- {}: ΔRMSE {:.4f} CI[{:.4f},{:.4f}]; Δgain {:+.1f} pp CI[{:+.1f},{:+.1f}]".format(
            nm, c["delta_rmse"], c["delta_rmse_ci"][0], c["delta_rmse_ci"][1],
            c["gain_diff_pp"], c["gain_diff_boot_ci"][0], c["gain_diff_boot_ci"][1]))
    md.append("\n### 判据\n")
    for k in ("P1_gain10_vs_y0", "P2_delta10_vs_main", "P3_deltapool_vs_main"):
        md.append("- **{}**: {}".format(k, verdict[k]))
    md.append("\n### 逐层(seed 平均 RMSE / 增益,描述性)\n")
    md.append("| AGL | y0 | 10m-only RMSE | 10m-only gain | main RMSE | main gain |")
    md.append("|---|---|---|---|---|---|")
    for e in range(len(AGL)):
        r = lv[e]
        md.append("| {} | {:.4f} | {:.4f} | {:+.1f}% | {:.4f} | {:+.1f}% |".format(
            r["agl"], r["y0"], r["10m_only"]["rmse_seed_mean"], r["10m_only"]["gain_pct"],
            r["main"]["rmse_seed_mean"], r["main"]["gain_pct"]))
    text = "\n".join(md)
    print(text)
    if args.out_md:
        with open(args.out_md, "w", encoding="utf-8") as f:
            f.write(text + "\n")
        print("[md]", args.out_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
