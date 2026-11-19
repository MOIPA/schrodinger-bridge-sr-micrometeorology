#!/usr/bin/env python3
"""阶段 6c:把"确定性 / SI 集合 / EDM 两步法"放进同一张表(点技巧 + 概率技巧)。

目的只有一个:让 CRPS 与 RMSE 出自**同一个 json 的同一次评估**,杜绝手抄
(CLAUDE.md 数字可追溯红线:摘要数与明细数必须同源)。

用法(仓库根目录):
    python scripts/outline/105_gen_vs_det_table.py \
        --arm "确定性回归:p3_arch_reg" \
        --arm "SI 集合:p2_l1r2_lr2e4_ens16_ens16" \
        --arm "EDM 两步法:p3_arch_edm" \
        --dir results/phase3_arch

每个 arm 给 tag;本脚本按 tag 找:
    {dir}/{tag}_summary.json        -> main_rmse_vec(确定性或集合均值)
    {dir}/{tag}_ensemble.json       -> crps_speed_main / spread / rank
找不到 ensemble 的行标 "—"(即该臂没有概率分数,这正是 6c 要说的事)。
"""
import argparse
import json
import os

AGL = [10, 30, 50, 70, 100, 150, 200, 300, 500, 700, 1000]


def load(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def per_level_rmse(npz_path):
    """从 perhour npz 的 acc 里取逐层池化 RMSE(stratum='all', vec)。"""
    import numpy as np
    if not os.path.exists(npz_path):
        return None
    z = np.load(npz_path, allow_pickle=True)
    key = "acc_agl" if "acc_agl" in z else ("acc" if "acc" in z else None)
    if key is None:
        return None
    acc = z[key]
    agl = list(z["agl"]) if "agl" in z else list(AGL)
    si = 0
    if "strata" in z:
        si = [str(x) for x in z["strata"]].index("all")
    out = []
    for lv in range(acc.shape[-3]):
        se = acc[..., lv, si, 1].sum()
        n = acc[..., lv, si, 0].sum()
        out.append(float(np.sqrt(se / max(n, 1.0))))
    return out, [float(x) for x in agl]


def quartiles(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return None
    pick = lambda q: xs[min(n - 1, max(0, int(round(q * (n - 1)))))]
    return [pick(0.0), pick(0.25), pick(0.5), pick(0.75)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", default=[], help="标签:tag")
    ap.add_argument("--dir", default="results/phase3_arch")
    ap.add_argument("--ref", default="", help="作为 Δ 基准的 tag(默认第一行确定性臂)")
    ap.add_argument("--out", default="", help="额外写一份 markdown")
    a = ap.parse_args()

    rows = []
    for spec in a.arm:
        label, _, tag = spec.partition(":")
        label, tag = label.strip(), tag.strip()
        summ = load(os.path.join(a.dir, tag + "_summary.json"))
        ens = load(os.path.join(a.dir, tag + "_ensemble.json"))

        rmse = None
        if summ:
            rmse = summ.get("main_rmse_vec")
            if rmse is None:
                rmse = summ.get("rmse")
        crps = ens.get("crps_speed_main") if ens else None

        ratios, rank = None, None
        if ens:
            sp = ens.get("spread_vec_per_level") or []
            lv = ens.get("agl_targets") or AGL
            # spread 是"样本标准差",与 RMSE 逐层比较需要逐层 RMSE;ensemble json 不存逐层 RMSE,
            # 故用 summary 的逐层值(若有),否则用整体比值并标注。
            bins = (ens.get("spread_skill") or {}).get("bins") or []
            ratios = [b["spread_mean"] / b["rmse"] for b in bins if b.get("rmse")]
            hist = ens.get("rank_hist_main_pooled")
            if hist:
                n_ens = int(ens.get("n_ensemble") or 1)
                tot = sum(hist)
                rank = sum(i * h for i, h in enumerate(hist)) / max(tot, 1)

        rows.append(dict(label=label, tag=tag, rmse=rmse, crps=crps,
                         ratios=ratios, rank=rank, n_ens=(ens or {}).get("n_ensemble")))

    ref = a.ref or (rows[0]["tag"] if rows else "")
    ref_row = next((r for r in rows if r["tag"] == ref), None)

    lines = ["| 臂 | 类型 | N | 主指标 RMSE (m/s) | Δ vs 基准 | CRPS(风速) | spread/RMSE 四分位 | 平均秩 |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        kind = "确定性" if r["n_ens"] in (None, 1) else "集合"
        d = "—"
        if ref_row and ref_row["rmse"] and r["rmse"]:
            dd = r["rmse"] - ref_row["rmse"]
            d = "—" if r["tag"] == ref else "%+.4f (%+.1f%%)" % (dd, 100 * dd / ref_row["rmse"])
        q = "—"
        if r["ratios"]:
            qq = quartiles(r["ratios"])
            q = "%.2f / %.2f / %.2f / %.2f" % tuple(qq)
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (
            r["label"], kind, r["n_ens"] or 1,
            "%.4f" % r["rmse"] if r["rmse"] else "—", d,
            "%.4f" % r["crps"] if r["crps"] else "—", q,
            "%.2f" % r["rank"] if r["rank"] else "—"))

    out = "\n".join(lines)
    print(out)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write("<!-- 由 scripts/outline/105_gen_vs_det_table.py 生成,勿手改 -->\n")
            f.write(out + "\n")
        print("\n已写:", a.out)


if __name__ == "__main__":
    main()
