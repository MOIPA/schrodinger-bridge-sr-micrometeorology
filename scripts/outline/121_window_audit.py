"""Phase 10A: descriptive, paired July audit. Only NumPy and repo files required."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FILES = {
    (9, 78269): "phase3_arch/p3_arch_reg",
    (9, 78270): "phase3_arch/p3_arch_reg_s2",
    (27, 78269): "phase4/p4_27to1_reg",
    (27, 78270): "phase6/p4_27to1_reg_s2",
}
DAYS = [16, 17, 18, 19, 30, 31]
HOURS = [f"2020-07-{d:02d}T{h:02d}:00:00" for d in DAYS for h in range(24)]
BANDS = {"30-500": slice(1, 9), "30-200": slice(1, 7), "300+500": slice(7, 9)}
WINDOWS = {"A": slice(0, 96), "B": slice(96, 144), "AB": slice(0, 144)}
WINDOWS.update({f"07-{d}": slice(i*24, i*24+24) for i, d in enumerate(DAYS)})
BINS = ["weak", "mid", "strong"]


def load(path):
    with np.load(path, allow_pickle=False) as z:
        np.testing.assert_array_equal(z["hours"], HOURS)
        pred, base = (z[k].astype(float) for k in ("acc_agl", "acc_y0"))
    for a in (pred, base):
        if a.shape != (144, 11, 11, 6):
            raise ValueError(f"{path}: unexpected accumulator shape {a.shape}")
        # agl_eval_common: fields 0,1,5 = n, vector SSE, vertical velocity SSE
        data = a[:, 1:9, :, [0, 1, 5]]
        if not np.isfinite(data).all() or (data < 0).any():
            raise ValueError(f"{path}: invalid counts or SSE")
        np.testing.assert_equal(a[:, 1:9, 0, 0], 99 * 120)
        np.testing.assert_array_equal(a[:, 1:9, 0, 0], a[:, 1:9, 5:8, 0].sum(axis=2))
        np.testing.assert_allclose(a[:, 1:9, 0, 1], a[:, 1:9, 5:8, 1].sum(axis=2),
                                   rtol=2e-6, atol=1e-6)
    np.testing.assert_array_equal(pred[:, 1:9, :, 0], base[:, 1:9, :, 0])
    return pred, base


def pool(a, window, band, field):
    data = a[window, band, 0, :]
    return np.sqrt(data[..., field].sum() / data[..., 0].sum())


def decomposition(pred, base, band):
    # Difference in MSE saved (A minus B). Symmetric standardization by
    # d04 speed class, retaining the signs of negative improvements.
    def values(window):
        a, b = (x[window, band, 5:8, :].sum(axis=(0, 1)) for x in (pred, base))
        n = a[:, 0]
        if (n <= 0).any():
            raise ValueError("Missing speed stratum: do not impute a zero effect")
        return n/n.sum(), (b[:, 1]-a[:, 1])/n

    p, d = values(WINDOWS["A"])
    q, e = values(WINDOWS["B"])
    mix = (p-q)*(d+e)/2
    within = (p+q)*(d-e)/2
    np.testing.assert_allclose((mix+within).sum(), p@d-q@e, atol=1e-10)
    return [dict(speed_class=name, share_A=p[i], share_B=q[i], saved_A=d[i],
                 saved_B=e[i], composition=mix[i], within=within[i])
            for i, name in enumerate(BINS)]


def audit():
    metrics, parts, hashes = [], [], {}
    refs = {}
    for (km, seed), prefix in FILES.items():
        path = ROOT / "results" / (prefix + "_perhour.npz")
        hashes[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
        summary_path = ROOT / "results" / (prefix + "_summary.json")
        hashes[str(summary_path.relative_to(ROOT))] = hashlib.sha256(summary_path.read_bytes()).hexdigest()
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        for k, expected in {
                "tag": Path(prefix).name, "scheme": "myj", "mode": "reg", "split": "test",
                "agl_targets": [10, 30, 50, 70, 100, 150, 200, 300, 500, 700, 1000],
                "speed_bins": [3, 7]}.items():
            if summary[k] != expected:
                raise ValueError(f"{summary_path}: incompatible {k}")
        if summary["strata"][0] != "all" or summary["strata"][5:8] != BINS:
            raise ValueError("Stratum order mismatch")
        pred, base = load(path)
        np.testing.assert_allclose(pool(pred, WINDOWS["AB"], slice(0, 9), 1),
                                   summary["main_rmse_vec"], rtol=1e-6)
        np.testing.assert_allclose(base[:, 1:9, 0, [1, 5]],
                                   refs.setdefault(km, base[:, 1:9, 0, [1, 5]]),
                                   rtol=3e-6, atol=1e-6)
        counts = base[:, 1:9, 5:8, 0]
        np.testing.assert_array_equal(counts, refs.setdefault("counts", counts))
        for label, band in BANDS.items():
            key = dict(km=km, seed=seed, agl_m=label)
            saved = {}
            for name, win in WINDOWS.items():
                r, y, w, wy = (pool(x, win, band, f) for f in (1, 5)
                               for x in (pred, base))
                if min(y, wy) <= 0:
                    raise ValueError("Zero baseline error")
                saved[name] = y*y-r*r
                metrics.append(dict(**key, window=name, hours=len(HOURS[win]),
                                    interp_uv=y, model_uv=r, gain_uv_pct=100*(1-r/y),
                                    saved_mse_uv=saved[name], interp_w=wy, model_w=w,
                                    gain_w_pct=100*(1-w/wy)))
            terms = decomposition(pred, base, band)
            np.testing.assert_allclose(sum(t["composition"]+t["within"] for t in terms),
                                       saved["A"]-saved["B"], rtol=1e-5, atol=3e-6)
            parts.extend(dict(**key, **t) for t in terms)
    return metrics, parts, hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new directory")
    out = parser.parse_args().out
    metrics, parts, hashes = audit()
    out.mkdir(parents=True, exist_ok=False)
    for name, rows in (("windows", metrics), ("decomposition", parts)):
        with (out / (name+".csv")).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    meta = dict(numpy=np.__version__, sha256=hashes, hours_utc=HOURS,
                scope="post hoc, MYJ d04, excludes 10 m")
    (out / "inputs.json").write_text(json.dumps(meta, indent=2)+"\n", encoding="utf-8")
    print("km seed UV_gain_A/B_pct W_gain_A/B_pct MSE_saved_A-B composition within")
    for km, seed in FILES:
        def subset(rows):
            return [r for r in rows if (r["km"], r["seed"], r["agl_m"]) ==
                    (km, seed, "30-500")]
        a, b = subset(metrics)[:2]
        mix, within = [sum(t[k] for t in subset(parts)) for k in ("composition", "within")]
        print(km, seed, *(f"{r[k]:.2f}" for k in ("gain_uv_pct", "gain_w_pct")
                          for r in (a, b)), f"{a['saved_mse_uv']-b['saved_mse_uv']:.4f}",
              f"{mix:.4f}", f"{within:.4f}")


if __name__ == "__main__":
    main()
