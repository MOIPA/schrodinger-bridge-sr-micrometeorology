"""Comparable shear statistics for the 2020-07 phase 10 evaluation windows."""
from pathlib import Path

import numpy as np
import pandas as pd

HEIGHTS = [30, 50, 70, 100, 150, 200, 300, 500]
PAIRS = [f"{a}-{b}" for a, b in zip(HEIGHTS, HEIGHTS[1:])]
TAGS = {9: "p3_arch_reg", 27: "p4_27to1_reg"}
HOURS = [f"2020-07-{day}T{h:02d}:00:00" for day in (16, 17, 18, 19, 30, 31)
         for h in range(24)]


def vector_shear(run, km, seed, b0_dir=None):
    """Return aligned hourly error sums. No scalar substitutes for missing B0."""
    if seed not in (78269, 78270):
        raise ValueError(seed)
    suffix = "" if seed == 78269 else "_s2"
    tag = TAGS[km] + suffix
    path = Path(run) / "B" / ("main" + suffix) / f"{tag}_perhour.npz"
    b2 = pd.read_csv(Path(run) / "b2_shear_hourly.csv")
    index = pd.MultiIndex.from_product([HOURS, PAIRS], names=["utc", "layer_pair"])
    df = b2[b2.km == km].set_index(["utc", "layer_pair"], verify_integrity=True)
    if not df.index.sort_values().equals(index.sort_values()):
        raise ValueError("Unexpected B2 times or layer pairs")
    df = df.reindex(index)[["n", "sse_shear"]].rename(columns={"sse_shear": "B2"})
    np.testing.assert_array_equal(df.n.to_numpy(), 99*120)
    for ref, key in [("model", "acc_sh"), ("B0", "acc_sh_y0")]:
        # B0 does not depend on the seed. Optionally use a verified seed-78269 rerun.
        source = Path(b0_dir) / f"{TAGS[km]}_perhour.npz" if ref == "B0" and b0_dir else path
        with np.load(source, allow_pickle=False) as z:
            if ref == "B0" and not b0_dir and key not in z:
                continue
            np.testing.assert_array_equal(z["hours"], HOURS)
            if ref == "B0" and b0_dir:
                # Verify both B0 and the original primary run, even for seed 78270.
                primary = Path(run) / "B/main" / f"{TAGS[km]}_perhour.npz"
                with np.load(primary, allow_pickle=False) as old:
                    np.testing.assert_array_equal(z["hours"], old["hours"])
                    for name in ("acc_y0", "acc_agl", "acc_sh"):
                        before, after = old[name][:, :, 0, :2], z[name][:, :, 0, :2]
                        np.testing.assert_array_equal(before[..., 0], after[..., 0])
                        np.testing.assert_allclose(before[..., 1], after[..., 1],
                                                   rtol=1e-5, atol=1e-10)
            a = z[key][:, 1:8, 0, :]  # skip 10–30 m
            np.testing.assert_array_equal(a[..., 0].ravel(), df.n)
            df[ref] = a[..., 1].ravel()
    if not np.isfinite(df.values).all() or (df.values < 0).any():
        raise ValueError("Bad shear counts or sums")
    df = df.reset_index()
    df["window"] = np.where(df.utc < "2020-07-20", "A", "B")
    return df
