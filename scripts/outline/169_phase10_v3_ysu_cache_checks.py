#!/usr/bin/env python3
"""V3-C1: YSU cache availability / coszen-source checks (read-only, sampled)."""
import argparse, hashlib, json, os
import numpy as np
import pandas as pd

SELECT = ["2020-07-04 00:00:00", "2020-07-04 12:00:00", "2020-07-06 00:00:00",
          "2020-07-11 00:00:00", "2020-07-18 00:00:00", "2020-07-25 00:00:00",
          "2020-07-29 00:00:00", "2020-07-30 00:00:00", "2020-07-31 12:00:00"]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def arr_equal(a, b):
    return bool(np.array_equal(np.asarray(a), np.asarray(b)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coarse-dir", required=True)
    ap.add_argument("--fine-dir", required=True)
    ap.add_argument("--xfer-normalize", required=True)
    ap.add_argument("--fold-normalize", required=True)
    ap.add_argument("--xfer-split", required=True)
    ap.add_argument("--folds-root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    checks = {}
    union = set()
    for i in range(1, 5):
        s = json.load(open(f"{a.folds_root}/fold{i}/static/split.json"))
        union |= {x.replace("T", " ") for x in s["hours"]["test"]}
    sts = sorted(union)
    names = [s.replace(" ", "T")[:10] + "T" + s[11:13] + "0000" for s in sts]
    # filenames use YYYYMMDDTHHMMSS
    names = [x[:15] + x[15:].replace(":", "")[:4].replace(":", "") if False else x for x in names]
    def z(x):
        return x.replace("-", "").replace(" ", "T").replace(":00:00", "0000").replace(":00", "00")
    names = [z(s) for s in sts]
    miss = {"c_ysu": 0, "c_myj": 0, "f_ysu": 0, "f_myj": 0}
    for n in names:
        for k, pref in (("c_ysu", "c_ysu_"), ("c_myj", "c_myj_"), ("f_ysu", "f_ysu_"), ("f_myj", "f_myj_")):
            d = a.fine_dir if k.startswith("f_") else a.coarse_dir
            if not os.path.exists(os.path.join(d, pref + n + ".npz")):
                miss[k] += 1
    checks["all_hourly_caches_for_672"] = not any(miss.values())
    checks["cache_missing"] = int(sum(miss.values()))
    ck = []
    for t in SELECT:
        n = z(t)
        ca = np.load(os.path.join(a.coarse_dir, "c_myj_" + n + ".npz"))
        cb = np.load(os.path.join(a.coarse_dir, "c_ysu_" + n + ".npz"))
        ck.append(dict(utc=t, n_keys_myj=len(ca.files), n_keys_ysu=len(cb.files),
                       only_myj="c_coszen_wrf" if "c_coszen_wrf" in ca.files and "c_coszen_wrf" not in cb.files else "",
                       coszen_present=("c_coszen" in ca.files and "c_coszen" in cb.files),
                       coszen_equal=arr_equal(ca["c_coszen"], cb["c_coszen"]) if "c_coszen" in cb.files else False,
                       coszen_min=float(np.min(cb["c_coszen"])) if "c_coszen" in cb.files else None,
                       coszen_max=float(np.max(cb["c_coszen"])) if "c_coszen" in cb.files else None,
                       c_u_shape_ysu=str(cb["c_u"].shape),
                       c_v_shape_ysu=str(cb["c_v"].shape)))
    pd.DataFrame(ck).to_csv(os.path.join(a.out, "v3_ysu_cache_samples.csv"), index=False)
    checks["coszen_equal_all_samples"] = bool(all(r["coszen_equal"] for r in ck))
    checks["coszen_present_all_samples"] = bool(all(r["coszen_present"] for r in ck))

    nr = json.load(open(a.xfer_normalize)); nf = json.load(open(a.fold_normalize))
    eq_myj_ysu = {}
    for sec in ("fine", "coarse"):
        d = nr[sec]
        eq_myj_ysu[sec] = all(np.array_equal(np.asarray(d["myj"][k]), np.asarray(d["ysu"][k])) for k in d["myj"])
    checks["old_norm_ysu_equals_myj_arrays"] = bool(all(eq_myj_ysu.values()))
    checks["old_norm_differs_from_fold_norm"] = sha(a.xfer_normalize) != sha(a.fold_normalize)
    old = json.load(open(a.xfer_split))
    ot = {x.replace("T", " ") for x in old["hours"]["test"]}
    checks["old_ysu_test144_overlap_with_union672"] = len(ot & union)
    checks["old_ysu_test144_subset_of_union"] = ot <= union
    checks["old_ysu_test_is_0716_0731"] = (min(ot) == "2020-07-16 00:00:00" and max(ot) == "2020-07-31 23:00:00")
    checks["old_ysu_split_count_test"] = len(ot)
    json.dump(checks, open(os.path.join(a.out, "v3_ysu_cache_checks.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps(checks, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
