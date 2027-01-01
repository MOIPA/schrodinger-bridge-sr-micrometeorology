#!/usr/bin/env python3
"""Round-36 control: old/new loader paths share crop, inputs and sample order.

The original path (return_agl_tables=False) and the new path
(return_agl_tables=True) are loaded separately.  With the same random seed the
four shared tensors (x, y, y0, rho) must be identical; the new path only adds
the AGL tables and the pre-fill validity mask.  A short shuffled DataLoader run
checks the same sample order through the batch payloads.  CPU, train split
only, no model, no optimizer, no test split.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dl_config.config_loader import load_config  # noqa: E402
from src.dl_data.dataloader import make_dataloaders_and_samplers  # noqa: E402


EXPERIMENT = "ExperimentSchrodingerBridgeWindCanvas"
FOLDS = (1, 2, 3, 4)
COMMON = ("x", "y", "y0", "rho")
ADDED = ("agl_idx_m", "agl_w_m", "agl_idx_i", "agl_w_i",
         "v2_shear_uv_valid")


def _config_path(fold: int) -> Path:
    return (
        ROOT
        / "configs"
        / "深圳"
        / "phase10_round2"
        / f"fold{fold}"
        / f"config_wind_canvas_p4_27to1_reg_p10r2_fold{fold}.yml"
    )


def _train_loader(fold: int, data_root: str, with_agl: bool, num_workers: int = 0):
    cfg = load_config(EXPERIMENT, str(_config_path(fold)))
    cfg.data.return_agl_tables = bool(with_agl)
    cfg.loader.num_workers = num_workers
    loaders, _ = make_dataloaders_and_samplers(
        root_dir=data_root,
        loader_config=cfg.loader,
        dataset_config=cfg.data,
        world_size=None,
        rank=None,
        train_valid_test_kinds=["train"],
    )
    return loaders["train"]


def _tensor(v):
    return torch.from_numpy(v) if isinstance(v, np.ndarray) else v


def _digest(t: torch.Tensor) -> str:
    a = np.ascontiguousarray(t.detach().cpu().numpy())
    return hashlib.sha256(a.tobytes()).hexdigest()


def _compare_items(ds_old, ds_new, idx: int, seed: int):
    torch.manual_seed(seed)
    old = ds_old[idx]
    torch.manual_seed(seed)
    new = ds_new[idx]
    equal = {k: bool(torch.equal(_tensor(old[k]), _tensor(new[k]))) for k in COMMON}
    return {
        "common_equal": equal,
        "all_common_equal": all(equal.values()),
        "only_in_old": sorted(set(old) - set(new)),
        "only_in_new": sorted(set(new) - set(old)),
        "missing_expected_added": sorted(set(ADDED) - set(new)),
        "n_new_keys": len(new),
        "n_old_keys": len(old),
    }


def _collect_batches(loader, seed: int, n_batches: int):
    torch.manual_seed(seed)
    it = iter(loader)
    out = []
    for _ in range(n_batches):
        b = next(it)
        out.append({k: _tensor(v) for k, v in b.items()})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-batches", type=int, default=3)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(2)
    item_rows = []
    all_items_equal = True
    for fold in FOLDS:
        old_loader = _train_loader(fold, args.data_root, False)
        new_loader = _train_loader(fold, args.data_root, True)
        ds_old, ds_new = old_loader.dataset, new_loader.dataset
        if list(ds_old.ps) != list(ds_new.ps):
            raise RuntimeError(f"fold{fold}: old/new dataset file order differ")
        idx = min(range(len(ds_new.ps)), key=lambda i: ds_new.ps[i])
        for rep in range(2):
            seed = 1000 + fold + 100 * rep
            got = _compare_items(ds_old, ds_new, idx, seed)
            all_items_equal &= got["all_common_equal"]
            got.update({"fold": fold, "repeat": rep, "seed": seed,
                        "same_index": True})
            item_rows.append(got)
        print(f"fold{fold}: common_equal={got['all_common_equal']} "
              f"added={got['only_in_new']}", flush=True)

    # The first shuffled batches: same seed and same generator state (both
    # loaders were built with get_torch_generator()) -> same order and crops.
    old_loader = _train_loader(1, args.data_root, False)
    new_loader = _train_loader(1, args.data_root, True)
    n = args.n_batches
    old_batches = _collect_batches(old_loader, 4242, n)
    new_batches = _collect_batches(new_loader, 4242, n)
    order_rows = []
    all_batches_equal = True
    for i, (a, b) in enumerate(zip(old_batches, new_batches)):
        equal = {k: bool(torch.equal(a[k], b[k])) for k in COMMON}
        all_batches_equal &= all(equal.values())
        order_rows.append({
            "batch": i,
            "all_common_equal": all(equal.values()),
            "x_equal": equal["x"], "y_equal": equal["y"],
            "y0_equal": equal["y0"], "rho_equal": equal["rho"],
            "y_sha256": _digest(a["y"]),
            "y0_sha256": _digest(a["y0"]),
        })
    print(f"first {n} shuffled batches common_equal={all_batches_equal}", flush=True)

    checks = {
        "fold_set": list(FOLDS),
        "n_item_checks": len(item_rows),
        "n_order_batches": n,
        "all_common_tensors_equal": bool(all_items_equal and all_batches_equal),
        "all_item_common_equal": bool(all_items_equal),
        "all_batch_common_equal": bool(all_batches_equal),
        "old_path": "return_agl_tables=False (original loader path)",
        "new_path": "return_agl_tables=True (only adds AGL tables and pre-fill valid mask)",
        "sample_order": "two separately built shuffled train loaders; same seed/global RNG",
        "cpu_only": True,
        "no_model": True,
        "no_test_split": True,
        "notes": "common tensors are x/y/y0/rho; new-only keys are the AGL tables and "
                 "v2_shear_uv_valid; any mismatch fails the check.",
    }
    with open(out / "v2_shear_fix_control_checks.json", "w", encoding="utf-8") as f:
        json.dump(checks, f, ensure_ascii=False, indent=2)
    with open(out / "v2_shear_fix_control_items.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["fold", "repeat", "seed", "same_index",
                                          "all_common_equal", "n_old_keys",
                                          "n_new_keys", "only_in_old", "only_in_new",
                                          "missing_expected_added"])
        w.writeheader()
        for r in item_rows:
            row = {k: r.get(k) for k in w.fieldnames}
            row["only_in_old"] = ";".join(r["only_in_old"])
            row["only_in_new"] = ";".join(r["only_in_new"])
            row["missing_expected_added"] = ";".join(r["missing_expected_added"])
            w.writerow(row)
    with open(out / "v2_shear_fix_control_order.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(order_rows[0].keys()))
        w.writeheader()
        w.writerows(order_rows)
    print(json.dumps(checks, ensure_ascii=False, indent=2))
    if not checks["all_common_tensors_equal"]:
        raise SystemExit("control check failed")


if __name__ == "__main__":
    main()
