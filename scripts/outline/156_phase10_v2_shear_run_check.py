"""Round 37 preflight: four fold loaders with the two frozen config deltas.

This script reads training/validation data only.  It never scores the test set.
"""
import argparse
import csv
import hashlib
import importlib
import json
from datetime import datetime
from pathlib import Path
import sys

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
CFG_ROOT = ROOT / "configs/深圳/phase10_v2_shear_run"
BASE_ROOT = ROOT / "configs/深圳/phase10_round2"
D1 = ROOT / "results/phase10/round2_20261230T095638Z/d1"
TAG_PREFIX = "p4_v2shear27to1_fold"


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(str(message))


def read_hashes():
    with (D1 / "fold_file_hashes.csv").open() as f:
        return {(int(r["fold"]), r["name"]): r["sha256"] for r in csv.DictReader(f)}


def check_config(fold):
    base = BASE_ROOT / f"fold{fold}" / f"config_wind_canvas_p4_27to1_reg_p10r2_fold{fold}.yml"
    new = CFG_ROOT / "phase4" / f"config_wind_canvas_{TAG_PREFIX}{fold}.yml"
    a, b = yaml.safe_load(base.read_text()), yaml.safe_load(new.read_text())
    require(b["data"].pop("return_agl_tables") is True, "return_agl_tables not true")
    require(b["train"]["loss"].pop("v2_shear_weight") == 0.05, "v2_shear_weight not 0.05")
    require(a == b, f"frozen config {fold} has an unintended difference")
    return new, base


def check_finite_npz(fold, ds, kind):
    """Raw, uncropped fine/coarse fields used by the wind+10m shear term.

    The loader computes its validity mask before nan_to_num; this pass confirms
    that no masked source value exists to be hidden by that fill.
    """
    from datetime import datetime as _dt
    stamps = [datetime.fromisoformat(t).strftime("%Y%m%dT%H%M%S") for t in
              json.loads((D1 / "folds" / f"fold{fold}" / "split.json").read_text())["hours"][kind]]
    require([Path(p).name for p in ds.ps] == [f"f_myj_{s}.npz" for s in stamps],
            f"unexpected order: fold{fold} {kind}")
    n = 0
    for s in stamps:
        with np.load(ds.ps[stamps.index(s)], allow_pickle=False) as z:
            for key in ("f_u", "f_v", "f_u10", "f_v10"):
                require(np.isfinite(z[key]).all(), (fold, kind, s, key))
        cp = Path(ds.c.coarse_dir) / f"c_myj_{s}.npz"
        with np.load(cp, allow_pickle=False) as c:
            for key in ("c_u", "c_v"):
                require(np.isfinite(c[key]).all(), (fold, kind, s, key))
        n += 1
    return n


def check(fold, ev):
    cfg_path, base = check_config(fold)
    config = ev.load_dataset_config(str(cfg_path))
    require(config.data.return_agl_tables is True, "return_agl_tables not active")
    require(config.train.loss.v2_shear_weight == 0.05, "v2_shear_weight not active")
    require(config.train.use_amp is False and config.train.seed == 78269, "frozen train scalar")
    require(config.train.epochs == 150 and config.train.early_stopping_patience == 40,
            "frozen early stop")
    require(config.loader.batch_size == 2, "batch size")
    require(config.data.return_agl_tables and len(config.data.input_groups) == 5, "input groups")
    hh = read_hashes()
    static = Path(config.data.statics_dir)
    for name in ("split.json", "normalize_config.json"):
        require(sha(static / name) == hh[(fold, name)], (fold, name, "hash mismatch"))
    require(sha(static / "statics.npz") ==
            json.loads((D1.parent / "manifest.json").read_text())["frozen_input_hashes"]["statics_npz_sha256"],
            (fold, "statics hash mismatch"))
    require(not Path(f"data/DL_result/ExperimentSchrodingerBridgeWindCanvas/config_wind_canvas_{TAG_PREFIX}{fold}").exists(),
            "existing round-37 output would imply resume")
    from src.dl_data.dataloader import make_dataloaders_and_samplers
    loaders, _ = make_dataloaders_and_samplers(
        root_dir=str(ROOT), loader_config=config.loader, dataset_config=config.data,
        world_size=None, rank=None, train_valid_test_kinds=["train", "valid"])
    loaders["test"] = ev.build_loader(config, "test")
    split = json.loads((static / "split.json").read_text())
    out = {"fold": fold, "config_sha256": sha(cfg_path), "config": str(cfg_path.relative_to(ROOT)),
           "split_sha256": sha(static/"split.json"),
           "normalize_sha256": sha(static/"normalize_config.json"), "counts": {}, "scanned": {}}
    for kind in ("train", "valid", "test"):
        ds = loaders[kind].dataset
        out["counts"][kind] = len(ds)
        require(len(ds) == split["counts"][kind], (fold, kind, "split count"))
        require(ds.agl_tables is not None, "AGL tables absent")
    for kind in ("train", "valid"):
        ds = loaders[kind].dataset
        out["scanned"][kind] = check_finite_npz(fold, ds, kind)
        for key in ("idx_m", "w_m", "idx_i", "w_i"):
            tab = ds.agl_tables[key]
            require(torch.isfinite(tab).all().item(), (fold, kind, key, "nonfinite AGL table"))
            if key.startswith("idx"):
                require(((tab >= -2) & (tab <= len(ds.L) - 2)).all().item(),
                        (fold, key, "illegal index"))
            else:
                require(((tab >= 0) & (tab <= 1)).all().item(), (fold, key, "bad weight"))
        # deterministic same-crop check: reproduce the two randint draws and compare
        torch.manual_seed(1000 + fold)
        top = torch.randint(99 - 96 + 1, (1,)).item()
        left = torch.randint(120 - 112 + 1, (1,)).item()
        # replay the same seed: the two draws above were only a peek and must
        # not advance the state used by the dataset's own RandomCrop2D calls.
        torch.manual_seed(1000 + fold)
        s = ds[0]
        require(tuple(s["x"].shape) == (95, 96, 112) and tuple(s["y"].shape) == (72, 96, 112),
                (fold, kind, "crop shape"))
        require(s["v2_shear_uv_valid"].all().item(), (fold, kind, "pre-fill mask not all true"))
        for key in ("idx_m", "w_m", "idx_i", "w_i"):
            require(torch.equal(s["agl_" + key], ds.agl_tables[key][:, top:top+96, left:left+112]),
                    (fold, kind, key, "AGL crop mismatch"))
        out.setdefault("crop_first", {})[kind] = [top, left]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    ev = importlib.import_module("84_ensemble_eval")
    require(not args.out.exists(), "refusing to overwrite preflight output")
    out = [check(f, ev) for f in range(1, 5)]
    args.out.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print("round37 preflight passed: four fold configs, split hashes, order, AGL tables, crop")


if __name__ == "__main__":
    main()
