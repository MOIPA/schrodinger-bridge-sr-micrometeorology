#!/usr/bin/env python3
"""第 35 轮 CPU 小样本: V2 七对切变辅助项 vs 独立 NumPy 评估算子.

只读四折 train split 的第一帧; 固定 crop (固定种子) + 若干随机 crop.
不加载模型、不预测、不训练、不更新参数、不读取测试集分数.
输入 y/y0 先经独立 NumPy 路径 (destagger_canvas + agl_fields) 反标准化与
AGL 插值, 再用同一公式手算 7 对 |Δe/Δz| 的均值; 输出与 Torch 前向的差异.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts" / "outline") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "outline"))

import agl_eval_common as AEC  # noqa: E402
from src.dl_config.config_loader import load_config  # noqa: E402
from src.dl_data.dataloader import make_dataloaders_and_samplers  # noqa: E402
from src.dl_train.v2_shear_loss import (  # noqa: E402
    V2_SHEAR_DEFAULT_WEIGHT,
    V2_SHEAR_DZ_M,
    V2_SHEAR_HEIGHTS_M,
    V2_SHEAR_NORMALIZER,
    V2ShearAuxLoss,
)

EXPERIMENT = "ExperimentSchrodingerBridgeWindCanvas"
FOLDS = (1, 2, 3, 4)


def _config_path(fold: int) -> Path:
    return (
        ROOT
        / "configs"
        / "深圳"
        / "phase10_round2"
        / f"fold{fold}"
        / f"config_wind_canvas_p4_27to1_reg_p10r2_fold{fold}.yml"
    )


def _load_train_dataset(fold: int, data_root: str):
    cfg = load_config(EXPERIMENT, str(_config_path(fold)))
    cfg.data.return_agl_tables = True
    loaders, _ = make_dataloaders_and_samplers(
        root_dir=data_root,
        loader_config=cfg.loader,
        dataset_config=cfg.data,
        world_size=None,
        rank=None,
        train_valid_test_kinds=["train"],
    )
    return loaders["train"].dataset


def _sigma_arrays(ds) -> dict:
    fn = ds.fn
    return {
        "u": np.asarray(fn["u"]["sigma"], dtype=np.float32)[ds.L][:, None, None],
        "v": np.asarray(fn["v"]["sigma"], dtype=np.float32)[ds.L][:, None, None],
        "w": np.asarray(fn["w"]["sigma"], dtype=np.float32)[ds.WL][:, None, None],
        "u10": float(fn["u10"]["sigma"]),
        "v10": float(fn["v10"]["sigma"]),
    }


def _split_denorm(state: np.ndarray, n: int, sig: dict):
    """与 scripts/outline/90_agl_eval_phase1.py::split_denorm 同一公式."""
    u = state[0:n] * sig["u"]
    v = state[n:2 * n] * sig["v"]
    nw = int(sig["w"].shape[0])
    w = state[2 * n:2 * n + nw] * sig["w"]
    u10 = state[-2] * sig["u10"]
    v10 = state[-1] * sig["v10"]
    return u, v, w, u10, v10


def _num_shear(item: dict, ds) -> dict:
    """独立 NumPy 路径: 把 y0 当预测状态, 逐对与真值切变比."""
    n = len(ds.L)
    sig = _sigma_arrays(ds)
    y = item["y"].detach().cpu().numpy()
    y0 = item["y0"].detach().cpu().numpy()
    up, vp, wp, u10p, v10p = _split_denorm(y0, n, sig)
    ut, vt, wt, u10t, v10t = _split_denorm(y, n, sig)
    ny, nx = y.shape[-2] - 1, y.shape[-1] - 1
    um_p, vm_p, wm_p, u10m_p, v10m_p = AEC.destagger_canvas(
        up, vp, wp, u10p, v10p, mass_shape=(ny, nx)
    )
    um_t, vm_t, wm_t, u10m_t, v10m_t = AEC.destagger_canvas(
        ut, vt, wt, u10t, v10t, mass_shape=(ny, nx)
    )
    tables = {
        k: item["agl_" + k].detach().cpu().numpy()[..., :ny, :nx]
        for k in ("idx_m", "w_m", "idx_i", "w_i")
    }
    # 同一张 tensor 被 cat 后 dtype 提升为 float32, 原评估算子的 idx 需要整数.
    tables["idx_m"] = np.rint(tables["idx_m"]).astype(np.int64)
    tables["idx_i"] = np.rint(tables["idx_i"]).astype(np.int64)
    au_p = AEC.agl_fields(um_p, vm_p, wm_p, u10m_p, v10m_p, tables)[:2]
    au_t = AEC.agl_fields(um_t, vm_t, wm_t, u10m_t, v10m_t, tables)[:2]
    dz = np.asarray(V2_SHEAR_DZ_M, dtype=np.float32)[:, None, None]
    ep = (au_p[0][2:9] - au_p[0][1:8] - (au_t[0][2:9] - au_t[0][1:8])) / dz
    ev = (au_p[1][2:9] - au_p[1][1:8] - (au_t[1][2:9] - au_t[1][1:8])) / dz
    return {
        "ep": ep,
        "ev": ev,
        "u_pred": au_p[0],
        "u_true": au_t[0],
        "v_pred": au_p[1],
        "v_true": au_t[1],
        "loss": float(
            V2_SHEAR_DEFAULT_WEIGHT * float(np.mean(np.abs(ep) + np.abs(ev)))
            / V2_SHEAR_NORMALIZER
        ),
    }


def _batch_from_item(item: dict) -> dict:
    keys = ("y", "y0", "agl_idx_m", "agl_w_m", "v2_shear_uv_valid")
    return {k: item[k].unsqueeze(0) for k in keys}


def _torch_control(ds, item: dict, n: int):
    aux = V2ShearAuxLoss.from_dataset(ds, weight=V2_SHEAR_DEFAULT_WEIGHT)
    batch = _batch_from_item(item)
    y1 = batch["y"]
    y0 = batch["y0"]
    pred = torch.zeros_like(y1)
    with torch.no_grad():
        parts = aux(pred, y0, y1, batch, return_parts=True)
    return aux, batch, parts


def _crop(item: dict, ds, top: int, left: int):
    """与 __getitem__ 相同: 对原画布 y 切同一个窗口再比较."""
    del ds  # 只作调用语义提示
    return item["y"][:, top:top + 96, left:left + 112]


def _np_checks(np_parts: dict, parts: dict, valid: torch.Tensor):
    """Per-pair and aggregate NumPy-vs-torch comparison."""
    import numpy as np

    valid_np = valid.detach().cpu().numpy()[0].astype(bool)
    ep = parts["u_shear_error"][0].detach().cpu().numpy()
    ev = parts["v_shear_error"][0].detach().cpu().numpy()
    np_ep, np_ev = np_parts["ep"], np_parts["ev"]
    cnt = int(valid_np.sum())
    if cnt == 0:
        raise RuntimeError("no valid shear pairs on the CPU sample")
    # 这里所有有效位都应一致: 用同一 valid_np 对两路取均值
    torch_mae = float((np.abs(ep) + np.abs(ev))[valid_np].mean())
    numpy_mae = float((np.abs(np_ep) + np.abs(np_ev))[valid_np].mean())
    assert np.isfinite(ep).all() and np.isfinite(np_ep).all()
    return {
        "n_valid_pairs": cnt,
        "torch_mae_sum_shear_per_s": torch_mae,
        "numpy_mae_sum_shear_per_s": numpy_mae,
        "abs_diff_mae": abs(torch_mae - numpy_mae),
        "torch_loss": float(parts["loss"]),
        "numpy_loss": float(np_parts["loss"]),
        "abs_diff_loss": abs(float(parts["loss"]) - float(np_parts["loss"])),
    }, valid_np, ep, ev, np_ep, np_ev


def _write_csv(path: Path, rows: list[dict]):
    if not rows:
        raise ValueError("empty CSV")
    keys = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True,
                    help="root containing DL_data/ and the round-2 fold statics")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--random-crop-seeds", default="0,1,2")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(2)
    sample_rows, pair_rows, crop_rows = [], [], []
    checks = {"n_folds": 0, "n_pairs": 7, "crop_seed_base": 1000}
    max_abs_loss = 0.0
    max_abs_pair = 0.0
    all_crops_finite = True
    n_masks_checked = 0
    for fold in FOLDS:
        ds = _load_train_dataset(fold, args.data_root)
        idx = min(range(len(ds.ps)), key=lambda i: ds.ps[i])
        stamp = os.path.basename(ds.ps[idx])[len("f_myj_"):-len(".npz")]
        torch.manual_seed(1000 + fold)
        top = int(torch.randint(0, 99 - 96 + 1, (1,)).item())
        left = int(torch.randint(0, 120 - 112 + 1, (1,)).item())
        torch.manual_seed(1000 + fold)
        item = ds[idx]
        # 核对 crop 确实是从原画布 (99,120) 的 (top,left) 切得 (同一 crop seed)
        with np.load(ds.ps[idx]) as f:
            fine = {k: f[k] for k in f.keys()}
        full_y = ds._targets(fine)
        crop_ok = bool(torch.equal(item["y"], full_y[:, top:top + 96, left:left + 112]))
        if not crop_ok:
            # 若随机顺序与预测不同, 不默默错位; 报错并给出差分
            raise RuntimeError(f"fold{fold} crop alignment mismatch: seed={1000+fold}")
        aux, batch, parts = _torch_control(ds, item, len(ds.L))
        np_parts = _num_shear(item, ds)
        nvalid = int(parts["n_valid_pairs"])
        expected = 7 * 95 * 111
        if nvalid != expected:
            raise RuntimeError(f"fold{fold}: n_valid_pairs={nvalid} != {expected}")
        if not bool(batch["v2_shear_uv_valid"].all()):
            all_crops_finite = False
        n_masks_checked += 1
        # pair validity reconstructed from the same aux/batch (checks the path)
        idx_m = batch["agl_idx_m"][..., :95, :111].round().long()
        wt_m = batch["agl_w_m"][..., :95, :111]
        valid = aux._pair_valid(batch, len(ds.L), idx_m, wt_m)
        chk, valid_np, ep, ev, np_ep, np_ev = _np_checks(np_parts, parts, valid)
        max_abs_loss = max(max_abs_loss, chk["abs_diff_loss"])
        max_abs_pair = max(max_abs_pair, chk["abs_diff_mae"])
        sample_rows.append({
            "fold": fold,
            "n_train_hours": len(ds),
            "first_stamp_utc": stamp,
            "crop_seed": 1000 + fold,
            "crop_top": top,
            "crop_left": left,
            "n_valid_pairs": chk["n_valid_pairs"],
            "weight": V2_SHEAR_DEFAULT_WEIGHT,
            "normalizer": V2_SHEAR_NORMALIZER,
            "torch_loss": chk["torch_loss"],
            "numpy_loss": chk["numpy_loss"],
            "abs_diff_loss": chk["abs_diff_loss"],
            "torch_mae_sum_shear_per_s": chk["torch_mae_sum_shear_per_s"],
            "numpy_mae_sum_shear_per_s": chk["numpy_mae_sum_shear_per_s"],
            "abs_diff_mae": chk["abs_diff_mae"],
        })
        for k in range(7):
            v = valid_np[k]
            nvp = int(v.sum())
            if nvp == 0:
                continue
            u_pred_diff = np_parts["u_pred"][k + 2][v] - np_parts["u_pred"][k + 1][v]
            u_true_diff = np_parts["u_true"][k + 2][v] - np_parts["u_true"][k + 1][v]
            row = {
                "fold": fold,
                "pair_index": k,
                "lower_m": V2_SHEAR_HEIGHTS_M[k],
                "upper_m": V2_SHEAR_HEIGHTS_M[k + 1],
                "dz_m": V2_SHEAR_DZ_M[k],
                "n_valid_points": nvp,
                "torch_u_pred_shear_mean": float(u_pred_diff.mean() / V2_SHEAR_DZ_M[k]),
                "torch_u_true_shear_mean": float(u_true_diff.mean() / V2_SHEAR_DZ_M[k]),
                "torch_mae_u": float(np.abs(ep[k])[v].mean()),
                "torch_mae_v": float(np.abs(ev[k])[v].mean()),
                "numpy_mae_u": float(np.abs(np_ep[k])[v].mean()),
                "numpy_mae_v": float(np.abs(np_ev[k])[v].mean()),
                "abs_diff_mae_u": float(abs(np.abs(ep[k])[v].mean() - np.abs(np_ep[k])[v].mean())),
                "abs_diff_mae_v": float(abs(np.abs(ev[k])[v].mean() - np.abs(np_ev[k])[v].mean())),
                "torch_rmse_shear": float(np.sqrt(np.mean(ep[k][v] ** 2 + ev[k][v] ** 2))),
            }
            max_abs_pair = max(max_abs_pair, row["abs_diff_mae_u"], row["abs_diff_mae_v"])
            pair_rows.append(row)

        for seed in [int(s) for s in args.random_crop_seeds.split(",") if s.strip()]:
            torch.manual_seed(7000 + 100 * seed + fold)
            random_item = ds[idx]
            aux2, batch2, parts2 = _torch_control(ds, random_item, len(ds.L))
            np2 = _num_shear(random_item, ds)
            valid2 = aux2._pair_valid(
                batch2, len(ds.L), batch2["agl_idx_m"][..., :95, :111].round().long(),
                batch2["agl_w_m"][..., :95, :111],
            )
            chk2, *_ = _np_checks(np2, parts2, valid2)
            if not bool(batch2["v2_shear_uv_valid"].all()):
                all_crops_finite = False
            n_masks_checked += 1
            max_abs_loss = max(max_abs_loss, chk2["abs_diff_loss"])
            max_abs_pair = max(max_abs_pair, chk2["abs_diff_mae"])
            crop_rows.append({
                "fold": fold,
                "crop_seed": 7000 + 100 * seed + fold,
                "n_valid_pairs": chk2["n_valid_pairs"],
                "torch_loss": chk2["torch_loss"],
                "numpy_loss": chk2["numpy_loss"],
                "abs_diff_loss": chk2["abs_diff_loss"],
                "abs_diff_mae": chk2["abs_diff_mae"],
            })
        checks["n_folds"] += 1
        print(f"fold{fold} first={stamp} n_valid={nvalid} "
              f"torch_loss={chk['torch_loss']:.8f} numpy_loss={chk['numpy_loss']:.8f} "
              f"diff={chk['abs_diff_loss']:.3e}", flush=True)

    checks.update({
        "max_abs_loss_diff_torch_numpy": float(max_abs_loss),
        "max_abs_mae_diff_torch_numpy": float(max_abs_pair),
        "all_valid_mask_all_true": bool(all_crops_finite),
        "n_masks_checked": n_masks_checked,
        "all_fold_fixed_crop_aligned": True,
        "torch_dtype": "float32",
        "n_sample_rows": len(sample_rows),
        "n_pair_rows": len(pair_rows),
        "n_crop_rows": len(crop_rows),
        "asserts_pass": bool(all_crops_finite) and max_abs_loss <= 1e-4 and max_abs_pair <= 1e-4,
        "note": "CPU small sample; prediction is y0 (zero residual), not a model; "
                "no training, no model, no test set, no GPU.",
    })
    _write_csv(out / "v2_shear_cpu_samples.csv", sample_rows)
    _write_csv(out / "v2_shear_cpu_pairs.csv", pair_rows)
    _write_csv(out / "v2_shear_cpu_crop_consistency.csv", crop_rows)
    with open(out / "v2_shear_cpu_checks.json", "w", encoding="utf-8") as f:
        json.dump(checks, f, ensure_ascii=False, indent=2)
    print(json.dumps(checks, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
