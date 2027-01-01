#!/usr/bin/env python3
"""Round-37 pre-training smoke: exact first fold-1 train batch, fresh model.

Separate process, one forward/backward, no optimizer construction/step, no
weights saved, no test-split access.  Uses the frozen round-37 fold-1 config.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dl_config.config_loader import load_config  # noqa: E402
from src.dl_data.dataloader import make_dataloaders_and_samplers  # noqa: E402
from src.dl_model.model_maker import make_model  # noqa: E402
from src.dl_train.v2_shear_loss import V2ShearAuxLoss  # noqa: E402
from src.utils.random_seed_helper import set_seeds  # noqa: E402

EXPERIMENT = "ExperimentSchrodingerBridgeWindCanvas"
CFG = (ROOT / "configs" / "深圳" / "phase10_v2_shear_run" / "phase4" /
       "config_wind_canvas_p4_v2shear27to1_fold1.yml")


def _param_digest(net):
    h = hashlib.sha256()
    for p in net.parameters():
        h.update(np.ascontiguousarray(p.detach().cpu().numpy()).tobytes())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available; run not attempted")
    torch.cuda.set_device(args.device)
    cfg = load_config(EXPERIMENT, str(CFG))
    assert cfg.data.return_agl_tables is True
    assert cfg.train.loss.v2_shear_weight == 0.05
    assert cfg.train.use_amp is False and cfg.train.seed == 78269
    cfg.loader.num_workers = 0

    loaders, _ = make_dataloaders_and_samplers(
        root_dir=args.data_root, loader_config=cfg.loader,
        dataset_config=cfg.data, world_size=None, rank=None,
        train_valid_test_kinds=["train"],
    )
    loader = loaders["train"]
    ds = loader.dataset
    set_seeds(cfg.train.seed)

    t_load0 = time.perf_counter()
    batch = next(iter(loader))
    t_load = time.perf_counter() - t_load0
    batch = {k: torch.from_numpy(v) if isinstance(v, np.ndarray) else v
             for k, v in batch.items()}
    y0 = batch["y0"].to(args.device)
    y1 = batch["y"].to(args.device)
    x = batch["x"].to(args.device)
    gamma = torch.ones(y0.shape[0], device=args.device, dtype=torch.float32)

    set_seeds(cfg.train.seed)
    net = make_model(cfg.model).to(args.device)
    aux = V2ShearAuxLoss.from_dataset(ds, weight=cfg.train.loss.v2_shear_weight).to(args.device)
    before = _param_digest(net)

    torch.cuda.reset_peak_memory_stats(args.device)
    t0 = time.perf_counter()
    pred = net(yt=y0, y_cond=x, gamma=gamma)
    base = F.l1_loss(pred, y1 - y0)
    aux_loss = aux(pred=pred, y0=y0, y1=y1, batch=batch)
    t_forward = time.perf_counter() - t0
    loss = base.float() + aux_loss
    t1 = time.perf_counter()
    loss.backward()
    t_backward = time.perf_counter() - t1
    after = _param_digest(net)

    grads = [p.grad for p in net.parameters() if p.grad is not None]
    gnorm = math.sqrt(sum(float((g.double() ** 2).sum()) for g in grads))
    n_nonzero = sum(int((g != 0).sum()) for g in grads)
    pk = args.device if args.device.startswith("cuda") else 0
    out = {
        "config": str(CFG.relative_to(ROOT)),
        "device": args.device,
        "cuda_device_name": torch.cuda.get_device_name(pk),
        "fold": 1,
        "batch_size": int(y0.shape[0]),
        "batch_keys": sorted(batch.keys()),
        "v2_shear_uv_valid_true": int(batch["v2_shear_uv_valid"].sum()),
        "v2_shear_uv_valid_numel": int(batch["v2_shear_uv_valid"].numel()),
        "use_amp": bool(cfg.train.use_amp),
        "shear_weight": float(cfg.train.loss.v2_shear_weight),
        "base_l1": float(base.detach()),
        "aux_loss": float(aux_loss),
        "aux_dtype": str(aux_loss.dtype),
        "total_loss": float(loss),
        "loss_dtype": str(loss.dtype),
        "loss_requires_grad": bool(loss.requires_grad),
        "n_parameters": int(sum(p.numel() for p in net.parameters())),
        "n_grad_tensors": len(grads),
        "n_nonzero_grad_elements": int(n_nonzero),
        "grad_norm_total": float(gnorm),
        "all_params_unchanged": bool(before == after),
        "parameter_sha256_before": before,
        "parameter_sha256_after": after,
        "optimizer_step_taken": False,
        "no_model_saved": True,
        "max_memory_allocated_gib": float(torch.cuda.max_memory_allocated(pk) / 1024 ** 3),
        "max_memory_reserved_gib": float(torch.cuda.max_memory_reserved(pk) / 1024 ** 3),
        "batch_load_seconds": float(t_load),
        "forward_seconds": float(t_forward),
        "backward_seconds": float(t_backward),
        "total_seconds": float(t_load + t_forward + t_backward),
        "no_test_split": True,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(json.dumps(out, ensure_ascii=False, indent=2))
    if not out["all_params_unchanged"]:
        raise SystemExit("params changed although no optimizer.step was called")
    if out["n_nonzero_grad_elements"] == 0:
        raise SystemExit("no nonzero gradients")
    if out["aux_dtype"] != "torch.float32" or not math.isfinite(out["total_loss"]):
        raise SystemExit("aux dtype or loss check failed")
    if out["total_seconds"] > 300.0:
        raise SystemExit("smoke exceeded 300 s")


if __name__ == "__main__":
    main()
