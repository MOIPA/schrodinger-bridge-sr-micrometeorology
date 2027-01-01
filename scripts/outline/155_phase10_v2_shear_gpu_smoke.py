#!/usr/bin/env python3
"""Round-36 single GPU forward/backward smoke test (no optimizer step).

Uses the original fold-1 train DataLoader config (return_agl_tables enabled),
its first batch, a freshly initialized model and the round-36 V2 shear
auxiliary.  It checks gradients and memory and verifies that parameters were
not modified.  It never calls optimizer.step(), never saves model weights and
never reads the test split.  The caller enforces a wall-clock limit.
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


def _config_path(fold: int) -> Path:
    return (
        ROOT
        / "configs"
        / "深圳"
        / "phase10_round2"
        / f"fold{fold}"
        / f"config_wind_canvas_p4_27to1_reg_p10r2_fold{fold}.yml"
    )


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
    ap.add_argument("--weight", type=float, default=0.05)
    ap.add_argument("--use-amp", action="store_true")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available; GPU smoke not run")
    torch.cuda.set_device(args.device)
    cfg = load_config(EXPERIMENT, str(_config_path(1)))
    cfg.data.return_agl_tables = True
    cfg.train.loss.v2_shear_weight = float(args.weight)
    cfg.train.use_amp = bool(args.use_amp)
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
    aux = V2ShearAuxLoss.from_dataset(ds, weight=args.weight).to(args.device)
    before = _param_digest(net)

    torch.cuda.reset_peak_memory_stats(args.device)
    t0 = time.perf_counter()
    with torch.autocast(device_type="cuda", dtype=torch.float16,
                        enabled=bool(args.use_amp)):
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
    n_grad_el = sum(g.numel() for g in grads)
    pk = args.device if args.device.startswith("cuda") else 0
    mem_alloc = torch.cuda.max_memory_allocated(pk) / 1024 ** 3
    mem_res = torch.cuda.max_memory_reserved(pk) / 1024 ** 3
    nparam = sum(p.numel() for p in net.parameters())

    out = {
        "device": args.device,
        "torch_version": torch.__version__,
        "cuda_device_name": torch.cuda.get_device_name(pk),
        "fold": 1,
        "batch_size": int(y0.shape[0]),
        "y_shape": list(y0.shape),
        "batch_keys": sorted(batch.keys()),
        "use_amp": bool(args.use_amp),
        "weight": float(args.weight),
        "base_l1": float(base.detach()),
        "aux_loss": float(aux_loss),
        "aux_dtype": str(aux_loss.dtype),
        "total_loss": float(loss),
        "loss_dtype": str(loss.dtype),
        "loss_requires_grad": bool(loss.requires_grad),
        "n_parameters": int(nparam),
        "n_grad_tensors": len(grads),
        "n_grad_elements": int(n_grad_el),
        "n_nonzero_grad_elements": int(n_nonzero),
        "grad_norm_total": gnorm,
        "all_params_unchanged": bool(before == after),
        "parameter_sha256_before": before,
        "parameter_sha256_after": after,
        "optimizer_step_taken": False,
        "no_model_saved": True,
        "max_memory_allocated_gib": float(mem_alloc),
        "max_memory_reserved_gib": float(mem_res),
        "batch_load_seconds": float(t_load),
        "forward_seconds": float(t_forward),
        "backward_seconds": float(t_backward),
        "total_seconds": float(t_load + t_forward + t_backward),
        "no_test_split": True,
        "note": "temporary initialized model; one forward/backward; no optimizer step; "
                "loss is a smoke diagnostic, not a trained-model result",
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))

    if not out["all_params_unchanged"]:
        raise SystemExit("params changed although no optimizer step was taken")
    if out["n_nonzero_grad_elements"] == 0:
        raise SystemExit("no nonzero gradients")
    if out["aux_dtype"] != "torch.float32":
        raise SystemExit("aux is not float32")
    if out["total_seconds"] > 300.0:
        raise SystemExit("smoke exceeded 300 s")


if __name__ == "__main__":
    main()
