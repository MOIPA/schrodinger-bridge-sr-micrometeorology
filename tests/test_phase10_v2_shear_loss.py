"""Unit tests for the V2 single shear auxiliary loss (CPU, synthetic only)."""

from __future__ import annotations

import unittest

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.dl_train.exp_moving_ave import EMA
from src.dl_train.reg_optim_helper import optimize_reg
from src.dl_train.v2_shear_loss import (
    V2_SHEAR_DEFAULT_WEIGHT,
    V2_SHEAR_HEIGHTS_M,
    V2ShearAuxLoss,
)


B, N, H, W = 1, 23, 5, 5
MASS_H, MASS_W = H - 1, W - 1


def make_case():
    sig = torch.ones(N, dtype=torch.float64)
    aux = V2ShearAuxLoss(sig, sig, 1.0, weight=V2_SHEAR_DEFAULT_WEIGHT).double()
    y0 = torch.zeros(B, 3 * N + 3, H, W, dtype=torch.float64)
    y1 = torch.zeros_like(y0)
    idx = torch.arange(11).view(1, 11, 1, 1).expand(B, 11, MASS_H, MASS_W).clone()
    wt = torch.ones(B, 11, MASS_H, MASS_W, dtype=torch.float64)
    uv = torch.ones(B, 2 * N + 2, H, W, dtype=torch.bool)
    batch = {"agl_idx_m": idx, "agl_w_m": wt, "v2_shear_uv_valid": uv}
    return aux, y0, y1, batch


def gradient_case(aux, y0, y1, batch):
    """物理切变: 对 u 层 1..8 设目标高度 (m), sigma=1; 每对 Δu/Δz=1."""
    pred = torch.zeros_like(y0)
    h = torch.tensor(V2_SHEAR_HEIGHTS_M, dtype=torch.float64).view(1, 8, 1, 1)
    pred[:, 1:9] = h
    return pred


def make_counterexample_case():
    """B1 in the round-36 brief: n=23, 3x3 canvas, idx[k]=k+3, w=.5."""
    aux = V2ShearAuxLoss(torch.ones(N, dtype=torch.float64),
                         torch.ones(N, dtype=torch.float64), 1.0,
                         weight=V2_SHEAR_DEFAULT_WEIGHT).double()
    y0 = torch.zeros(1, 3 * N + 3, 3, 3, dtype=torch.float64)
    idx = (torch.arange(11).view(1, 11, 1, 1).expand(1, 11, 2, 2).clone() + 3)
    wt = torch.full((1, 11, 2, 2), 0.5, dtype=torch.float64)
    uv = torch.ones(1, 2 * N + 2, 3, 3, dtype=torch.bool)
    return aux, y0, {"agl_idx_m": idx, "agl_w_m": wt, "v2_shear_uv_valid": uv}


class TestV2ShearLoss(unittest.TestCase):
    def setUp(self):
        self.aux, self.y0, self.y1, self.batch = make_case()
        self.pred = gradient_case(self.aux, self.y0, self.y1, self.batch)

    def test_known_physical_gradient(self):
        loss = self.aux(self.pred, self.y0, self.y1, self.batch)
        # 7 对均为 |Δu/Δz|=1 s^-1, Δv=0 → 0.05*1/0.02 = 2.5.
        self.assertAlmostEqual(float(loss), 2.5, places=12)
        diag = self.aux(self.pred, self.y0, self.y1, self.batch, return_parts=True)
        self.assertEqual(float(diag["n_valid_pairs"]), 7 * MASS_H * MASS_W)

    def test_zero_error_and_common_mode_are_zero(self):
        zero = torch.zeros_like(self.pred)
        self.assertEqual(float(self.aux(zero, self.y0, self.y0, self.batch)), 0.0)
        common = torch.ones_like(zero)
        common[:, :N] = 0.73
        common[:, N:2 * N] = -0.21
        self.assertEqual(float(self.aux(common, self.y0, self.y0, self.batch)), 0.0)

    def test_gradient_check(self):
        p = self.pred.clone().requires_grad_(True)
        fn = lambda x: self.aux(x, self.y0, self.y1, self.batch)
        # 只校一部分坐标以控制 CPU 时间; 同时用解析差商确认非零梯度.
        g = torch.autograd.grad(fn(p), p)[0].clone()
        self.assertTrue(torch.isfinite(g).all())
        self.assertGreater(float(g.abs().sum()), 0.0)
        d = torch.zeros_like(p)
        d[0, 1:9, 0, 0] = 1.0
        eps = 1e-6
        num = (fn(p + eps * d) - fn(p - eps * d)) / (2 * eps)
        ana = (g * d).sum()
        self.assertLess(float((num - ana).abs()), 1e-6)
        # PyTorch gradcheck 在较短张量上检查全部输入梯度.
        small = p.detach().clone()[:, :9]  # u 前三对覆盖 30..100 m
        def fn_small(x):
            z = p.detach().clone()
            z[:, :9] = x
            return fn(z)
        ok = torch.autograd.gradcheck(fn_small, (small.requires_grad_(True),),
                                      eps=1e-6, atol=1e-4, rtol=1e-3,
                                      fast_mode=True)
        self.assertTrue(ok)

    def test_invalid_mask_is_nan_safe(self):
        p = self.pred.clone()
        p[0, 1, 0, 0] = float("nan")
        b = {k: v.clone() for k, v in self.batch.items()}
        b["v2_shear_uv_valid"][..., 0, 0] = False
        out = self.aux(p, self.y0, self.y1, b)
        self.assertTrue(bool(torch.isfinite(out).all()))
        b2 = {k: v.clone() for k, v in self.batch.items()}
        b2["v2_shear_uv_valid"].zero_()
        out2 = self.aux(p, self.y0, self.y1, b2)
        self.assertEqual(float(out2), 0.0)
        self.assertTrue(bool(torch.isfinite(out2).all()))

    def test_extra_uv_valid_channels_optional_shape(self):
        # 2N (只有 u/v) 也可用; 缺失 u10 通道时按全有效处理 (不触及测试路径).
        b = dict(self.batch)
        b["v2_shear_uv_valid"] = self.batch["v2_shear_uv_valid"][:, :2 * N].clone()
        self.assertAlmostEqual(float(self.aux(self.pred, self.y0, self.y1, b)), 2.5, places=12)


class _FlatNet(nn.Module):
    def __init__(self, out=4):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(out))

    def forward(self, yt, y_cond, gamma):
        return torch.zeros_like(yt) + self.bias


class TestRound36PairValidity(unittest.TestCase):
    def setUp(self):
        self.aux, self.y0, self.batch = make_counterexample_case()
        self.y1 = torch.zeros_like(self.y0)
        self.pred = torch.zeros_like(self.y0)

    def count(self, batch):
        return float(self.aux(self.pred, self.y0, self.y1, batch,
                              return_parts=True)["n_valid_pairs"])

    def test_destagger_source_counterexamples(self):
        self.assertEqual(self.count(self.batch), 28.0)
        cases = [
            ("U layer 4, row 0, col 2", 4, 0, 2, 27.0),
            ("V layer 4, row 2, col 0", N + 4, 2, 0, 27.0),
            ("U layer 1, row 0, col 0", 1, 0, 0, 28.0),
        ]
        for label, channel, row, col, expected in cases:
            with self.subTest(label):
                b = {k: v.clone() for k, v in self.batch.items()}
                b["v2_shear_uv_valid"][0, channel, row, col] = False
                self.assertEqual(self.count(b), expected)

    def test_only_nonzero_weight_endpoints_are_required(self):
        b = {k: v.clone() for k, v in self.batch.items()}
        b["v2_shear_uv_valid"][0, 4, 0, 2] = False
        # target level 1 (30 m) uses idx 4 with w=.5 -> both endpoints needed.
        self.assertEqual(self.count(b), 27.0)
        b["agl_w_m"][0, 1] = 0.0  # only upper endpoint (layer 5) needed
        self.assertEqual(self.count(b), 28.0)
        b["agl_w_m"][0, 1] = 1.0  # uses layer 4 again -> invalid
        self.assertEqual(self.count(b), 27.0)

    def test_minus1_and_minus2_use_10m_by_weight(self):
        b = {k: v.clone() for k, v in self.batch.items()}
        b["agl_idx_m"][0, 1] = -1
        b["v2_shear_uv_valid"][0, -2, 0, 1] = False  # U10 invalid
        self.assertEqual(self.count(b), 27.0)  # w=.5 needs both field0 and 10m
        b["agl_w_m"][0, 1] = 1.0  # -1 with w=1 needs only field0
        self.assertEqual(self.count(b), 28.0)

        b2 = {k: v.clone() for k, v in self.batch.items()}
        b2["agl_idx_m"][0, 1] = -2  # target is exactly 10m
        b2["v2_shear_uv_valid"][0, -2, 0, 1] = False
        self.assertEqual(self.count(b2), 27.0)
        b2["agl_w_m"][0, 1] = 0.0  # -2 ignores w and still needs 10m
        self.assertEqual(self.count(b2), 27.0)

    def test_illegal_tables_are_rejected(self):
        def bad_index(value):
            b = {k: v.clone() for k, v in self.batch.items()}
            b["agl_idx_m"] = b["agl_idx_m"].to(self.y0.dtype)
            b["agl_idx_m"][0, 0, 0, 0] = value
            return b

        def bad_weight(value):
            b = {k: v.clone() for k, v in self.batch.items()}
            b["agl_w_m"][0, 0, 0, 0] = value
            return b

        for label, b in [
            ("sentinel -3", bad_index(-3)),
            ("index n-1", bad_index(N - 1)),
            ("non-integral index", bad_index(2.5)),
            ("negative weight", bad_weight(-0.01)),
            ("weight above 1", bad_weight(1.01)),
            ("non-finite weight", bad_weight(float("nan"))),
        ]:
            with self.subTest(label), self.assertRaises(ValueError):
                self.aux(self.pred, self.y0, self.y1, b)

    def test_invalid_source_does_not_affect_loss_or_gradient(self):
        b = {k: v.clone() for k, v in self.batch.items()}
        b["v2_shear_uv_valid"][0, 4, 0, 2] = False
        g = torch.Generator().manual_seed(0)
        p = torch.randn(self.y0.shape, dtype=self.y0.dtype, generator=g)
        p0 = p.clone()
        p0[0, 4, 0, 2] = 0.0
        p0.requires_grad_(True)
        l0 = self.aux(p0, self.y0, self.y1, b)
        g0 = torch.autograd.grad(l0, p0)[0]
        p1 = p.clone()
        p1[0, 4, 0, 2] = float("nan")
        p1.requires_grad_(True)
        l1 = self.aux(p1, self.y0, self.y1, b)
        g1 = torch.autograd.grad(l1, p1)[0]
        self.assertTrue(bool(torch.isfinite(l1)))
        self.assertTrue(bool(torch.isfinite(g1).all()))
        self.assertAlmostEqual(float(l0), float(l1), places=14)
        self.assertTrue(torch.allclose(g0, g1, atol=0.0, rtol=0.0))
        self.assertEqual(float(g0[0, 4, 0, 2].abs()), 0.0)

    def test_aux_stays_float32_under_autocast(self):
        aux = self.aux.float()
        y0 = self.y0.float()
        y1 = self.y1.float()
        b = {k: (v.float() if v.is_floating_point() else v)
             for k, v in self.batch.items()}
        # AMP 网络输出是低精度, y0/y1 仍是 float32; 辅助项内部必须回 FP32.
        pred = self.pred.float().to(torch.bfloat16)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
            parts = aux(pred, y0, y1, b, return_parts=True)
        self.assertEqual(parts["loss"].dtype, torch.float32)
        self.assertEqual(parts["u_shear_error"].dtype, torch.float32)
        self.assertTrue(torch.isfinite(parts["loss"]))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA device not available")
    def test_cpu_batch_tensors_are_moved_to_cuda(self):
        aux, y0, batch = make_counterexample_case()
        aux = aux.cuda()
        y0 = y0.cuda()
        y1 = torch.zeros_like(y0)
        pred = torch.zeros_like(y0)
        parts = aux(pred, y0, y1, batch, return_parts=True)
        self.assertTrue(parts["loss"].is_cuda)
        self.assertEqual(float(parts["n_valid_pairs"]), 28.0)


class TestOptimizerPath(unittest.TestCase):
    def test_lambda0_original_loss_exact_and_valid_does_not_call_aux(self):
        batch = {"x": torch.zeros(2, 2), "y": torch.ones(2, 4), "y0": torch.zeros(2, 4)}
        loader = DataLoader([batch], batch_size=2)
        net = _FlatNet()
        opt = torch.optim.SGD(net.parameters(), lr=0.0)
        ema = EMA(None)
        ema_net = _FlatNet()
        scaler = torch.cuda.amp.GradScaler(enabled=False)
        got = optimize_reg(loader, net, opt, 0, "valid", scaler, False, ema, ema_net,
                           loss_channels=None, v2_shear_loss=None)
        self.assertAlmostEqual(got, 1.0, places=7)

        called = {"n": 0}
        def spy(**kwargs):
            called["n"] += 1
            return torch.tensor(0.25)
        got2 = optimize_reg(loader, net, opt, 0, "train", scaler, False, ema, ema_net,
                            loss_channels=None, v2_shear_loss=spy)
        self.assertEqual(called["n"], 1)
        self.assertAlmostEqual(got2, 1.25, places=7)
        called["n"] = 0
        got3 = optimize_reg(loader, net, opt, 0, "valid", scaler, False, ema, ema_net,
                            loss_channels=None, v2_shear_loss=spy)
        self.assertEqual(called["n"], 0)
        self.assertEqual(got3, got)

    def test_lambda0_is_default_config_and_losschannels_guard(self):
        from src.dl_config.base_config import BaseLossConfig
        # 只有 loss_name 的旧配置不写 v2_shear_weight → 0
        c = BaseLossConfig(loss_name="l1")
        self.assertEqual(c.v2_shear_weight, 0.0)
        self.assertIsNone(c.channels)
        batch = {"x": torch.zeros(2, 2), "y": torch.ones(2, 4), "y0": torch.zeros(2, 4)}
        loader = DataLoader([batch], batch_size=2)
        net = _FlatNet()
        opt = torch.optim.SGD(net.parameters(), lr=0.0)
        with self.assertRaises(ValueError):
            optimize_reg(loader, net, opt, 0, "valid", torch.cuda.amp.GradScaler(enabled=False),
                         False, EMA(None), _FlatNet(), loss_channels=[0], v2_shear_loss=lambda **k: 0.0)


if __name__ == "__main__":
    unittest.main()
