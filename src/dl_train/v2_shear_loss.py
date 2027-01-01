"""V2 切变辅助损失 (第 35 轮).

只定义损失,不包含训练/评估入口。它把网络预测的 "标准化残差" 和
标准化粗端状态还原到物理风场,在 ``agl_idx_m / agl_w_m`` 上做 AGL 线性插值,
再在 30–50 ... 300–500 m 七对相邻层上计算垂直切变误差.

    L_v2 = w * mean(|Δe_u/Δz| + |Δe_v/Δz|) / (2 * 0.01 s^-1)

其中 e = 模型物理风 - 真值物理风,均值仅在有效质量点×七对层×batch 上取.
权重默认 w=0.05; ``w=0`` 时调用方不应实例化本项.
"""
from __future__ import annotations

import typing

import numpy as np
import torch

from src.dl_model.si_follmer.agl_canvas import agl_interp_batched

# 第 35 轮用户指定: 从 30 m 开始, 到 500 m, 七对相邻层.
V2_SHEAR_HEIGHTS_M = (30.0, 50.0, 70.0, 100.0, 150.0, 200.0, 300.0, 500.0)
V2_SHEAR_DZ_M = (20.0, 20.0, 30.0, 50.0, 50.0, 100.0, 200.0)
V2_SHEAR_NORMALIZER = 2.0 * 0.01  # 2 × RAMPS 的 1 m s⁻¹ 标尺
V2_SHEAR_DEFAULT_WEIGHT = 0.05


class V2ShearAuxLoss(torch.nn.Module):
    """可微的七对 AGL 垂直切变 L1 辅助损失.

    Parameters
    ----------
    sigma_u, sigma_v:
        细端 u/v 的逐层标准化标准差, 形状 ``(n_levels,)``, 与
        ``DatasetWindCanvas.fn['u']['sigma'][target_levels]`` 一致.
    sigma_uv10:
        细端 10 m 风共用标准差 (dataset 的 ``_targets`` 对 u10/v10 共用
        ``fn['u10']['sigma']``), 标量.
    n_levels:
        状态里的 U/V 层数 (通常 23); 总通道应为 ``3*n_levels + 3``.
    weight:
        乘以归一化平均误差的权重 lambda, 默认 0.05.

    张量通道约定 (与 DatasetWindCanvas 目标完全一致):
        [0:n] U 23 层, [n:2n] V 23 层, [2n:2n+nw] W, [-3:-1]?
    """

    def __init__(
        self,
        sigma_u: typing.Sequence[float] | torch.Tensor,
        sigma_v: typing.Sequence[float] | torch.Tensor,
        sigma_uv10: float,
        n_levels: int = 23,
        weight: float = V2_SHEAR_DEFAULT_WEIGHT,
    ) -> None:
        super().__init__()
        self.n_levels = int(n_levels)
        if self.n_levels < 9:
            raise ValueError("V2 shear needs 9 target levels (10..500 m)")
        self.weight = float(weight)
        if self.weight < 0:
            raise ValueError("v2_shear_weight must be >= 0")
        for name, val in (("sigma_u", sigma_u), ("sigma_v", sigma_v)):
            t = torch.as_tensor(np.asarray(val, dtype=np.float32))
            if t.ndim != 1 or t.numel() != self.n_levels:
                raise ValueError(f"{name} should have shape ({self.n_levels},)")
            if bool((~torch.isfinite(t)).any()) or bool((t <= 0).any()):
                raise ValueError(f"{name} must be finite and positive")
            self.register_buffer(name, t.reshape(1, -1, 1, 1))
        self.register_buffer(
            "dz", torch.as_tensor(V2_SHEAR_DZ_M, dtype=torch.float32).reshape(1, 7, 1, 1)
        )
        self.register_buffer(
            "sigma_uv10", torch.as_tensor(float(sigma_uv10), dtype=torch.float32)
        )
        if not torch.isfinite(self.sigma_uv10) or float(self.sigma_uv10) <= 0:
            raise ValueError("sigma_uv10 must be finite and positive")

    @classmethod
    def from_dataset(cls, dataset, weight: float = V2_SHEAR_DEFAULT_WEIGHT) -> "V2ShearAuxLoss":
        """从 DatasetWindCanvas 的归一化统计构造 (sigma 取 target_levels)."""
        levels = list(dataset.L)
        fn = dataset.fn
        su = np.asarray(fn["u"]["sigma"], dtype=np.float32)[levels]
        sv = np.asarray(fn["v"]["sigma"], dtype=np.float32)[levels]
        # NOTE: DatasetWindCanvas._targets 对 u10 与 v10 共用 fn['u10']['sigma'].
        s10 = float(fn["u10"]["sigma"])
        return cls(su, sv, s10, n_levels=len(levels), weight=weight)

    def _split_levels(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        n = self.n_levels
        expected = 3 * n + 3
        if state.ndim != 4 or state.shape[1] != expected:
            raise ValueError(f"state must be (B,{expected},H,W); got {tuple(state.shape)}")
        u = state[:, :n].to(self.sigma_u.dtype) * self.sigma_u
        v = state[:, n:2 * n].to(self.sigma_v.dtype) * self.sigma_v
        u10 = state[:, -2].to(self.sigma_uv10.dtype) * self.sigma_uv10
        v10 = state[:, -1].to(self.sigma_uv10.dtype) * self.sigma_uv10
        return u, v, u10, v10

    @staticmethod
    def _destagger(u: torch.Tensor, v: torch.Tensor, u10: torch.Tensor, v10: torch.Tensor,
                   w: torch.Tensor):
        # u (B,n,H,W), v (B,n,H,W) 画布 → 与 destagger_canvas 相同: 质量网格 (H-1,W-1)
        ny, nx = u.shape[-2] - 1, u.shape[-1] - 1
        um = 0.5 * (u[..., :ny, :nx + 1][..., :, :-1] + u[..., :ny, :nx + 1][..., :, 1:])
        vm = 0.5 * (v[..., :ny + 1, :nx][..., :-1, :] + v[..., :ny + 1, :nx][..., 1:, :])
        wm = w[..., :ny, :nx]
        return um, vm, wm, u10[..., :ny, :nx], v10[..., :ny, :nx]

    def _agl_fields(self, state: torch.Tensor, agl_idx_m: torch.Tensor,
                    agl_w_m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        u, v, u10, v10 = self._split_levels(state)
        um, vm, _wm, u10m, v10m = self._destagger(u, v, u10, v10, state[:, 2 * self.n_levels:2 * self.n_levels + 1])
        ny, nx = um.shape[-2:]
        idx = agl_idx_m[..., :ny, :nx].round().long()
        wt = agl_w_m[..., :ny, :nx].to(dtype=um.dtype)
        uagl = agl_interp_batched(um, idx, wt, field10=u10m)
        vagl = agl_interp_batched(vm, idx, wt, field10=v10m)
        return uagl, vagl

    @staticmethod
    def _pair_valid(batch: typing.Mapping[str, torch.Tensor], n: int,
                    agl_idx_m: torch.Tensor, agl_w_m: torch.Tensor) -> torch.Tensor:
        """有效点/对: pre-fill finite 掩码 + AGL 邻点存在 + 十米锚点可用."""
        if "v2_shear_uv_valid" not in batch:
            raise KeyError(
                "V2 shear auxiliary requires dataset return_agl_tables=True so "
                "'v2_shear_uv_valid' is returned before nan_to_num"
            )
        uv = batch["v2_shear_uv_valid"]
        if uv.ndim != 4:
            raise ValueError("v2_shear_uv_valid must be (B, channels, H, W)")
        if uv.shape[1] == 2 * n + 2:
            # 通道顺序: u(23), v(23), u10, v10
            valid_u = uv[:, :n]
            valid_v = uv[:, n:2 * n]
            valid10 = uv[:, -2] & uv[:, -1]
        elif uv.shape[1] == 2 * n:
            valid_u = uv[:, :n]
            valid_v = uv[:, n:2 * n]
            valid10 = torch.ones_like(valid_u[:, 0], dtype=torch.bool)
        else:
            raise ValueError("unexpected v2_shear_uv_valid channel count")
        # bool 使用逐元素与；把被裁到 mass 网格后的 95x111 与 idx 对齐
        valid_lev = (valid_u.bool() & valid_v.bool())[..., : agl_idx_m.shape[-2], : agl_idx_m.shape[-1]]
        valid10 = valid10[..., : agl_idx_m.shape[-2], : agl_idx_m.shape[-1]]
        idx = agl_idx_m.round().long()
        wt = agl_w_m
        lo_ok = (idx[:, 1:8] >= -2) & (idx[:, 1:8] <= n - 2)
        hi_ok = (idx[:, 2:9] >= -2) & (idx[:, 2:9] <= n - 2)
        # -1 = 使用 10m 锚定的最低层延伸; -2 = 目标层即 10m. 这两类都要求 10m 锚点有效.
        anchor = ((idx[:, 1:8] <= -1) | (idx[:, 2:9] <= -1))
        valid = (
            valid_lev[:, 1:8] & valid_lev[:, 2:9]
            & torch.isfinite(wt[:, 1:8]) & torch.isfinite(wt[:, 2:9])
            & lo_ok & hi_ok
            & (~anchor | valid10[:, None, :, :])
        )
        return valid

    def forward(self, pred: torch.Tensor, y0: torch.Tensor, y1: torch.Tensor,
                batch: typing.Mapping[str, torch.Tensor],
                return_parts: bool = False):
        """Return scalar loss (or diagnostics dict when ``return_parts``).

        ``pred`` is residual (B,72,H,W); ``y0``/``y1`` are standardized states.
        Valid mask excludes points filled by DatasetWindCanvas.nan_to_num and
        points without an AGL neighbour; pair valid = both target levels valid.
        """
        n = self.n_levels
        if any(k not in batch for k in ("agl_idx_m", "agl_w_m", "v2_shear_uv_valid")):
            raise KeyError("V2 shear auxiliary requires agl_idx_m, agl_w_m and "
                           "v2_shear_uv_valid in the batch")
        idx = batch["agl_idx_m"]
        wt = batch["agl_w_m"]
        state_pred = y0 + pred
        # 该裁切下 AGL 表与去交错后的质量网格均为 (H-1, W-1); 两者必须对齐
        ny, nx = state_pred.shape[-2] - 1, state_pred.shape[-1] - 1
        if tuple(idx.shape[-2:]) < (ny, nx):
            raise ValueError("agl_idx_m shape does not cover destaggered mass grid")
        # AGL 表经 place 后带一圈边, 与去交错后质量网格对齐时取左上 ny×nx
        idx = idx[..., :ny, :nx].contiguous()
        wt = wt[..., :ny, :nx].contiguous()
        # 两个 state 都必须与 AGL 表同 shape; agl_interp 内部会按 (ny,nx) 取
        up, vp = self._agl_fields(state_pred, idx, wt)
        ut, vt = self._agl_fields(y1, idx, wt)
        # 只取 30–50 ... 300–500 m 七对; 不使用 10–30 m 的第 0 对.
        ep = (up[:, 2:9] - up[:, 1:8] - (ut[:, 2:9] - ut[:, 1:8])) / self.dz
        ev = (vp[:, 2:9] - vp[:, 1:8] - (vt[:, 2:9] - vt[:, 1:8])) / self.dz
        valid = self._pair_valid(batch, n, idx, wt)
        ae = torch.where(valid, ep.abs() + ev.abs(), torch.zeros((), dtype=ep.dtype, device=ep.device))
        cnt = valid.to(ae.dtype).sum()
        if return_parts:
            return {"loss": (self.weight * ae.sum() / (cnt * V2_SHEAR_NORMALIZER))
                    if float(cnt) > 0 else ae.sum() * 0.0,
                    "n_valid_pairs": cnt, "mean_abs_shear_error_per_s": ae.sum() / (cnt + 1e-30),
                    "u_shear_error": ep, "v_shear_error": ev}
        if float(cnt) == 0:
            return ae.sum() * 0.0
        return self.weight * ae.sum() / (cnt * V2_SHEAR_NORMALIZER)

    def forward_from_dataset(self, pred, y0, y1, batch):
        return self.forward(pred, y0, y1, batch)
