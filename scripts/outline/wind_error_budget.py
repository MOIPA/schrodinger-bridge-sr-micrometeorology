"""Phase 10B. One hour and height, co-located physical U,V arrays (..., 2)."""
import numpy as np


def error_budget(truth, baseline, model, mask=None):
    """Return MSE contributions in m²/s², with the same sample for all three fields."""
    fields = [np.asarray(x, dtype=np.float64) for x in (truth, baseline, model)]
    shape = fields[0].shape
    if len(shape) < 2 or shape[-1] != 2 or any(x.shape != shape for x in fields):
        raise ValueError("Expected matching (..., 2) wind arrays")
    if mask is None:
        mask = np.ones(shape[:-1], dtype=bool)
    mask = np.asarray(mask)
    if mask.dtype != bool or mask.shape != shape[:-1] or not mask.any():
        raise ValueError("Supply a nonempty common Boolean mask")
    t, b, m = [x[mask] for x in fields]
    if not all(np.isfinite(x).all() for x in (t, b, m)):
        raise ValueError("Non-finite wind at valid grid point")
    result = {"n": len(t)}
    truth_speed = np.linalg.norm(t, axis=1)
    for name, x in (("base", b), ("model", m)):
        err = x - t
        mean = err.mean(axis=0)
        total = np.sum(err**2, axis=1).mean()
        uniform = mean @ mean
        spatial = np.sum((err-mean)**2, axis=1).mean()
        speed = np.linalg.norm(x, axis=1)
        magnitude = ((speed-truth_speed)**2).mean()
        turning = 2*(speed*truth_speed-(x*t).sum(axis=1)).mean()
        np.testing.assert_allclose([uniform+spatial, magnitude+turning], [total, total],
                                   rtol=1e-9, atol=1e-10)
        for key, value in (("total", total), ("uniform", uniform), ("spatial", spatial),
                           ("magnitude", magnitude), ("turning", turning)):
            result[name+"_"+key] = float(value)
    for key in ("total", "uniform", "spatial", "magnitude", "turning"):
        result["saved_"+key] = result["base_"+key]-result["model_"+key]
    correction = m-b
    result["alignment"] = float(2*((t-b)*correction).sum(axis=1).mean())
    result["cost"] = float((correction**2).sum(axis=1).mean())
    np.testing.assert_allclose(result["saved_total"], result["alignment"]-result["cost"],
                               rtol=1e-9, atol=1e-10)
    return result


if __name__ == "__main__":
    t = np.array([[1., 0.], [-1., 0.], [0., 0.]])
    for key, expected in [("saved_total", 4), ("saved_uniform", 4), ("saved_spatial", 0)]:
        np.testing.assert_allclose(error_budget(t, t+np.array([0, 2]), t)[key], expected)
    result = error_budget(t, -t, t, np.array([True, True, False]))
    np.testing.assert_allclose([result["saved_spatial"], result["saved_magnitude"],
                                result["saved_turning"]], [4, 0, 4])
    np.testing.assert_allclose(error_budget(t, t, 2*t)["saved_total"], -2/3)
    rng = np.random.default_rng(10)
    error_budget(*(rng.normal(size=(99, 120, 2)) for _ in range(3)))
    print("OK: uniform bias, reversal, calm, masking, degradation, random field")
