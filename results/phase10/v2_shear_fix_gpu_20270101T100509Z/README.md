# Round-36 one-batch GPU smoke

Generated 2027-01-01 UTC by
`scripts/outline/155_phase10_v2_shear_gpu_smoke.py` on an idle, authorised
GPU 0 with a 300 s timeout.

It uses the original fold-1 train DataLoader (first shuffled batch, B=2),
a temporarily initialized network and the V2 shear auxiliary at λ=0.05
with AMP.  It runs one forward/backward **without** an optimizer, without
any weight update and without saving model weights; no test split is read.

- `gpu_smoke.json`: loss, dtype, gradient, memory, timing and
  before/after parameter sha256.
- `gpu_run.log`: captured stdout (does not contain private paths or fields).
