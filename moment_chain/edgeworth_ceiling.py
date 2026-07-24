"""Ceiling test: how much of the per-layer closure MEAN bias do marginal Edgeworth
corrections remove, given TRUE pre-activation cumulants (kappa3, kappa4) from the atlas?

Per neuron, per layer:
  closure:  E_G[relu(z)] = sig*phi(a) + mu*Phi(a),  a = mu/sig
  target:   atlas post mean
  Edgeworth: E[f(z)] ~ E_G[f] + (k3/6) E_G[f'''] + (k4/24) E_G[f'''']
     relu''(z) = delta(z), so E_G[relu'''] = -p'(0), E_G[relu''''] = p''(0)
     with p = N(mu, sig^2) density:
       p(0)   = phi(a)/sig
       p'(0)  = (mu/sig^2) * phi(a)/sig  =  a*phi(a)/sig^2
       p''(0) = phi(a)*(a^2-1)/sig^3
  (signs verified numerically below on a synthetic skewed distribution)

Metrics: per-layer variance of residual (true - est) across neurons, for
  est in {gaussian closure, +k3 term, +k3+k4 terms}, using TRUE mu/sig too.
This equals the one-step mean MSE decomposition; fraction removed = calibration ceiling.
"""
import glob, sys
from pathlib import Path
import numpy as np

ATLAS_GLOB = str(Path.home() / ".cache/huggingface/hub/datasets--keenanpepper--arc-whestbench-higher-moments-2026/snapshots/*/full/mlp_%05d.npz")
N_NETS = int(sys.argv[1]) if len(sys.argv) > 1 else 20
SQ2PI = np.sqrt(2 * np.pi)

def phi(x): return np.exp(-0.5 * x * x) / SQ2PI
def Phi(x):
    from math import erf
    return 0.5 * (1 + np.vectorize(erf)(x / np.sqrt(2)))

# --- numeric sanity check of the Edgeworth signs on a synthetic skewed rv ---
rng = np.random.default_rng(0)
g = rng.gamma(4.0, 1.0, 2_000_000); z = (g - g.mean()) / g.std() * 0.7 + 0.3
mu, sig = z.mean(), z.std()
k3 = np.mean((z - mu) ** 3); k4 = np.mean((z - mu) ** 4) - 3 * sig ** 4
a = mu / sig
E_true = np.maximum(z, 0).mean()
E_g = sig * phi(a) + mu * Phi(np.array([a]))[0]
corr3 = -(k3 / 6.0) * (a * phi(a) / sig ** 2)
corr4 = (k4 / 24.0) * (phi(a) * (a * a - 1) / sig ** 3)
print(f"sanity: true {E_true:.6f}  gauss {E_g:.6f}  +k3 {E_g+corr3:.6f}  +k3k4 {E_g+corr3+corr4:.6f}")

tot = {"gauss": [], "k3": [], "k34": []}
per_layer = {k: np.zeros(32) for k in tot}
for idx in range(N_NETS):
    atlas = np.load(sorted(glob.glob(ATLAS_GLOB % idx))[0])
    pm = atlas["pre_mean"].astype(np.float64)   # (32,256) E[z]
    p2 = atlas["pre_m2"].astype(np.float64)     # E[z^2]
    p3 = atlas["pre_m3"].astype(np.float64)     # E[z^3]
    p4 = atlas["pre_m4"].astype(np.float64)     # E[z^4]
    post = atlas["mean"].astype(np.float64)     # (32,256) true E[relu(z)]
    var = p2 - pm ** 2
    sig = np.sqrt(np.clip(var, 1e-30, None))
    k3 = p3 - 3 * pm * p2 + 2 * pm ** 3
    k4 = p4 - 4 * pm * p3 + 6 * pm ** 2 * p2 - 3 * pm ** 4 - 3 * var ** 2
    a = pm / sig
    E_g = sig * phi(a) + pm * Phi(a)
    c3 = -(k3 / 6.0) * (a * phi(a) / sig ** 2)
    c4 = (k4 / 24.0) * (phi(a) * (a * a - 1) / sig ** 3)
    for key, est in (("gauss", E_g), ("k3", E_g + c3), ("k34", E_g + c3 + c4)):
        r = est - post
        tot[key].append(float(np.mean(r ** 2)))
        per_layer[key] += np.mean(r ** 2, axis=1) / N_NETS

print(f"\n=== one-step mean MSE with TRUE marginal cumulants ({N_NETS} nets, all layers pooled) ===")
for k in tot:
    print(f"{k:6s}: {np.mean(tot[k]):.3e}")
print("\nlayer   gauss        +k3          +k3k4      (removal at L32 decides design)")
for L in range(32):
    print(f"{L+1:5d}  {per_layer['gauss'][L]:.3e}  {per_layer['k3'][L]:.3e}  {per_layer['k34'][L]:.3e}")
