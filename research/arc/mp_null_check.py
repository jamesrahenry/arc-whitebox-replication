"""Does AMC's Marchenko-Pastur 'significant dims' test fire on a RANDOM-INIT net?

Pushes N(0,I) inputs through random He-Gaussian MLPs (the whitebox-canary suite)
and runs the actual rosetta_analysis manifold_detector census on the activations.
If significant_dims >> 0 with zero training, the MP floor is the wrong null for
the AMC dark-matter census: it detects 'non-isotropic', not 'learned'.

Mirrors AMC census conditions: n_samples=700 (AMC uses 700 contrastive pairs).
"""

import importlib.util
import math
import sys

import numpy as np
import torch

spec = importlib.util.spec_from_file_location(
    "manifold_detector",
    "/home/jhenry/Source/rosetta_analysis/caz/manifold_detector.py",
)
md = importlib.util.module_from_spec(spec)
sys.modules["manifold_detector"] = md
spec.loader.exec_module(md)

WIDTH, DEPTH, N_SAMPLES = 256, 8, 700
N_NETS = 8

torch.manual_seed(0)
rows = []
for net_i in range(N_NETS):
    g = torch.Generator().manual_seed(10_000 + net_i)
    Ws, fan_in = [], WIDTH
    for _ in range(DEPTH):
        Ws.append(torch.randn(WIDTH, fan_in, generator=g) * math.sqrt(2.0 / fan_in))
        fan_in = WIDTH
    X = torch.randn(N_SAMPLES, WIDTH, generator=g)
    acts, h = [], X
    for W in Ws:
        h = torch.relu(h @ W.T)
        acts.append(h.numpy().astype(np.float64))
    census = md.layer_manifold_census(acts)
    rows.append([(lr.significant_dims, lr.effective_dim) for lr in census.layers])

rows = np.array(rows)  # (nets, layers, 2)
print(f"Random-init He-Gaussian MLP, width={WIDTH}, depth={DEPTH}, "
      f"n_samples={N_SAMPLES}, {N_NETS} nets")
print(f"{'layer':>5} {'signif_dims (mean±std)':>24} {'PR (mean)':>10}")
for l in range(DEPTH):
    sd = rows[:, l, 0]
    pr = rows[:, l, 1]
    print(f"{l+1:>5} {sd.mean():>14.1f} ± {sd.std():<7.1f} {pr.mean():>10.1f}")

# Control: truly isotropic data of the same shape — MP should (correctly) stay ~0
iso = [np.random.default_rng(s).normal(size=(N_SAMPLES, WIDTH)) for s in range(DEPTH)]
census = md.layer_manifold_census(iso)
print("\nControl (i.i.d. Gaussian data, no network):",
      [lr.significant_dims for lr in census.layers])
