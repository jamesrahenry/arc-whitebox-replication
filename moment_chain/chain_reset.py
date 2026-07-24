"""Which propagated component drives kprop's depth-32 drift?

Chain k_max=2 one layer at a time; at each layer boundary optionally RESET a
component of (K1, K2) to the atlas truth:
  none      — pure chained propagation (sanity: should match full-chain drift)
  k1        — reset mean to truth, keep propagated K2
  diag      — reset per-neuron variances (diag of K2) to truth, keep off-diag structure
              (scales off-diagonals like a correlation-preserving rescale)
  k2        — reset full covariance to truth, keep propagated mean
Final metric: MSE of post-ReLU mean at layer 32 vs atlas truth.
"""
import glob, sys, time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn

from mlp_kprop.mlp import MLP
from mlp_kprop.kprop_harmonic import mlp_kprop

torch.set_grad_enabled(False)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_NETS = int(sys.argv[1]) if len(sys.argv) > 1 else 10

DATA_GLOB = str(Path.home() / ".cache/huggingface/hub/datasets--aicrowd--arc-whestbench-public-2026/snapshots/*/data/full-*.parquet")
ATLAS_GLOB = str(Path.home() / ".cache/huggingface/hub/datasets--keenanpepper--arc-whestbench-higher-moments-2026/snapshots/*/full/mlp_%05d.npz")

def load_nets(n):
    out = []
    for f in sorted(glob.glob(DATA_GLOB)):
        pf = pq.ParquetFile(f)
        for batch in pf.iter_batches(batch_size=2, columns=["mlp_name", "weights", "final_means"]):
            cols = batch.to_pydict()
            for i in range(len(cols["weights"])):
                out.append((cols["mlp_name"][i], np.asarray(cols["weights"][i], dtype=np.float64),
                            np.asarray(cols["final_means"][i], dtype=np.float64)))
                if len(out) >= n:
                    return out
    return out

def one_layer(W_l):
    m = MLP(input_dim=256, hidden_dim=256, output_dim=256, num_layers=2, nonlin="relu")
    lin = [mod for mod in m.modules() if isinstance(mod, nn.Linear)]
    lin[0].weight.copy_(torch.from_numpy(W_l.T))
    if lin[0].bias is not None: lin[0].bias.zero_()
    lin[1].weight.copy_(torch.eye(256))
    if lin[1].bias is not None: lin[1].bias.zero_()
    return m.double().to(DEV)

def step(m, K1, K2):
    K_in = {1: torch.as_tensor(K1, dtype=torch.float64, device=DEV),
            2: torch.as_tensor(K2, dtype=torch.float64, device=DEV)}
    K_out = mlp_kprop(m, K_in, k_max=2)
    return K_out[1].to_tensor().cpu().numpy(), K_out[2].to_tensor().cpu().numpy()

VARIANTS = ["none", "k1", "diag", "k2"]
nets = load_nets(N_NETS)
print(f"{len(nets)} nets on {DEV}", flush=True)
t0 = time.time()
finals = {v: [] for v in VARIANTS}
for idx, (name, W, official_fm) in enumerate(nets):
    atlas = np.load(sorted(glob.glob(ATLAS_GLOB % idx))[0])
    assert float(np.max(np.abs(atlas["official_alm"][-1].astype(np.float64) - official_fm))) < 1e-5
    t_mean = atlas["mean"].astype(np.float64)
    t_M11 = atlas["M11"].astype(np.float64)
    layers = [one_layer(W[l]) for l in range(32)]
    for v in VARIANTS:
        K1, K2 = np.zeros(256), np.eye(256)
        for l in range(32):
            K1, K2 = step(layers[l], K1, K2)
            if l < 31:  # reset at boundary (never at the final output being scored)
                tm = t_mean[l]
                tS = t_M11[l] - np.outer(tm, tm)
                if v == "k1":
                    K1 = tm
                elif v == "diag":
                    d_prop = np.sqrt(np.clip(np.diag(K2), 1e-300, None))
                    d_true = np.sqrt(np.clip(np.diag(tS), 1e-300, None))
                    s = d_true / d_prop
                    K2 = K2 * np.outer(s, s)
                elif v == "k2":
                    K2 = tS
        finals[v].append(float(np.mean((K1 - t_mean[31]) ** 2)))
    print(f"net {idx} ({name}): " + "  ".join(f"{v}={finals[v][-1]:.2e}" for v in VARIANTS) + f"  ({time.time()-t0:.0f}s)", flush=True)

print("\n=== final-layer mean MSE by reset variant ===")
for v in VARIANTS:
    a = np.array(finals[v])
    print(f"{v:5s}: mean {a.mean():.3e}   med {np.median(a):.3e}")
print(f"(one-step floor from kprop_drift: ~1.16e-6; full-chain: ~6.0e-5)")
print(f"total {time.time()-t0:.0f}s")
