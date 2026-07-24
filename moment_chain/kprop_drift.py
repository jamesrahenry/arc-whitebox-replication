"""Layerwise diagnosis of kprop k_max=2 at depth 32 against keenanpepper's moment atlas.

Two curves per net:
  A) FULL-CHAIN drift: kprop from the input, truncated at each layer L -> MSE of
     post-ReLU mean at L vs atlas mean[L].
  B) ONE-STEP closure error: initialize K_in from the TRUE atlas post-act moments at
     layer L-1 (K1 = mean, K2 = M11 - mean mean^T), propagate ONE layer -> MSE vs
     atlas mean[L].
If B << A: error is compounded drift (fix the K2 map / calibrate propagation).
If B ~ A: 2nd-order closure is fundamentally insufficient per step (need higher-order
          info or learned corrections).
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
N_NETS = int(sys.argv[1]) if len(sys.argv) > 1 else 5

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

def sub_mlp(W, upto):
    """MLP of first `upto` challenge layers + identity readout (output = act{upto-1})."""
    m = MLP(input_dim=256, hidden_dim=256, output_dim=256, num_layers=upto + 1, nonlin="relu")
    linears = [mod for mod in m.modules() if isinstance(mod, nn.Linear)]
    for l in range(upto):
        linears[l].weight.copy_(torch.from_numpy(W[l].T))
        if linears[l].bias is not None:
            linears[l].bias.zero_()
    linears[upto].weight.copy_(torch.eye(256))
    if linears[upto].bias is not None:
        linears[upto].bias.zero_()
    return m.double().to(DEV)

def kprop_mean(m, K1, K2):
    K_in = {1: torch.as_tensor(K1, dtype=torch.float64, device=DEV),
            2: torch.as_tensor(K2, dtype=torch.float64, device=DEV)}
    K_out = mlp_kprop(m, K_in, k_max=2)
    return K_out[1].to_tensor().cpu().numpy()

nets = load_nets(N_NETS)
print(f"{len(nets)} nets on {DEV}", flush=True)
t0 = time.time()
curves_full, curves_step = [], []
for idx, (name, W, official_fm) in enumerate(nets):
    atlas = np.load(sorted(glob.glob(ATLAS_GLOB % idx))[0])
    # verify row alignment numerically: atlas embeds the official all_layer_means
    alm_diff = float(np.max(np.abs(atlas["official_alm"][-1].astype(np.float64) - official_fm)))
    assert alm_diff < 1e-5, f"atlas/full row mismatch at {idx} ({name}): max diff {alm_diff:.2e}"
    true_mean = atlas["mean"].astype(np.float64)      # (32, 256) post-act
    true_M11 = atlas["M11"].astype(np.float64)        # (32, 256, 256) post-act
    full_err, step_err = [], []
    for L in range(1, 33):
        # A) full chain from input
        est_full = kprop_mean(sub_mlp(W, L), np.zeros(256), np.eye(256))
        full_err.append(float(np.mean((est_full - true_mean[L - 1]) ** 2)))
        # B) one step from true moments at L-1 (for L=1 input is exactly N(0,I))
        if L == 1:
            step_err.append(full_err[-1])
        else:
            mu = true_mean[L - 2]
            Sig = true_M11[L - 2] - np.outer(mu, mu)
            m1 = MLP(input_dim=256, hidden_dim=256, output_dim=256, num_layers=2, nonlin="relu")
            lin = [mod for mod in m1.modules() if isinstance(mod, nn.Linear)]
            lin[0].weight.copy_(torch.from_numpy(W[L - 1].T)); lin[0].bias.zero_() if lin[0].bias is not None else None
            lin[1].weight.copy_(torch.eye(256)); lin[1].bias.zero_() if lin[1].bias is not None else None
            est_step = kprop_mean(m1.double().to(DEV), mu, Sig)
            step_err.append(float(np.mean((est_step - true_mean[L - 1]) ** 2)))
    curves_full.append(full_err); curves_step.append(step_err)
    print(f"net {idx} ({name}): final full {full_err[-1]:.2e}  one-step@32 {step_err[-1]:.2e}  ({time.time()-t0:.0f}s)", flush=True)

cf = np.array(curves_full); cs = np.array(curves_step)
print("\nlayer   full-chain-mse    one-step-mse    ratio")
for L in range(32):
    print(f"{L+1:5d}   {cf[:,L].mean():.3e}      {cs[:,L].mean():.3e}    {cf[:,L].mean()/max(cs[:,L].mean(),1e-300):8.1f}")
np.savez(Path(__file__).with_name("kprop_drift_results.npz"), full=cf, step=cs)
print(f"total {time.time()-t0:.0f}s")
