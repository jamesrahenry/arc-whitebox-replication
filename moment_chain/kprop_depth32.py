"""Run ARC's cumulant propagation (kprop) on real Phase-1 challenge nets (256x32).

Loads full-split weights, injects them into mlp_kprop's MLP (num_layers=33 with an
identity final linear layer so the 'output' = post-ReLU activations of layer 32),
runs kprop at k_max in {1, 2}, scores against the official 1e9-sample final_means.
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
K_MAXES = [int(k) for k in (sys.argv[2].split(",") if len(sys.argv) > 2 else ["1", "2"])]

DATA_GLOB = str(Path.home() / ".cache/huggingface/hub/datasets--aicrowd--arc-whestbench-public-2026/snapshots/*/data/full-*.parquet")

def load_nets(n):
    out = []
    for f in sorted(glob.glob(DATA_GLOB)):
        pf = pq.ParquetFile(f)
        for batch in pf.iter_batches(batch_size=2, columns=["mlp_name", "weights", "final_means"]):
            cols = batch.to_pydict()
            for i in range(len(cols["weights"])):
                out.append((cols["mlp_name"][i],
                            np.asarray(cols["weights"][i], dtype=np.float64),
                            np.asarray(cols["final_means"][i], dtype=np.float64)))
                if len(out) >= n:
                    return out
    return out

def build_mlp(W):
    """W: (32, 256, 256) with forward x -> relu(x @ W[l]). Returns kprop MLP of 33 linear layers."""
    m = MLP(input_dim=256, hidden_dim=256, output_dim=256, num_layers=33, nonlin="relu")
    linears = [mod for mod in m.modules() if isinstance(mod, nn.Linear)]
    assert len(linears) == 33, f"expected 33 linear layers, got {len(linears)}"
    for l in range(32):
        linears[l].weight.copy_(torch.from_numpy(W[l].T))  # torch: y = x @ weight.T
        if linears[l].bias is not None:
            linears[l].bias.zero_()
    linears[32].weight.copy_(torch.eye(256))
    if linears[32].bias is not None:
        linears[32].bias.zero_()
    return m.double().to(DEV)

nets = load_nets(N_NETS)
print(f"loaded {len(nets)} nets on {DEV}", flush=True)
for k_max in K_MAXES:
    mses = []
    t0 = time.time()
    for name, W, truth in nets:
        m = build_mlp(W)
        K_in = {1: torch.zeros(256, dtype=torch.float64, device=DEV),
                2: torch.eye(256, dtype=torch.float64, device=DEV)}
        try:
            K_out = mlp_kprop(m, K_in, k_max=k_max)
            est = K_out[1].to_tensor().cpu().numpy()
            mse = float(np.mean((est - truth) ** 2))
        except Exception as e:
            mse = float("nan")
            print(f"  {name}: FAILED {type(e).__name__}: {e}", flush=True)
        mses.append(mse)
        print(f"  k_max={k_max} {name}: mse {mse:.3e}", flush=True)
    a = np.array(mses)
    ok = a[np.isfinite(a)]
    print(f"k_max={k_max}: mean mse {ok.mean():.3e} over {len(ok)}/{len(a)} nets  ({time.time()-t0:.0f}s)", flush=True)
