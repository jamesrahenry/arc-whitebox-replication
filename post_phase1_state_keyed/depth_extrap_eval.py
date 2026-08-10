"""E2: depth extrapolation — does state-keying beat index-clamping past depth 32?

Generates He-Gaussian nets (std = sqrt(2/fan_in), the challenge convention, verified
against challenge weights) at depths beyond Phase 1's 32, computes MC ground-truth
per-layer means locally, and evaluates three estimator variants with identical probes:

  bare        — Hermite closure chain, no stabilizer
  index-keyed — deployed port_coefs.b64.txt, clamped to row 31 past depth 32
                (exactly what estimator_chain.py line `_LC[l] if l < 32 else _LC[-1]` does)
  state-keyed — theta from chain_state_keyed_results.json (fitted at depth 32 only;
                extrapolates iff the state descriptors, not the index, carry the schedule)

For iid He-Gaussian layers a depth-d prefix is distribution-identical to a depth-32 net,
so layers 1..32 double as a sanity band where index-keyed and state-keyed should match;
divergence past L32 is the experiment.

Usage: uv run python depth_extrap_eval.py [N_NETS] [MC_SAMPLES] [DEPTHS...]
"""
import sys, time, json, base64, struct
from pathlib import Path
import numpy as np

from chain_state_keyed import (step_np, probe_cumulants, mean_features, var_features,
                               tcross_feats, state_basis, corrections, zero_theta,
                               load_ref_coefs, roll_chain, roll_chain_ref,
                               NMF, NVF, NOF, N_BASIS, W_DIM)

N_NETS = int(sys.argv[1]) if len(sys.argv) > 1 else 6
MC_N = int(sys.argv[2]) if len(sys.argv) > 2 else 400_000
DEPTHS = [int(d) for d in sys.argv[3:]] or [48, 64]
N_PROBE = 4096
BATCH = 8192


def gen_net(depth, seed):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((depth, W_DIM, W_DIM)) * np.sqrt(2.0 / W_DIM)).astype(np.float64)


def mc_truth(W, n, seed):
    """Per-layer post-ReLU means by direct MC, float32 compute / float64 accumulate."""
    rng = np.random.default_rng(seed)
    depth = W.shape[0]
    Wf = W.astype(np.float32)
    acc = np.zeros((depth, W_DIM))
    done = 0
    while done < n:
        b = min(BATCH, n - done)
        x = rng.standard_normal((b, W_DIM), dtype=np.float32)
        for l in range(depth):
            x = np.maximum(x @ Wf[l], 0.0)
            acc[l] += x.sum(0, dtype=np.float64)
        done += b
    return acc / n


def load_theta():
    res = json.loads(Path(__file__).with_name("chain_state_keyed_results.json").read_text())
    n = NMF * N_BASIS + NVF * N_BASIS + NOF * N_BASIS
    v = np.array(struct.unpack("<%dd" % n, base64.b64decode(res["theta_b64"])))
    return (v[:NMF * N_BASIS].reshape(NMF, N_BASIS),
            v[NMF * N_BASIS:(NMF + NVF) * N_BASIS].reshape(NVF, N_BASIS),
            v[(NMF + NVF) * N_BASIS:].reshape(NOF, N_BASIS))


if __name__ == "__main__":
    t0 = time.time()
    theta = load_theta()
    ref = load_ref_coefs()
    bare = zero_theta()
    results = {}
    for depth in DEPTHS:
        rows = {"bare": [], "index": [], "state": []}
        curves = {"bare": [], "index": [], "state": []}
        for i in range(N_NETS):
            W = gen_net(depth, seed=90_000 + depth * 100 + i)
            truth = mc_truth(W, MC_N, seed=91_000 + depth * 100 + i)
            probe = probe_cumulants(W, N_PROBE, seed=5000 + depth * 100 + i)
            for name, means in (("bare", roll_chain(W, probe, bare)),
                                ("index", roll_chain_ref(W, probe, ref)),
                                ("state", roll_chain(W, probe, theta))):
                per_layer = [float(np.mean((means[l] - truth[l]) ** 2)) for l in range(depth)]
                rows[name].append(per_layer[-1])
                curves[name].append(per_layer)
            print(f"depth {depth} net {i}: bare {rows['bare'][-1]:.3e}  index {rows['index'][-1]:.3e}  state {rows['state'][-1]:.3e} ({time.time()-t0:.0f}s)", flush=True)
        results[str(depth)] = {
            name: {"final_mean": float(np.mean(rows[name])), "final_median": float(np.median(rows[name])),
                   "final_per_net": rows[name],
                   "layer_curve_mean": [float(np.mean([c[l] for c in curves[name]])) for l in range(depth)]}
            for name in rows}
        print(f"\n=== depth {depth} (n={N_NETS}, MC {MC_N}) final-layer mean MSE ===")
        for name in ("bare", "index", "state"):
            r = results[str(depth)][name]
            print(f"  {name:>6}: mean {r['final_mean']:.3e} median {r['final_median']:.3e}")
        print(flush=True)
    out = {"config": {"n_nets": N_NETS, "mc_samples": MC_N, "depths": DEPTHS, "n_probe": N_PROBE},
           "results": results, "runtime_s": round(time.time() - t0, 1)}
    Path(__file__).with_name("depth_extrap_results.json").write_text(json.dumps(out, indent=1))
    print(f"saved depth_extrap_results.json ({time.time()-t0:.0f}s total)")
