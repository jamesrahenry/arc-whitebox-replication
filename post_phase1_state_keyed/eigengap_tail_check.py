"""Davis-Kahan take on the tail: do small eigengaps predict intrinsic difficulty?

Third and theorem-motivated operationalization of the weights-only tail prediction
(band-distance atypicality failed: multiseed_tail_check.py; kink fraction inverted).
Davis-Kahan/Wedin: a subspace's sensitivity to perturbation scales as 1/eigengap. Our
estimator feeds probe noise through each net's covariance structure, so nets whose
propagated covariance has SMALL relative eigengaps should have unstable dominant
subspaces under probe perturbation -> correction mismatch -> intrinsic difficulty.
(Cross-pollinated from the P4 eigengap probe plan, hopper t6d4c159, which applies the
same theorems to Procrustes floors in the PRH validation line.)

Statistics are computed from the BARE analytic chain's per-layer pre-activation
covariance Spre — deterministic from weights, zero sampling, the strictest possible
"weights-only" reading. Per layer, from eigenvalues l1 >= ... >= l256 of Spre:

  pr_idx  = round(PR)                      effective-rank index
  gap@pr  = (l_k - l_{k+1})/l1 at k=pr_idx  the DK denominator for the live subspace
  min-gap = min relative gap over top 16
  dk_sens = log10 sum_{i<=16} 1/max(g_i,eps) inverse-gap sensitivity proxy

Aggregated over all layers and over layers 16+ (post-transient), correlated against the
intrinsic-difficulty targets already computed in multiseed_tail_results.json (same 100
nets, identical order). Prediction: dk_sens correlates POSITIVELY with difficulty
(especially its bias^2 component); gap@pr NEGATIVELY.

Usage: uv run python eigengap_tail_check.py
"""
import json, time
from pathlib import Path
import numpy as np

from chain_state_keyed import step_np, load_nets, zero_theta
from kink_fraction_tail_check import spearman

N_NETS, SKIP = 100, 50
TOPK = 16
EPS = 1e-12


def net_gap_stats(W):
    w = W.shape[1]
    m, S = np.zeros(w), np.eye(w)
    rows = []
    for l in range(W.shape[0]):
        m_hat, S_hat, mu_pre, sig_pre, Spre, a, rho = step_np(m, S, W[l])
        lam = np.sort(np.linalg.eigvalsh(Spre))[::-1]
        lam = np.clip(lam, 0.0, None)
        rel_gaps = (lam[:-1] - lam[1:]) / (lam[0] + EPS)
        pr = (lam.sum() ** 2) / (np.sum(lam ** 2) + EPS)
        k = int(np.clip(round(pr), 1, w - 2))
        gap_pr = float(rel_gaps[k - 1])
        min_gap = float(np.min(rel_gaps[:TOPK]))
        dk_sens = float(np.log10(np.sum(1.0 / np.clip(rel_gaps[:TOPK], EPS, None))))
        rows.append([gap_pr, min_gap, dk_sens, pr / w])
        m, S = m_hat, S_hat  # bare chain: no corrections, fully deterministic
    return np.array(rows)  # (depth, 4)


if __name__ == "__main__":
    t0 = time.time()
    tgt = json.loads(Path(__file__).with_name("multiseed_tail_results.json").read_text())
    mean_mse = np.array(tgt["mean_mse_idx"]); bias2 = np.array(tgt["bias2_idx"]); var = np.array(tgt["var_idx"])
    nets = load_nets(SKIP + N_NETS)[SKIP:]
    print(f"loaded {len(nets)} nets ({time.time()-t0:.0f}s)", flush=True)
    stats = []
    for i, (W, _) in enumerate(nets):
        stats.append(net_gap_stats(W))
        if (i + 1) % 25 == 0:
            print(f"  {i+1}/{N_NETS} ({time.time()-t0:.0f}s)", flush=True)
    stats = np.stack(stats)  # (n, depth, 4): gap_pr, min_gap, dk_sens, pr/w

    preds = {
        "gap@pr (all layers)": stats[:, :, 0].mean(1),
        "gap@pr (L16+)": stats[:, 16:, 0].mean(1),
        "min_gap_top16 (all)": stats[:, :, 1].mean(1),
        "dk_sens (all layers)": stats[:, :, 2].mean(1),
        "dk_sens (L16+)": stats[:, 16:, 2].mean(1),
        "pr/w (reference)": stats[:, :, 3].mean(1),
    }
    out = {"config": {"n_nets": N_NETS, "topk": TOPK}, "correlations": {}}
    print(f"\n=== eigengap statistics vs intrinsic difficulty (n={N_NETS}) ===")
    print(f"{'predictor':>22} | {'mean_mse':>16} | {'bias2':>16} | {'var':>16}")
    for name, v in preds.items():
        cells = []
        for tname, t in (("mean_mse", mean_mse), ("bias2", bias2), ("var", var)):
            sp = spearman(np.asarray(v), np.log(np.clip(t, 1e-12, None)))
            tail = set(np.argsort(t)[int(0.9 * N_NETS):])
            # retrieval direction: dk_sens high = hard, gaps high = easy
            ranked = np.argsort(v)
            pick = ranked[-10:] if "sens" in name else ranked[:10]
            hits = len(set(pick) & tail)
            cells.append(f"{sp:+.3f} ({hits}/10)")
            out["correlations"][f"{name}__{tname}"] = {"spearman": float(sp), "retrieval": hits}
        print(f"{name:>22} | {cells[0]:>16} | {cells[1]:>16} | {cells[2]:>16}")
    out["runtime_s"] = round(time.time() - t0, 1)
    Path(__file__).with_name("eigengap_tail_results.json").write_text(json.dumps(out, indent=1))
    print(f"\nsaved eigengap_tail_results.json ({time.time()-t0:.0f}s total)")
