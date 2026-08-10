"""E3: tail robustness — does state-keying help most on atypical (hard-tail) nets?

The index-keyed table implicitly assumes each net's state at layer l is ensemble-typical
for layer l; hard-tail nets (Kennan's public50 analysis: ~11% of the full split carries
~36% of total error) are precisely the nets that violate that. State-keyed coefficients
read the net's own measured state, so if the tail is "atypical state at typical layer",
state-keying should close disproportionately more error there.

Evaluates index-keyed (deployed port_coefs) vs state-keyed (chain_state_keyed_results
theta) on public-split nets AFTER the 50 used for fit/val, truth = official final_means
from the challenge parquets (the grader's own target). Reports overall mean/median,
per-net wins, and tail-specific stats (p90+, max, improvement-vs-difficulty correlation).

Usage: uv run python tail_robustness_eval.py [N_NETS] [SKIP]
"""
import sys, time, json
from pathlib import Path
import numpy as np

from chain_state_keyed import (probe_cumulants, load_ref_coefs, roll_chain,
                               roll_chain_ref, load_nets)
from depth_extrap_eval import load_theta

N_NETS = int(sys.argv[1]) if len(sys.argv) > 1 else 200
SKIP = int(sys.argv[2]) if len(sys.argv) > 2 else 50  # fit/val nets excluded
N_PROBE = 4096

if __name__ == "__main__":
    t0 = time.time()
    theta = load_theta()
    ref = load_ref_coefs()
    nets = load_nets(SKIP + N_NETS)[SKIP:]
    print(f"loaded {len(nets)} eval nets (skipped first {SKIP}) ({time.time()-t0:.0f}s)", flush=True)
    e_idx, e_st = [], []
    for i, (W, fm) in enumerate(nets):
        probe = probe_cumulants(W, N_PROBE, seed=1000 + SKIP + i)
        mi = roll_chain_ref(W, probe, ref)[-1]
        ms = roll_chain(W, probe, theta)[-1]
        e_idx.append(float(np.mean((mi - fm) ** 2)))
        e_st.append(float(np.mean((ms - fm) ** 2)))
        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{len(nets)}: running mean idx {np.mean(e_idx):.3e} state {np.mean(e_st):.3e} ({time.time()-t0:.0f}s)", flush=True)
    e_idx, e_st = np.array(e_idx), np.array(e_st)
    order = np.argsort(e_idx)  # difficulty ranked by index-keyed error
    tail = order[int(0.9 * len(order)):]
    body = order[:int(0.9 * len(order))]
    print(f"\n=== E3: {len(nets)} public-split nets, truth = official final_means ===")
    print(f"index-keyed: mean {e_idx.mean():.3e} median {np.median(e_idx):.3e} p90+ mean {e_idx[tail].mean():.3e} max {e_idx.max():.3e}")
    print(f"state-keyed: mean {e_st.mean():.3e} median {np.median(e_st):.3e} p90+ mean {e_st[tail].mean():.3e} max {e_st.max():.3e}")
    print(f"per-net wins (state better): {(e_st < e_idx).sum()}/{len(nets)}")
    print(f"improvement ratio, body (p<90): {e_idx[body].mean()/e_st[body].mean():.3f}x  tail (p90+): {e_idx[tail].mean()/e_st[tail].mean():.3f}x")
    r = np.corrcoef(np.log(e_idx), np.log(e_idx / e_st))[0, 1]
    print(f"corr(log idx-error, log improvement): {r:.3f}  (positive = helps more where it's harder)")
    out = {"config": {"n_nets": N_NETS, "skip": SKIP, "n_probe": N_PROBE},
           "index_keyed": e_idx.tolist(), "state_keyed": e_st.tolist(),
           "summary": {"idx_mean": float(e_idx.mean()), "st_mean": float(e_st.mean()),
                       "idx_median": float(np.median(e_idx)), "st_median": float(np.median(e_st)),
                       "idx_tail_mean": float(e_idx[tail].mean()), "st_tail_mean": float(e_st[tail].mean()),
                       "wins": int((e_st < e_idx).sum()),
                       "corr_log_difficulty_log_improvement": float(r)},
           "runtime_s": round(time.time() - t0, 1)}
    Path(__file__).with_name("tail_robustness_results.json").write_text(json.dumps(out, indent=1))
    print(f"saved tail_robustness_results.json ({time.time()-t0:.0f}s total)")
