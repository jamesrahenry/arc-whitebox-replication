"""Decisive version of the weights-only tail-prediction test: multi-seed intrinsic difficulty.

The single-seed check (kink_fraction_tail_check.py) came back negative/weak, but its
difficulty target — one probe seed's final MSE per net — is contaminated by probe luck,
which no weights-only predictor can see (sec 5: seed noise is a large share of per-net
error). This rerun measures difficulty as the 8-seed mean MSE per net (sec 5's protocol),
and also splits it into a bias^2 component (seed-mean estimate, noise/K corrected) and an
across-seed variance component. Both components are net-intrinsic; only the luck dies.

If kink fraction / state-descriptor atypicality still fail against intrinsic difficulty
(especially its bias^2 part), the addendum's weights-only prediction is properly dead and
we say so in the thread. If they recover, the single-seed noise was the story.

Nets 50..149 (disjoint from all fitting), K=8 probe seeds each (20000+100*i+s, disjoint
from every prior run), both estimators rolled per seed (paired). Predictors recomputed
with the same code/seeds as the single-seed check (7000+i).

Usage: uv run python multiseed_tail_check.py [N_NETS] [K_SEEDS]
"""
import sys, json, time
from pathlib import Path
import numpy as np

from chain_state_keyed import probe_cumulants, load_ref_coefs, roll_chain, roll_chain_ref, load_nets
from depth_extrap_eval import load_theta
from kink_fraction_tail_check import net_stats, spearman, TAUS

N_NETS = int(sys.argv[1]) if len(sys.argv) > 1 else 100
K_SEEDS = int(sys.argv[2]) if len(sys.argv) > 2 else 8
SKIP = 50
N_PROBE = 4096

if __name__ == "__main__":
    t0 = time.time()
    theta = load_theta()
    ref = load_ref_coefs()
    nets = load_nets(SKIP + N_NETS)[SKIP:]
    print(f"loaded {len(nets)} nets, {K_SEEDS} seeds each ({time.time()-t0:.0f}s)", flush=True)

    mean_mse_idx, bias2_idx, var_idx = [], [], []
    mean_mse_st = []
    kink1, atyp_rows = [], []
    for i, (W, fm) in enumerate(nets):
        errs_idx, errs_st, preds_idx = [], [], []
        for s in range(K_SEEDS):
            probe = probe_cumulants(W, N_PROBE, seed=20000 + 100 * i + s)
            mi = roll_chain_ref(W, probe, ref)[-1]
            ms = roll_chain(W, probe, theta)[-1]
            preds_idx.append(mi)
            errs_idx.append(float(np.mean((mi - fm) ** 2)))
            errs_st.append(float(np.mean((ms - fm) ** 2)))
        preds_idx = np.stack(preds_idx)
        mean_mse_idx.append(float(np.mean(errs_idx)))
        mean_mse_st.append(float(np.mean(errs_st)))
        # sec-5 style decomposition for the index-keyed estimator:
        # across-seed variance per element, and bias^2 of the seed-mean corrected by noise/K
        v = float(np.mean(np.var(preds_idx, axis=0, ddof=1)))
        b2 = float(np.mean((preds_idx.mean(0) - fm) ** 2)) - v / K_SEEDS
        var_idx.append(v)
        bias2_idx.append(max(b2, 0.0))
        kf, d = net_stats(W, seed=7000 + i)   # same predictor seeds as single-seed check
        kink1.append(float(np.mean(kf[1.0])))
        atyp_rows.append(d)
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{N_NETS}: running intrinsic mean {np.mean(mean_mse_idx):.3e} "
                  f"(bias2 {np.mean(bias2_idx):.3e} var {np.mean(var_idx):.3e}) ({time.time()-t0:.0f}s)", flush=True)

    descs = np.stack(atyp_rows)
    mu_d = descs.mean(0, keepdims=True)
    sd_d = descs.std(0, keepdims=True) + 1e-30
    atyp = np.mean(np.abs((descs - mu_d) / sd_d), axis=(1, 2))
    kink1 = np.array(kink1)
    mean_mse_idx = np.array(mean_mse_idx); bias2_idx = np.array(bias2_idx); var_idx = np.array(var_idx)
    mean_mse_st = np.array(mean_mse_st)

    out = {"config": {"n_nets": N_NETS, "k_seeds": K_SEEDS, "n_probe": N_PROBE},
           "mean_mse_idx": mean_mse_idx.tolist(), "bias2_idx": bias2_idx.tolist(),
           "var_idx": var_idx.tolist(), "mean_mse_st": mean_mse_st.tolist(),
           "kink1": kink1.tolist(), "atypicality": atyp.tolist(), "correlations": {}}

    def report(pname, v, tname, tgt):
        v = np.asarray(v); lt = np.log(np.clip(tgt, 1e-12, None))
        sp = spearman(v, lt)
        tail = np.argsort(tgt)[int(0.9 * N_NETS):]
        hits = len(set(np.argsort(v)[-max(10, N_NETS // 10):]) & set(tail))
        print(f"  {pname:>18} vs {tname:<14}: spearman {sp:+.3f}  top-decile retrieval {hits}/{len(tail)}")
        out["correlations"][f"{pname}__{tname}"] = {"spearman": sp, "retrieval": [hits, len(tail)]}

    print(f"\n=== weights-only predictors vs INTRINSIC difficulty (n={N_NETS}, K={K_SEEDS}) ===")
    for tname, tgt in (("mean_mse", mean_mse_idx), ("bias2", bias2_idx), ("var", var_idx)):
        for pname, v in (("kink_frac|a|<1", kink1), ("state_atypicality", atyp)):
            report(pname, v, tname, tgt)

    # how much luck was in the single-seed target? correlate seed-0-style single draws vs mean
    single = np.array([json.loads(Path(__file__).with_name("tail_robustness_results.json").read_text())["index_keyed"][i] for i in range(N_NETS)])
    sp_ss = spearman(single, mean_mse_idx)
    print(f"\nsingle-seed E3 difficulty vs 8-seed intrinsic difficulty: spearman {sp_ss:+.3f} "
          f"(low = the single-seed tail was mostly probe luck)")
    out["single_vs_intrinsic_spearman"] = sp_ss
    # paired improvement on intrinsic tail
    tail = np.argsort(mean_mse_idx)[int(0.9 * N_NETS):]
    body = np.argsort(mean_mse_idx)[:int(0.9 * N_NETS)]
    print(f"state-keyed improvement, intrinsic body {mean_mse_idx[body].mean()/mean_mse_st[body].mean():.3f}x "
          f"vs intrinsic tail {mean_mse_idx[tail].mean()/mean_mse_st[tail].mean():.3f}x")
    out["improvement_body"] = float(mean_mse_idx[body].mean() / mean_mse_st[body].mean())
    out["improvement_tail"] = float(mean_mse_idx[tail].mean() / mean_mse_st[tail].mean())

    out["runtime_s"] = round(time.time() - t0, 1)
    Path(__file__).with_name("multiseed_tail_results.json").write_text(json.dumps(out, indent=1))
    print(f"\nsaved multiseed_tail_results.json ({time.time()-t0:.0f}s total)")
