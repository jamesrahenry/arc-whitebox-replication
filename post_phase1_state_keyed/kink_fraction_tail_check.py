"""Is the hard tail the high-kink-fraction / atypical-state population?

Two hypotheses, one cheap pass over the same 200 nets scored in
tail_robustness_results.json (per-net difficulty already measured there):

  H-kink (from Natasha Stewart's write-up, topic 18106): her router classifies
  neurons by a = mu/sigma into dead / on / kink; only kink neurons carry sampling
  variance and closure error. Ensemble version: nets with a higher fraction of
  kink neurons (|a| < tau) should be the hard-to-estimate ones.

  H-atypical (our addendum's falsifiable prediction): tail membership is
  predictable from weights alone via distance of a net's state-descriptor
  trajectory (q, abar, asd, rbar per layer) from the ensemble band.

All statistics are EMPIRICAL, from a fresh 4096-sample probe per net (seeds
disjoint from every fitting/eval run: 7000+i) — no fitted model anywhere, so a
positive result means "predictable from weights + one cheap forward pass".
Difficulty = index-keyed per-net final-layer MSE from tail_robustness_results.json
(the deployed estimator's errors; nets 50..249 in identical load order).

Usage: uv run python kink_fraction_tail_check.py
"""
import json, time
from pathlib import Path
import numpy as np

from chain_state_keyed import load_nets

N_PROBE = 4096
SKIP, N_NETS = 50, 200
TAUS = (0.5, 1.0, 2.0)


def net_stats(W, seed):
    """Per-layer empirical state stats from one probe pass: kink fractions and
    (q, abar, asd, rbar) descriptors, all from pre-activation z."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((N_PROBE, W.shape[1]))
    depth, w = W.shape[0], W.shape[1]
    kf = {t: [] for t in TAUS}
    desc = []
    for l in range(depth):
        z = x @ W[l]
        mu = z.mean(0)
        zc = z - mu
        C = zc.T @ zc / N_PROBE
        sig = np.sqrt(np.clip(np.diag(C), 1e-30, None))
        a = mu / sig
        for t in TAUS:
            kf[t].append(float(np.mean(np.abs(a) < t)))
        q = float(np.trace(C)) ** 2 / (w * float(np.sum(C * C)) + 1e-300)
        corr = C / np.outer(sig, sig)
        iu = np.triu_indices(w, k=1)
        desc.append([q, float(np.mean(a)), float(np.std(a)), float(np.mean(np.abs(corr[iu])))])
        x = np.maximum(z, 0.0)
    return {t: np.array(kf[t]) for t in TAUS}, np.array(desc)  # desc: (depth, 4)


def spearman(x, y):
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


if __name__ == "__main__":
    t0 = time.time()
    res = json.loads(Path(__file__).with_name("tail_robustness_results.json").read_text())
    e_idx = np.array(res["index_keyed"])
    e_st = np.array(res["state_keyed"])
    assert len(e_idx) == N_NETS
    nets = load_nets(SKIP + N_NETS)[SKIP:]
    print(f"loaded {len(nets)} nets ({time.time()-t0:.0f}s)", flush=True)

    kink_mean = {t: [] for t in TAUS}   # per-net depth-averaged kink fraction
    kink_late = {t: [] for t in TAUS}   # layers 16+ only (post-transient regime)
    descs = []
    for i, (W, _) in enumerate(nets):
        kf, d = net_stats(W, seed=7000 + i)
        for t in TAUS:
            kink_mean[t].append(float(np.mean(kf[t])))
            kink_late[t].append(float(np.mean(kf[t][16:])))
        descs.append(d)
        if (i + 1) % 40 == 0:
            print(f"  {i+1}/{N_NETS} ({time.time()-t0:.0f}s)", flush=True)
    descs = np.stack(descs)             # (n, depth, 4)

    # atypicality: per-layer per-descriptor z-score vs ensemble, averaged
    mu_d = descs.mean(0, keepdims=True)
    sd_d = descs.std(0, keepdims=True) + 1e-30
    atyp = np.mean(np.abs((descs - mu_d) / sd_d), axis=(1, 2))

    ld = np.log(e_idx)
    tail_idx = np.argsort(e_idx)[int(0.9 * N_NETS):]
    body_idx = np.argsort(e_idx)[:int(0.9 * N_NETS)]
    out = {"n_nets": N_NETS, "n_probe": N_PROBE, "taus": list(TAUS), "predictors": {}}

    def report(name, v):
        v = np.asarray(v)
        sp = spearman(v, ld)
        pe = float(np.corrcoef(v, ld)[0, 1])
        tb = float(v[tail_idx].mean()), float(v[body_idx].mean())
        # top-decile retrieval: rank nets by predictor, how many true tail nets in top 20?
        hits = len(set(np.argsort(v)[-20:]) & set(tail_idx))
        print(f"{name:>22}: spearman {sp:+.3f}  pearson(log) {pe:+.3f}  tail-mean {tb[0]:.4f} vs body-mean {tb[1]:.4f}  top20-retrieval {hits}/20")
        out["predictors"][name] = {"spearman": sp, "pearson_log": pe,
                                   "tail_mean": tb[0], "body_mean": tb[1], "top20_hits": hits}

    print(f"\n=== difficulty predictors vs index-keyed per-net MSE (n={N_NETS}) ===")
    for t in TAUS:
        report(f"kink_frac|a|<{t}", kink_mean[t])
    for t in TAUS:
        report(f"kink_late|a|<{t}", kink_late[t])
    report("state_atypicality", atyp)
    # combined: atypicality + best kink (rank-average)
    comb = (np.argsort(np.argsort(kink_mean[1.0])) + np.argsort(np.argsort(atyp))) / 2.0
    report("rank_avg(kink1,atyp)", comb)

    # does the state-keyed improvement track the same predictors?
    imp = np.log(e_idx / e_st)
    print("\n=== same predictors vs state-keyed improvement log(e_idx/e_st) ===")
    for name, v in (("kink_frac|a|<1", kink_mean[1.0]), ("state_atypicality", atyp)):
        sp = spearman(np.asarray(v), imp)
        print(f"{name:>22}: spearman {sp:+.3f}")
        out["predictors"][name + "_vs_improvement"] = {"spearman": sp}

    out["runtime_s"] = round(time.time() - t0, 1)
    Path(__file__).with_name("kink_fraction_tail_results.json").write_text(json.dumps(out, indent=1))
    print(f"\nsaved kink_fraction_tail_results.json ({time.time()-t0:.0f}s total)")
