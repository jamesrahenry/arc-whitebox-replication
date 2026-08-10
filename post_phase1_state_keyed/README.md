# Post-Phase-1: state-keyed stabilizer (depth-generic refit)

*Written: 2026-08-10 18:55 UTC*

**Provenance: this work was done after the Phase-1 submission deadline (2026-08-10
23:59 UTC selections were already sent) and is not part of any graded submission.**
It is kept in its own folder to stay cleanly separate from the graded-time replication
package in `moment_chain/` and `research/`. The write-up (`../WRITEUP.md`) does not
reference these results.

## What this is

The graded estimator's only depth-32 dependency is `_LC`: 512 doubles — 16 stabilizer
coefficients per layer, looked up by layer index (clamped to row 31 past depth 32).
`chain_state_keyed.py` refits the same 16 correction slots as a function of **measured
per-layer state** instead of index — `q = PR(Σ_pre)/w` (participation-ratio fraction,
computed as tr²/‖·‖²_F, no eigendecomposition), mean/std of `a = μ/σ`, and mean
off-diagonal |ρ| — using the same 40/10 net split, probe seeds, and sequential
fit-on-own-trajectory structure as the deployed fit. 128 parameters replace 512, and no
layer index appears anywhere in the model.

## Results (details in the three `*_results.json`)

- **E1, depth-32 held-out** (`chain_state_keyed.py`): state-keyed 4.74e-6 vs deployed
  index-keyed 5.21e-6 mean final-layer MSE (5/10 per-net wins — parity-plus). The
  index-keyed reference harness reproduces the write-up's 5.2e-6 exactly.
- **E2, depth extrapolation** (`depth_extrap_eval.py`): self-generated He-Gaussian nets
  (std = √(2/fan_in), verified against challenge weights) at depths 48 and 64, MC ground
  truth 4e5 samples. Finding: index-clamping does **not** collapse past depth 32, because
  the chain's state trajectory **saturates** past ~L30 (rank collapsed, slow drift) — the
  last table row stays approximately valid. State-keying matches or betters it (depth 48:
  5.85e-6 vs 8.63e-6; depth 64: parity) with zero fitted data past layer 32. Depth-64
  error is *lower* than depth-32: the saturated regime is effectively low-dimensional.
- **E3, tail robustness** (`tail_robustness_eval.py`): 200 unseen public-split nets,
  truth = official `final_means`. State-keyed 6.92e-6 vs 7.60e-6 (125/200 wins).
  Improvement is 1.06× in the body (p<90) but **1.20× in the p90+ tail**, with
  corr(log difficulty, log improvement) = +0.31. Read: a measurable part of the hard
  tail is "atypical state at a typical layer" — correction-model mismatch that an index
  lookup structurally cannot see and a state lookup partially recovers **at fixed sample
  budget**. This complements keenanpepper's public-50/full-split tail analysis: the tail
  is not pure irreducible variance.

One negative result worth recording: a naive pooled fit (regress all layers at once,
iterate) diverges within two iterations — an independent reconfirmation of the write-up's
§5 finding that corrections must be fitted on the corrected chain's own rolled-forward
trajectory. The sequential structure is load-bearing; only the keying changed.

## Reproduction

Requires the two Hugging Face datasets cached locally (`aicrowd/arc-whestbench-public-2026`,
`keenanpepper/arc-whestbench-higher-moments-2026`); paths are in the script headers.
`port_coefs.b64.txt` (copied here from `../moment_chain/`, byte-identical) is the deployed
index-keyed reference.

```
python chain_state_keyed.py 40 10 4096 10 4      # fit + E1  (~15 min CPU)
python depth_extrap_eval.py 6 400000 48 64        # E2        (~8 min CPU)
python tail_robustness_eval.py 200 50             # E3        (~50 min CPU)
```
