# Trained-network refit: the state-keyed stabilizer on non-random weights

*Written: 2026-08-18 20:22 UTC.*

**Provenance: not part of any graded submission.** This is the "toward
non-random networks" direction the Phase-1 write-up's §8 flags as future
work, measured. The machinery is `../post_phase1_state_keyed/`'s state-keyed
stabilizer, refit on a population of *trained* networks at the challenge's
exact Phase-1 spec (depth-32/width-256 He-Gaussian bias-free ReLU, trained as
classifiers). Fitting code and corpus live in the companion repo
(github.com/jamesrahenry/Model_Zoo_Cartography — `null_baseline/
refit_trained.py`, with `chain_state_keyed.py` vendored from here); the
result JSONs are copied into this folder, fitted coefficients embedded
(`theta_b64`). The weights corpus (`james-ra-henry/MZC-Corpus`, 1,569 nets
with full training provenance) is private until the companion paper posts,
then flips public.

## The headline, for challenge purposes

On **random** nets the uncorrected k=2 chain predicts activation spectra to
3–7% through all 32 layers. On **trained** weights it degrades to 80%+
relative spectrum error by L16 — and the state-keyed correction repairs most
of that, but as a *population object*: fit on one training regime, it does
not transfer to another. The random-weight chain's best role on trained
networks is the analytic null (deviation-from-chain is where the training
signal lives), not the predictor; prediction needs a per-population fit.

## Protocol (stated exactly — the numbers below are validation numbers)

Populations, disjoint by construction: **fit** = 24 nets (GMM classifiers,
C ∈ {2, 5, 25}); **validation** = 16 nets (two C=10 families); **transfer**
= 8 partially-trained C=50 nets, untouched by all fitting and selection.
Sequential DAgger-style fit exactly as in `../post_phase1_state_keyed/`;
damped self-consistency polish iterations are accepted or rejected on the
validation population's final-layer MSE — so validation participates in
model selection (one scalar per iteration), and these are validation
figures, not untouched held-out estimates. The untouched read is the
transfer set.

## Results (per-layer relative spectrum error; JSONs in this folder)

| variant | params | L7 | L15 | L23 | L0 (edge) |
|---|---|---|---|---|---|
| uncorrected chain | 0 | 0.68 | 0.85 | 0.89 | 0.020 |
| state-keyed refit | 128 | 0.058 | 0.086 | 0.123 | 0.171 (harms) |
| + edge indicators [is_first, is_last] | 160 | ≈ same bulk | ≈ same | ≈ same | 0.025 (harm gone) |
| constant-coefficient rung | 16 | ~1.4× repair only | | | |

- **Bulk repair ≈ 7–12×** mid-depth on validation; the 16-parameter rung's
  ~1.4× shows there is no hidden dominant scalar — the state-keying is
  load-bearing.
- **Edges**: the 128-param fit actively hurts L0/L1; two indicator dims fix
  that at zero bulk cost (L31: 0.42 → 0.34).
- **Mixed population** (`refit_mixed_results.json`): one θ fit on
  converged + partial learners together serves both regimes.
- **Transfer (the honest number): mixed-to-negative.** On the untouched
  C=50 partial learners the refit is worse than the uncorrected chain in
  some layers. Corrections are regime-specific — exactly what §8 predicted.

## Files

`refit_trained_results.json` (128p, converged populations) ·
`refit_trained_edge_results.json` (160p) · `refit_const_results.json` (16p
rung) · `refit_mixed_results.json` (M2 mixed-population fit). Each records
its population, config, per-layer metrics, and fitted θ.
