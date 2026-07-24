# moment_chain/ — Calibrated Moment Chain

*Written: 2026-07-03 15:02 UTC. Updated: 2026-07-10 18:22 UTC.*
*Status: PARKED at the portable-refit line (held-out raw ~5.2e-6 fresh-scored 7.99e-6, #314695
graded 5.89e-6) — all reopen axes tried so far (nonlinear heads, covariance-eigenbasis
corrections) are closed as negative. See "Results ledger" below for both.*

Goal: an analytic (mean, covariance) propagation chain accurate enough at depth 32 to score
near the 0.10 multiplier floor. keenanpepper (#1, raw 1.47e-6 / mult 0.116) almost certainly
runs something in this family; his public per-layer moment atlas
(`keenanpepper/arc-whestbench-higher-moments-2026`, 1,000 full-split nets, pre+post moments
per layer at n=1e8) is what makes calibration possible.

Foundation: ARC's own kprop (`alignment-research-center/mlp_cumulant_propagation`,
arxiv 2605.05179), cloned into the session scratchpad and driven with real challenge weights.
Env: `uv sync` in the kprop clone; scripts here expect to run from that repo root with
`uv run python <script>` (they import `mlp_kprop` and read the HF caches).

## Results ledger (all held-out unless noted)

| Experiment | Script | Result |
|---|---|---|
| kprop out of the box, depth 32 | `kprop_depth32.py` | k=2: 6.8e-5 stable; k=3: 3.7e-5 at 150× compute |
| One-step vs full-chain closure error | `kprop_drift.py` | one-step@L32 = 1.16e-6 (2nd-order info sufficient); full chain 6.0e-5 (52×) |
| Which component drifts | `chain_reset.py` | reset-mean-to-truth → 1.64e-6; resetting variances/covariance alone HURTS (compensating errors) |
| Edgeworth ceiling (true marginal cumulants) | `edgeworth_ceiling.py` | per-step mean bias 2.7e-6 → κ3: 3.4e-7 → κ3+κ4: 1.5e-8 |
| Naive in-chain Edgeworth | `chain_corrected.py`, `chain_v2.py` | WORSE than plain (8.8e-5) — corrections break kprop's internal error compensation |
| K2-step corrections, derived | `k2_step_v2.py` | diag (E[relu²]): 4.7e-6→3.4e-9 closed form; off-diag: R²=0.954, fitted coef 1.0038 ≈ theory 1 |
| Learned stabilizer v3 (DAgger-style per-layer fits on the chain's own trajectories) | `chain_v3_stabilizer.py` | 15 train/5 val: 8.5e-5 → 1.07e-5 |
| Stabilizer v4 (richer features, 40 train/10 val) | `chain_v4_stabilizer.py` | probe: 6.52e-6; true cumulants: 4.36e-6; train≈val (capacity-limited, not overfit) |
| Sobol probe (same N) | `chain_v4_stabilizer.py sobol` | NEGATIVE: 8.16e-6 — QMC doesn't help higher central moments |
| Stabilizer v5 (probe 8192, +M31/M22/rho features, 2 passes) | `chain_v5_stabilizer.py` | 5.49e-6 (train 4.56e-6). Pass 2 redundant by construction (same features refit on same states). PLATEAU → parked |
| Portable Hermite-step refit (K=10) | `chain_port_refit.py` | 5.21e-6 (beats kprop-based v4) — basis of graded #314695 (raw 5.89e-6, adj 9.97e-7, mult 0.169) |
| Nonlinear (quadratic) heads + data scaling | `chain_v6_nonlinear.py` | quad@40: 6.40e-6 (overfits); lin@96 vs quad@96: 7.52e-6 vs 7.46e-6 (tied, same val nets). Plateau is STRUCTURAL — reopen axis closed |
| Eigenbasis-parameterized off-diag correction (rank-32 term reconstructed from the probe's own κ3/κ4 projected onto Spre's top eigenvectors), added alongside T1/T1·ρ | `chain_v7_eigenbasis.py` | NEGATIVE (2026-07-10): at matched N=4096 probe, 5.60e-6 vs base 5.21e-6 (paired diff −3.9e-7±5.3e-7 SEM, n=10); at N=16384 (probe noise ~4× lower) 4.50e-6 vs base 3.99e-6 (paired diff −5.1e-7±2.7e-7 SEM) — effect gets *more* negative as probe noise falls, ruling out "just needs a quieter probe." Same features alone (dropping T1/T1·ρ entirely): 6.02e-5, ~15× worse than base — not a collinearity artifact, the naive rank-k reconstruction just isn't a valid correction term. Reopen axis closed |

## Key insights

1. **Second-order state suffices at depth 32** — the one-step closure given true (mean, cov)
   is 1.16e-6 at L32. The depth problem is error *dynamics*, not physics. (Kills the old
   "K3 physics floor ~2e-5" claim, which conflated closure order with propagation drift.)
2. **kprop's errors mutually compensate** (covariance inflation offsets mean bias through the
   closure). Injecting physically-correct per-term fixes breaks the compensation and makes
   the chain worse. Corrections must be *fitted on the chain's own rolled-forward states*
   (sequential/DAgger fitting) so compounding is in the training signal.
3. **Cheap MC probe supplies cumulants**: corrections are small terms, so N≈4096 probe
   (~2% of FLOP budget) estimates κ3/κ4/k_iij accurately enough; probe noise currently costs
   1.5× (6.52e-6 vs 4.36e-6 with true cumulants). The probe CANNOT replace σ or K2 wholesale
   (2%-noise → 10× too coarse); precision low moments must come from the chain.
4. **Current limit is the correction family's capacity** (linear per-neuron features; one/two
   scalars per layer off-diagonal): train error ≈ val error ≈ 4.4-6.5e-6.

## Next candidates (in priority order)

- ~~Scrambled-Sobol probe~~ — NEGATIVE (2026-07-03): 8.16e-6 vs 6.52e-6 MC at same N=4096.
  QMC helps means, not higher central moments; keep the plain MC probe.
- ~~Nonlinear (quadratic) per-layer heads~~ — NEGATIVE (2026-07-08): tied with linear at
  96 nets; structural plateau, not a capacity limit.
- ~~K2 corrections in eigenbasis / low-rank form~~ — NEGATIVE (2026-07-10): tested as an
  additive rank-32 term reconstructed from probe-projected κ3/κ4; worse both added to and
  in place of the existing T1/T1·ρ features (`chain_v7_eigenbasis.py`). Doesn't rule out
  a smarter eigenbasis parameterization (this one had no closure-derived grounding, unlike
  T1), but the naive form is closed.
- Two-pass refit (stabilize, re-roll, refit residuals).
- FLOP audit + fnp port once raw ≤ ~2.4e-6 (beats current graded at mult ~0.13) —
  the K2 chain closed forms (bivariate relu moments) must be reimplemented grader-side;
  budget est: chain ~2-3% + probe ~2% + corrections ~1% → mult ~0.10-0.13.

## Deployment sketch

predict(): probe forward (Sobol N≈4096, reusing our cached-uniform machinery) → per-layer
κ3/κ4/k_iij; then 32 chain steps in fnp: linear K1/K2 maps (matmuls), bivariate Gaussian
relu closure (arccos closed form), plus baked per-layer stabilizer coefficients
(`stabilizer_coefs_v4.npy`, ~12 numbers/layer) applied to probe features. All constants
embedded in estimator.py like the Sobol tables.
