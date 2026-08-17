# Analytic vs sampling: the (width, depth) crossover map

*2026-08-17. Answers the Phase-1 discussion question: "Wu et al. beat sampling
at sufficient width to depth 12; I lose at depth 32. Whether that crossover is
a width effect, a depth effect, or a depth/width effect is the measurement I'd
most like to see someone do."*

**Setup.** Uncorrected k=2 Hermite/Mehler moment chain (zero fitted
parameters — the analytic *floor*, not a tuned estimator) vs plain Monte
Carlo, both estimating final-layer post-ReLU per-neuron means on fresh
He-Gaussian challenge-spec nets. Ground truth: MC at N = 2×10⁶ per net.
12 nets per cell.

**FLOP convention** (the one contestable choice, so it's up front): chain ≈
4·d·w³ (covariance propagation dominates), one MC sample ≈ 2·d·w² → the
FLOP-matched MC budget is **n = 2·w samples**. A 10× budget arm is included
in `results.json` as a robustness band.

**Result.** Ratio = analytic MSE / matched-MC MSE (< 1 ⇒ analytic wins):

| | w=64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|
| d=4 | 0.11 | 0.05 | 0.02 | 0.01 | 0.006 |
| d=8 | 0.49 | 0.21 | 0.11 | 0.05 | 0.03 |
| d=12 | 0.61 | 0.60 | 0.24 | 0.14 | 0.07 |
| d=16 | 0.64 | 0.83 | 0.37 | 0.21 | 0.12 |
| d=24 | 1.36 | 0.90 | 0.41 | 0.47 | 0.19 |
| d=32 | 2.28 | 0.56 | 0.66 | 0.67 | 0.37 |
| d=48 | 4.42 | 0.85 | 1.36 | 0.82 | 0.48 |

**Answer: both effects are real; width dominates.** At fixed depth the ratio
improves roughly linearly in width; at fixed width it degrades with depth.
The crossover depth d*(w) is ≈ 20 at w=64 and beyond the grid edge (d=48) for
w ≥ 128 — with the caveat that deep cells at w ≥ 128 sit in a *parity band*
(ratios 0.4–1.4) where 12-net noise picks the winner (hence the non-monotone
d=48 row).

**The budget convention matters more than the contour**: at 10× the chain's
FLOPs, plain MC wins every deep cell by 5–15× (see `results.json`). The
analytic advantage lives near strict FLOP parity. And this is the floor
version of the question: fitted/stabilized corrections move the contour
toward analytic; QMC moves it toward sampling.

**Rerun**: `python crossover_map.py` (numpy required; torch+CUDA used for
ground truth if available, ~1h on a laptop GPU, longer on CPU).
