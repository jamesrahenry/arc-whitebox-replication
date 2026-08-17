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

**Result** (ratio = analytic MSE / FLOP-matched-MC MSE; **median over nets**
— per-net MSEs are heavy-tailed (MC max/median 10–22× at depth), so 12-net
mean-based cells are unstable; rows d ≥ 24 use 48 nets/cell with per-net
records in `results.json`, bootstrap CIs reproducible from them):

| | w=64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|
| d=4 | 0.11 | 0.05 | 0.02 | 0.01 | 0.01 |
| d=8 | 0.49 | 0.21 | 0.11 | 0.05 | 0.03 |
| d=12 | 0.61 | 0.60 | 0.24 | 0.14 | 0.07 |
| d=16 | 0.64 | 0.83 | 0.37 | 0.21 | 0.12 |
| d=24 | 2.70 | 1.20 | 0.74 | 0.44 | 0.25 |
| d=32 | 3.24 | 2.68 | **1.04** | 0.64 | 0.34 |
| d=48 | 2.42 | 1.51 | 1.07 | 1.33 | 0.78 |

**Answer: both effects are real; width dominates, monotonically.** The
crossover depth d*(w) rises with width: < 24 at w=64, ≈ 24 at w=128, ≈ 32 at
w=256 (the Phase-1 operating point sits at median parity: 1.04 [0.75, 1.38]
bootstrap 95% CI), 32–48 at w=512, ≥ 48 at w=1024. At fixed width, analytic
error saturates with depth (w=256: 7.3/7.4/7.4 ×10⁻⁵ at d=24/32/48 — the
state-trajectory fixed point) while sampling's per-net tail grows — the
depth-flatness is the strategically important property.

**Scored-game analysis** (`scored_setting.py`): the multiplier floor cannot
rescue either side — a sampler can ride any floor down by using fewer
samples, so the scored winner is decided by per-FLOP parity alone. On
*means*, that's a coin flip at (256, 32) and analytic only at large width.
The quantity that genuinely flips the scored game is **covariance/moment
targets**: sampling a w×w covariance to fixed accuracy needs n ≫ w samples,
while the chain produces it in the same 4dw³ pass.

**Rerun**: `python crossover_map.py` (numpy required; torch+CUDA used for
ground truth if available, ~1h on a laptop GPU, longer on CPU).
