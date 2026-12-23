# Full K3 Carrier Follow-Up

## Purpose

`keenanpepper/whest-k3-tensors-2026` supplies full post-ReLU third-central-moment
tensors for official challenge MLP IDs 800-809. The original higher-moments atlas
omits these strictly-distinct-index terms. This experiment asks a narrow question:

> Can a compact, fixed-form carrier retain enough real K3 signal to predict its
> next-layer weight contraction?

This is a mechanism test, not a submission method. A positive result is required
before designing a portable carrier or using any result to train on disjoint data.

## Provenance

The dataset card states that each `k3t_mlp{id}_{A|B}.npz` contains a full
`(32, 256, 256, 256)` post-activation K3 tensor for one official challenge MLP.
The A and B files are independent `N=1e8` Monte Carlo streams. IDs 800-809 were
published as an external analysis artifact, not obtained from a private evaluator.

The artifacts are large: approximately 2.2 GB per file and 43.3 GB in total.
`full_k3_carrier_eval.py` downloads only one ID's A/B pair at a time, defaults to
`/tmp/k3-carrier-cache`, and deletes neither file automatically. Do not download
the entire dataset into this repository or its Hugging Face cache without enough
storage.

## Leakage Policy

IDs 800-809 are a permanently locked **mechanistic test set**.

- Do not fit coefficients, rank choices, source terms, calibration constants, or
  submission variants on their aggregate result.
- Do not use their challenge targets to select an estimator submission.
- Use the A/B pair only for cross-seed, noise-aware carrier measurements.
- Any later trainable carrier must be derived without these IDs and evaluated here
  exactly once as an external test.

The script contains no fitting path. It reports per-ID/per-layer metrics and does
not emit estimator constants.

## Measurements

For a selected post-ReLU layer `l`, let `T_A` and `T_B` be the independent full K3
estimates and let `U_r` contain the top-r eigenvectors of the published post-ReLU
covariance.

1. **Cross-seed signal:** `dot(T_A, T_B)` estimates K3 signal energy without the
   positive self-noise bias of `dot(T_A, T_A)`.
2. **Covariance carrier retention:** project both tensors onto
   `U_r x U_r x U_r`. The ratio
   `dot(core_A, core_B) / dot(T_A, T_B)` is the noise-aware fraction of K3 energy
   retained by the carrier.
3. **Downstream utility:** contract both full tensors through the real next-layer
   weight matrix on a deterministic small output block. Compare the projected-core
   contraction against the corresponding independent-stream full contraction.
   This tests the relevant linear K3 transport, rather than tensor cosine alone.

The baseline uses the covariance eigenspace because the earlier `chain_v7_eigenbasis.py`
experiment tested only a noisy probe reconstruction in that basis. This full-tensor
test can close or justify that basis before trying a more expensive data-adaptive
carrier.

## Promotion Gate

Do not build a grader estimator from this work unless all are true on locked IDs:

1. A compact rank at or below 64 retains a substantial, reproducible cross-seed
   signal fraction.
2. It materially improves downstream contraction agreement over the current
   pairwise/probe baseline (which must be evaluated separately on the same locked
   IDs without fitting).
3. The carrier has a derivation from the Gaussian-closure correction, not merely a
   tensor reconstruction score.
4. The resulting algorithm has a separate FLOP and wall-time audit below the
   challenge multiplier floor.

Until then, this is research evidence only.

## Initial Readout

The first streamed locked-set run used IDs 800 and 801, post-ReLU layer 8, and
an exact 8-output next-layer contraction. It is a sanity check, not an aggregate
claim: both IDs were published specifically for this analysis and must remain
excluded from all fitting.

| rank | mean K3 signal retained | mean downstream signal retained |
|---:|---:|---:|
| 8 | 47.5% | 30.2% |
| 16 | 62.5% | 55.6% |
| 32 | 75.8% | 76.1% |
| 64 | 88.6% | 91.0% |

Independent A/B full-contraction disagreement was only `6.5e-6` and `1.6e-5`
relative squared error, respectively, so these retention numbers are not visibly
dominated by the published tensor's MC noise. The rank-32/64 retention is a real
positive compressibility signal. It does **not** establish a closure-derived
correction, final-mean benefit, or a budget-feasible implementation. The remaining
eight IDs and a spread of depths must be measured before changing the promotion
gate's status.

### Closure-Utility Gate

Retention alone is insufficient. The evaluator now also uses the published exact
post-ReLU mean/covariance at layer `l`, maps K3 through the real next weight
matrix, and applies the same first-order marginal Edgeworth mean term used by the
moment-chain family. It reports the local next-layer mean MSE for:

1. Gaussian closure;
2. full K3 from each independent stream;
3. a K3 correction restricted to the `iij`/`iii` planes already present in the
   original atlas; and
4. projected full-K3 carriers.

On locked ID 800 at layer 8 and the fixed eight-output block, Gaussian closure
was `1.836e-6`. The full-K3 correction was `1.125e-6`/`1.129e-6` on A/B. The
pair-plane-only correction was `2.810e-6`/`2.807e-6`, so it is both materially
different from full K3 (relative correction error `1.19`) and harmful here.
The rank-32 carrier reached `7.004e-7`; its advantage over the unregularized
full first-order correction is a truncation effect to reproduce on more IDs, not
evidence that it contains more signal.

This establishes that the previously missing strictly-distinct K3 bulk can affect
the next ReLU mean in a way the old pairwise atlas cannot represent. It remains a
single-ID local-closure result, not a final-layer or submission result.

The same closure measurement on IDs 801-802 gives a consistent direction. Mean
MSE over those two locked IDs is: Gaussian `5.185e-6`, pair-plane `2.051e-6`,
full K3 `1.129e-6`, and rank-32 carrier `1.433e-6`. Thus the old atlas planes
are useful on these IDs but leave a material residual; the full K3 bulk removes
more of it. This remains preliminary (`n=2` for the aggregate) and must be
extended without changing carrier ranks or formulae.

The fixed protocol has since reached IDs 800-804 (`n=5`) at layer 8. Mean MSE is
Gaussian `5.485e-6`, pair-plane `1.678e-6`, full K3 `8.575e-7`, rank-32
`1.462e-6`, and rank-64 `1.018e-6`. This is a stable one-step result: the full
strictly-distinct bulk improves beyond the old planes on every measured ID, while
rank 64 captures most of that benefit. It is still not a recurrent-chain result.

### Depth Gate

ID 806 was evaluated at fixed layers 2, 8, 16, 24, and 30 without changing the
formula. Full K3 improves the local one-step mean at every sampled depth. Carrier
compressibility is strongly depth-dependent: rank 64 retains 59.5% of K3 signal
at layer 2, 90.1% at layer 8, then 99.6%, 100.0%, and 100.0% at layers 16, 24,
and 30. The practical implication is not a universal rank-32 carrier. Any future
carrier must allocate more state at early layers and can compress much more
aggressively after the distribution has evolved through depth.

At layer 16, full K3 reduces the local mean MSE from `1.610e-6` to `5.57e-8`;
at layer 30 it reduces `5.408e-6` to `6.26e-8`. These are oracle-state local
closure measurements, so they establish available signal rather than a recurrent
estimator score.

### Completed Locked Layer-8 Sweep

The layer-8 protocol is complete across all published IDs 800-809. The reports
are intentionally split by streamed batch, but the aggregate below joins the
unchanged per-ID records. Mean local MSE over all ten IDs is Gaussian `3.795e-6`,
pair-plane `2.128e-6`, full K3 `8.779e-7`, rank-32 `1.276e-6`, and rank-64
`1.049e-6`. Full K3 and rank 64 improve over Gaussian closure on **10/10** IDs.

At rank 64, mean cross-seed K3 retention is 90.1% and mean downstream
next-weight-contraction retention is 89.7%. This is the completed evidence that
the low-rank carrier gate passes for this depth. It does not authorize use of
these IDs for fitting or select a deployment rank: carrier construction must use
disjoint data and return here for a one-time external test.

The depth pattern replicated on a second locked MLP (ID 808). Rank-64 K3
retention for IDs 806/808 is respectively 59.5%/60.0% at layer 2,
90.1%/89.9% at layer 8, 99.6%/99.0% at layer 16, and effectively 100% from
layer 24 onward. The carrier design implication is now reproducible: do not use
a fixed low rank at early depth; use a large early carrier, rank 64 around layer
8, and permit aggressive late compression. This is a design constraint for
disjoint-data derivation, not a rank schedule calibrated for submission.

## Analytic Source Gate

`analytic_k3_source_gate.py` evaluates the existing factorized `(1,1,2)` Hermite
source from the v5 CP chain using **published true mean/covariance only**. It
compares its next-weight K3 transport with full locked K3. This isolates whether
the analytic source itself has the right bulk direction before adding recurrence,
pair planes, or learned calibration. It has no coefficient-fitting path.

Initial locked results reject the bare local source as a deployment candidate.
On IDs 801-803 at layer 8, its mean cosine with true next-weight K3 is 0.583;
even after an oracle per-ID scalar its mean relative squared transport error is
0.660. The required scale ranges from 0.219 to 0.276 (ID 800: 0.516), so there
is no population scalar profile. The source is directionally relevant, but the
full carrier must include its exact pair-plane and transmitted-origin components.
Do not add a scaled `(1,1,2)` source to a submission chain.

**Correction (2026-07-19): two bugs found while building the combined-carrier
follow-up below, both now fixed.**

1. `cp_source_transport`'s first- and second-order Hermite coefficients were
   `a1 = Phi(alpha)`, `a2 = phi(alpha)/2` — missing a per-neuron `std` factor
   (the correct closed forms, confirmed against independent Gauss-Hermite
   quadrature matching `research/arc/v4_hermite_prototype.py`/`v5_chain.py`
   bit-for-bit, are `a1 = std*Phi(alpha)`, `a2 = std*phi(alpha)/2`).
2. More consequentially, the script fed `data["mu"][layer]`/`data["Sig"][layer]`
   directly into the Hermite-source formula as if they were the ReLU's PRE-ReLU
   input. They are not: `full_k3_carrier_eval.closure_metrics` already
   establishes (by mapping them *forward* through `weights[layer+1]`) that
   these are layer `layer`'s own POST-ReLU stats -- the *output* of the ReLU
   this source is supposed to model, not its input. The correct pre-ReLU-`layer`
   input is layer `layer-1`'s post-ReLU stats mapped through `weights[layer]`
   (now `analytic_k3_source_gate.pre_relu_stats`).

Bug 2 was caught, not assumed: the first version of the combined-carrier test
below showed transmitted older origins *growing* in magnitude and *decorrelating*
from truth as they aged (one case dropped from cosine 0.78 fresh to 0.27
combined) -- the opposite of the `research/arc/v5_chain.py`-documented `~g^3`
per-hop decay. That symptom traced back to bug 2. A Gaussian-closure-mean
sanity check (`relu_gaussian_mean` fed the corrected pre-ReLU stats, compared
to the true post-ReLU mean) now lands at MSE `3.8e-6`-`6.5e-6` for every one of
the 10 IDs -- squarely inside this repo's own established Gaussian-closure
quality range -- confirming the fix. All numbers in this section and the one
below are superseded; see the corrected readouts immediately following each.

## GPU-Host Batch Completion (2026-07-17 22:26 UTC)

*Ran on an external GPU host via Prefect deployment `arc-k3-locked-eval`
(flow run `wonderous-stories`, MLflow experiment `arc-whitebox-k3`, run
`k3-locked-eval`). CPU/RAM/disk-bound — the GPU was idle; the host was used
only for its RAM and the ~250 GB cache. 15m 42s wall. Results JSONs pulled
back to `moment_chain/`: `full_k3_carrier_results.json` (layer 8, all IDs),
`full_k3_depth_grid_results.json` (depth grid, all IDs),
`analytic_k3_source_gate_results.json`.*

**Layer-8 sweep reproduced with no drift.** Re-running the frozen layer-8
protocol over all ten IDs on the GPU host reproduces the earlier
batch-by-batch laptop aggregates to reported precision: mean local MSE
Gaussian `3.795e-6`, pair-plane `2.127e-6`, full K3 `8.775e-7`, rank-32
`1.276e-6`, rank-64 `1.049e-6`; rank-64 retention 90.1% (K3) / 89.7%
(downstream). This is a clean single-host confirmation of the split-batch
numbers above, not new signal.

**Depth grid completed across all ten IDs** (layers 0,1,2,4,8,12,16,20,24,28,30
— supersedes the earlier 806/808-only readout). Rank-64 K3 retention rises
monotonically with depth, mean over 10 IDs: 25.0% (L0), 48.3% (L1), 60.4%
(L2), 74.6% (L4), 90.1% (L8), 96.7% (L12), 99.0% (L16), then ≥99.5% through
L30. Full K3 beats Gaussian closure on the local one-step mean on **10/10**
IDs through L8, and on the large majority of IDs at every layer through L30
(L12 9/10, L16 10/10, L20 9/10, L24 9/10, L28 9/10, L30 7/10). The exceptions
are all at L12 and deeper (ID 807 at L12, ID 804 at L20, ID 803 at L24, ID 808
at L28, and IDs 800/805/808 at L30), where the true one-step residual is
already close to zero and the correction is instead dominated by MC sampling
noise in the tensor estimate — the A/B streams still agree to 4-5 digits in
these cases, so it is not cross-seed disagreement, but a noisy correction
overshooting a near-zero target. The aggregate mean-MSE figures above are not
affected by this (they are dominated by the shallower layers where full K3's
advantage is large), but the qualitative claim is a strong-majority result past
L8, not a universal one. The carrier-design implication earlier inferred from
two MLPs still holds as a population result: allocate a large carrier at early
layers, ~rank-64 around layer 8, and compress aggressively past the mid-stack.
This is a disjoint-data design constraint, not a submission rank schedule.

**Source gate extended to all ten IDs** (was 801-803). At layer 8, the bare
`(1,1,2)` source's mean cosine with true next-weight K3 is 0.635 (range
0.535-0.786); after an oracle per-ID scalar the mean relative squared
transport error is still 0.590 (range 0.382-0.713), and the required scale
spans 0.219-0.516 with no population profile. The n=10 result confirms the
earlier n=3 rejection: the bare local source is directionally relevant but
insufficient alone — the full carrier must carry its exact pair-plane and
transmitted-origin components. Do not add a scaled `(1,1,2)` source to a
submission chain.

**Corrected n=10 readout (2026-07-19), both bugs fixed.** Re-running the
identical no-fit protocol with the corrected `a1`/`a2` *and* the corrected
pre-ReLU-layer input gives: mean cosine `0.595` (range `0.497`-`0.766`,
slightly *below* the old buggy mean of `0.635`), mean oracle-scaled relative
error `0.639` (range `0.413`-`0.753`, slightly worse than the old `0.590`),
and required scale `1.149`-`2.963` (mean `1.906`, stdev `0.577`, CV ~30% --
tighter than the old buggy scale's ~80% CV, but still not a population
constant). An intermediate readout with only the `std`-factor fixed (not the
pre-ReLU one) briefly showed a much rosier picture (cosine `0.782`); that
number was itself wrong and is superseded here. Net effect of both fixes
together: the original rejection of the bare `(1,1,2)` source as a deployment
candidate holds, and if anything strengthens slightly. Do not add a scaled
`(1,1,2)` source to a submission chain -- unchanged. See the combined-carrier
result below for the actual positive finding from this line of work.

**Status.** This completes batch steps 1-3 of the GPU Host Plan below
(cache + layer-8 reproduction + depth grid) plus the bare-source gate
extension. The promotion gate is unchanged — no fitting occurred on the locked
IDs. Step 2 of the Next Derivation Boundary below (combined `H/G/P/Q` carrier
vs. locked tensors) has now been run; see the result there.

## Next Derivation Boundary

The evidence now supports one bounded next phase:

1. Start from the existing v5 CP state `H/G/P/Q`, not a new learned tensor.
2. Retain the local `(1,1,2)` source, exact pair planes, and transmitted origins
   together; compare their combined transported K3 with the locked full tensors.
3. Use the full tensors only for external evaluation. Any calibration must come
   from an analytic identity or a separate non-overlapping source of data.
4. Require a fixed-form combined carrier to materially exceed the local-source
   cosine before attempting recurrent closure feedback.

This prevents a misleading shortcut: full K3 is valuable and compressible, but
the simplest local CP source is not a sufficient representation of it.

### Combined-Carrier Result (2026-07-19)

`full_k3_combined_source_gate.py` implements step 2: at a target layer, it
rebuilds the local `(1,1,2)` source, exact pair planes, *and* a window of 3
transmitted older origins (`research/arc/v5_chain.py`'s own `H/G/P/Q` state and
window default), fed entirely from published pre-ReLU statistics -- no access
to the locked K3 tensors in its construction, no fitting. Run at layer 8,
window 3, across all 10 locked IDs (after both bugs above were fixed and the
Gaussian-closure-mean sanity check confirmed on every ID):

| | mean cosine to truth | range | mean oracle-scaled rel. error | range |
|---|---:|---:|---:|---:|
| bare local source (H/G only + pair-plane/m3 at the fresh origin) | 0.535 | 0.400-0.719 | 0.705 | 0.484-0.840 |
| combined (+ window-3 transmitted origins) | **0.829** | 0.737-0.897 | **0.311** | 0.196-0.456 |

The combined carrier beats the local-only source on **10/10** IDs, by a wide
and consistent margin. The oracle scale needed is also far more stable than
anything seen in the bare-source gate: `1.32`-`1.74` (mean `1.52`, stdev
`0.168`, CV ~11%). This is a materially different result from the local-source
finding above -- the (1,1,2) term alone is a poor K3 proxy, but the same term
plus its own exact pair-plane correction plus the transmitted contributions of
the 2 preceding origins, still built from nothing but published mean/covariance
and the true weights, tracks the true locked K3 closely and consistently.

Against the Promotion Gate: this clears criterion 1 (a fixed-form carrier
derived from Gaussian-closure correction, not a tensor-reconstruction score,
materially exceeds the bare local-source cosine -- 0.829 vs. 0.535, 10/10 IDs).
Criteria 2-4 below settle the rest -- and the gate does not clear.

### Criterion 2 (2026-07-20): vs. the actual submitted estimator, not the old atlas

`estimator_chain.py` (#314695, currently graded) is **not** the `v5_chain.py`
H/G/P/Q window carrier this whole line of work has been testing. It MC-probes
per-layer `k3`/`k4` cumulants (N=4096, standard-normal input through the true
weights -- no oracle stats), applies a `K_H=10` univariate Hermite ReLU
closure, and blends 8 engineered mean features through 512 DAgger-fit
coefficients (`_LC`). It has no explicit multi-layer window at all.

`estimator_baseline_gate.py` imports the real `estimator_chain` module (its
`flopscope`/`whestbench` dependencies are grader-only and not installed here,
so the script installs minimal stand-ins in `sys.modules` rather than
hand-transcribing the formulas) and reproduces its layer-9 mean correction,
oracle-fed the same true pre-ReLU-9 stats as the combined-carrier gate, across
all 10 locked IDs. Its Gaussian-only baseline reproduces
`full_k3_carrier_results.json`'s own Gaussian-closure MSE to 12 significant
figures (`1.836263249722174e-6` vs. `1.8362632497225088e-6` on ID 800) --
strong cross-validation that both scripts' pre/post-ReLU bookkeeping agree.

| | mean one-step MSE |
|---|---:|
| Gaussian closure | 3.795e-6 |
| bare local source | 3.173e-6 |
| combined carrier (window-3) | 1.906e-6 |
| **estimator_chain.py's own correction** | **4.469e-7** |

The submitted estimator's own correction beats the combined carrier on
**10/10** IDs, by ~4.3x on the mean. This is not a contradiction of the K3
reconstruction quality above -- it is a reminder that reconstructing K3 well is
not the same as correcting the mean well. The submitted estimator blends K3
*and* K4 *and* several other DAgger-fit features through a richer formula; the
combined carrier's (very good) K3 estimate is only ever fed through the crude
single-term first-order Edgeworth correction (`relu_k3_edgeworth_correction`)
used throughout this gate series. Criterion 2 does not clear.

### Criterion 3 (2026-07-20): does it survive self-propagated (non-oracle) stats?

Every combined-carrier number above used the locked IDs' own published exact
pre-ReLU statistics as construction input -- permitted under the leakage
policy (nothing is fit), but not something a real submission has for an
arbitrary challenge net. `combined_carrier_selfprop_check.py` replaces that
oracle input with a plain, no-feedback Gaussian-closure self-propagation (mean
via `relu_gaussian_mean`, covariance via the same Mehler series used
throughout this work, both validated against already-trusted values before
running) starting from a standard-normal input at layer 0, using only the true
weights -- nothing else.

| | oracle-fed | self-propagated |
|---|---:|---:|
| combined carrier, mean cosine | 0.829 | 0.745 |
| bare local source, mean cosine | 0.535 | 0.444 |

The propagation itself is accurate at this depth (pre-ReLU-8 mean relative
error `2e-5`-`4e-5` across all 10 IDs), yet the K3 construction's cosine still
drops by ~10% relative -- third-order structure is far more sensitive to small
upstream errors than the mean is, as expected. The combined carrier's
advantage over the bare local source survives intact: **10/10** IDs, similar
margin (0.745 vs. 0.444) to the oracle-fed case. Criterion 3's concern (is the
result an artifact of "free" oracle access) is answered no -- but this doesn't
rescue criterion 2, since even the *oracle-fed, best-case* combined carrier
already lost there.

### Criterion 4 (2026-07-20): FLOP/wall-time audit

Analytical FLOP count (2 FLOPs/FMA, `2*W^3` per `W`x`W` matmul, `W=256`) of
`make_origin` (2 full matmuls: `G=Wn@M`, `Q=Wn@D2c.T`) and `transmit_origin`
(4 full matmuls, one per `H`/`G`/`P`/`Q`), the two operations that dominate the
window-3 chain (everything else is `O(W^2)`, under 2% of the total):

- 32 origin creations x `6.7e7` = `2.15e9`
- ~64 transmission hops (each origin transmitted ~`window-1`=2 times before
  aging out of the window) x `1.34e8` = `8.59e9`
- **Total: ~1.07e10 FLOPs** for the full depth-32, window-3 chain.

For context: `estimator_chain.py`'s own cost is dominated by its N=4096 MC
probe's forward pass (`~1.72e10`) plus its `(mu, Sig)` propagation (`~2.15e9`),
total `~1.93e10`. Adding the combined carrier on top would raise total FLOPs by
**~56%**. That's real but not exotic -- three orders of magnitude below the
K=4 territory already ruled out in `ARC_RESEARCH_PROGRAM.md` (`4.7e12`-`3.7e13`,
70x-541x over budget), and the same order of magnitude as what's already being
spent. An unoptimized numpy port of the window-3 chain runs ~4.4s/net
(`32x19.4ms` creation + `64x59.2ms` transmission); this repo's own history
(v6.1->v6.3, "10x wall-time speedup") shows that hitting the actual wall-time
floor from a naive port is itself a multi-iteration optimization effort, not
a given.

Criterion 4 is technically survivable (~56% more FLOPs, not obviously fatal to
the multiplier) but moot: criterion 2 already showed the resulting correction
is *worse*, not better, than what's deployed. Spending ~56% more compute for a
~4.3x worse correction is a strictly dominated trade regardless of the exact
FLOP-to-multiplier mapping.

### Verdict

The promotion gate does not clear. This is not a failure of the K3
reconstruction -- the combined carrier's cosine-to-truth (0.83 oracle-fed,
0.75 self-propagated) is a genuinely good, verified result, and a real
improvement over the old pairwise atlas. But "good K3" and "good mean
correction" are different questions, and the currently deployed estimator's
richer, DAgger-fit, K3+K4+more correction already extracts more value from
its own (cheaper, MC-probed) K3/K4 estimates than this analytic carrier
extracts from a substantially better K3 reconstruction, fed through a cruder
formula. Don't add the combined carrier to a submission.

### The blend-in question, answered (2026-07-21)

The above left one open thread: could this carrier's K3 be blended *into*
`estimator_chain.py`'s existing correction rather than substituted around it?
`estimator_k3_substitution_test.py` answers it, and first had to correct a
misreading: `dm`'s features (`fm`) already include a K3-based Edgeworth term,
`cm3 = -(k3/6)*(a*pa/var)` -- identical in form to `relu_k3_edgeworth_correction`
-- built from `k3s[l]`, an MC probe (N=4096) of the *true* marginal third
cumulant. That probe is a real forward simulation through every preceding
layer, not truncated to any window, so `estimator_chain.py` is not "missing
K3" -- it has a noisy, untruncated estimate of it, not a clean, window-limited
one. (`kiij`, the pair-plane cumulant, *is* probed but used only for the
covariance path, never the mean -- a real but separate gap not addressed here.)

The clean test: hold `Am`/`Av`/`Ao` fixed (no refitting) and substitute three
different `k3` sources into the *same* formula, on all 10 locked IDs, full
256-neuron width:

| `k3` source | mean one-step MSE | mean rel. error vs. true k3 |
|---|---:|---:|
| Gaussian only (no correction) | 4.240e-6 | -- |
| MC probe, N=4096 (as deployed) | 3.618e-7 | 3.2% |
| oracle-exact (upper bound) | **1.065e-7** | 0% |
| this carrier's window-3 analytic estimate | 1.615e-6 | 42.6% |

Two findings, both clean 10/10-ID results:

1. **There is real headroom.** A noise-free `k3` would cut the deployed
   formula's MSE by ~3.4x (3.618e-7 -> 1.065e-7), holding the fitted
   coefficients fixed. The MC probe's 3.2% relative error is small but not
   negligible against what a better estimate could buy.
2. **This carrier is not that better estimate.** Substituting it makes the
   *same* formula ~4.5x *worse* (3.618e-7 -> 1.615e-6) than the current probe,
   on 10/10 IDs, no exceptions -- worse than Gaussian-plus-current-probe by a
   wide margin. Its 42.6% relative error against the true k3 is over 13x the
   probe's 3.2%. The reason is structural, not a bug: the probe is an unbiased
   simulation of the *entire* history through every prior layer; this carrier
   is capped at a 3-layer window and a 6-term Hermite truncation. Looking good
   on cosine-to-truth (the metric used everywhere above) does not make a
   carrier competitive with a cheap, untruncated Monte Carlo simulation at this
   specific job.

Verdict on the blend-in question: closed, negative. The headroom finding (1)
is real but doesn't point back at this carrier -- exploiting it would mean
reducing the *probe's* noise (more samples, variance reduction, control
variates) or building a carrier that doesn't truncate history at all, neither
of which is what was built here. Nothing from this follow-up belongs in a
submission.

## GPU Host Plan

### Resources

Use a host with at least 24 GB GPU memory, 64 GB system RAM, and 250 GB of free
NVMe storage. The K3 dataset totals 43.3 GB; the disjoint 10k marginal-moment
dataset totals 91.2 GB. The current 4 GB laptop GPU cannot hold an A/B K3 pair
and workspaces safely.

### Execution Order

1. Cache the 20 K3 A/B artifacts locally and validate their IDs and published
   cross-check metadata.
2. Reproduce the frozen layer-8 evaluation over IDs 800-809, then run the fixed
   depth grid `0,1,2,4,8,12,16,20,24,28,30` without changing ranks or formulas.
3. Complete the analytic source gate with the full v5 `H/G/P/Q` carrier: local
   source, exact pair planes, and transmitted origins together. The locked K3
   set remains evaluation-only.
4. Use disjoint data only for any construction or calibration. The 10k dataset
   can validate marginal chain behavior but does not contain full K3; if full-K3
   training is required, generate a separately seeded corpus and pre-register
   train/validation/test partitions.
5. Require the complete fixed carrier to pass transported-K3 and one-step closure
   gates before testing recurrent feedback.
6. Test the recurrent chain on disjoint final-mean data. Stop if it does not beat
   the QMC full-split raw-MSE target before doing any grader port.
7. Only after accuracy passes, port to `fnp`, measure real flopscope FLOPs and
   wall time, then test grader safety.

### Stop Gates

- Stop if the full fixed CP carrier does not materially improve on the bare
  local-source transport result.
- Stop if it cannot improve one-step closure beyond pair-plane information on
  disjoint data.
- Stop if recurrent propagation does not beat QMC expected raw MSE or cannot
  fit near the multiplier floor after wall-time accounting.

## Run

```bash
# One layer and one locked MLP first. Downloads only its A/B pair to /tmp.
uv run python moment_chain/full_k3_carrier_eval.py --ids 800 --layers 8 --ranks 8,16,32,64

# Delete temporary downloads manually after recording results if space is needed.
rm -rf /tmp/k3-carrier-cache
```
