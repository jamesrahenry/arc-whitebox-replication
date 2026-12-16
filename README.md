# arc-whitebox-replication

Replication package for **"Stabilizing Cumulant Propagation at Depth 32: A
Trajectory-Calibrated Moment Chain"** (`WRITEUP.md`), an algorithmic-contribution
submission for the ARC White-Box Estimation Challenge 2026, Phase 1, referencing graded
submission **#314695**. James Henry (jamesrahenry).

Every quantitative claim in the write-up traces to a named script and committed results
file (three marked exceptions, listed in the write-up's Disclosure section). This
repository contains exactly those scripts and results files, copied verbatim from the
private working repository; `PROVENANCE.md` records the snapshot cut and the
pre-registration evidence for the locked-set policy of §4.

## Recognition

*Updated: 2026-12-16 17:55 UTC*

This work received a **$2,000 Community Contribution Prize** in the ARC White-Box
Estimation Challenge 2026, "for publishing experiments and code showing how errors at
different layers can partly cancel." The prize cites the error-cancellation study
([forum](https://discourse.aicrowd.com/t/18097/1), code in this repository), the
survey of participants' estimation techniques
([forum](https://discourse.aicrowd.com/t/18157/1)), and the analytic-vs-sampling
comparison ([forum](https://discourse.aicrowd.com/t/18177/4), `analytic_vs_sampling/`).
See the official
[winners page](https://www.aicrowd.com/challenges/arc-white-box-estimation-challenge-2026/winners).
No Phase 2 write-up was submitted.

## Layout

- `WRITEUP.md` — the document itself, including the 2026-08-04 erratum for the FLOPScope v0.10.0 cost-model repricing and the 2026-08-10 addendum (state-keyed stabilizer; post-deadline results, scripts in `post_phase1_state_keyed/`). Current rendered copy: `Henry_ARC-WhiteBox_Phase1_Writeup_Submission-314695_addendum2-20260813.pdf`; the erratum-only render (`..._erratum-v0100.pdf`) and the original graded-time render (`Henry_ARC-WhiteBox_Phase1_Writeup_Submission-314695.pdf`) are kept byte-identical as records. Forum text: `FORUM_POST.md`, erratum reply: `ERRATUM_POST.md`, addendum reply: `ADDENDUM_POST.md`.
- `moment_chain/` — the graded submission (`estimator_chain.py`), the stabilizer fitting
  and validation scripts, the diagnosis series (§1), the ground-truth K3 test suite (§4)
  with its experiment ledger (`FULL_K3_FOLLOWUP.md`), and per-experiment `*_results.json`.
- `trained_refit/` — the state-keyed stabilizer refit on *trained* networks at the
  Phase-1 spec (the write-up §8's "toward non-random networks", measured): ~7–12×
  validation bulk repair, edge-indicator fix, and the honest transfer failure that
  makes corrections population objects. Companion to the Model_Zoo_Cartography paper;
  fitting code and corpus live there.
- `research/arc/` — the probe-noise decomposition suite (§5), the town-hall measurements
  (§6), the subspace-split probe (§6/§7), and the null-model census scripts cited in §8,
  with results.

## What is deliberately excluded

- **Our sampling-family estimator** (a separate leaderboard entry, not the subject of the
  write-up). Two scripts here (`subspace_split_probe.py`,
  `conditional_final_layer_test.py`) import it for comparison runs and will not execute
  without it; its committed results files are included, and the file is available to the
  challenge organizers on request during the competition.
- Internal strategy and planning documents.

## External dependencies

- The public challenge dataset (`aicrowd/arc-whestbench-public-2026`) and keenanpepper's
  public datasets (`keenanpepper/arc-whestbench-higher-moments-2026`,
  `keenanpepper/whest-k3-tensors-2026`), all on Hugging Face; scripts download or read
  them from the standard HF cache.
- The §8 census scripts additionally depend on the public Rosetta toolchain
  (`jamesrahenry/Rosetta_Tools`, `jamesrahenry/Rosetta_Analysis`) and its concept-pair
  data.
- The §1 diagnosis series was run against ARC's reference implementation
  (`alignment-research-center/mlp_cumulant_propagation`).
- Some scripts stub the grader-only `flopscope`/`whestbench` packages at import time
  (see `estimator_baseline_gate.py`); this is how the graded submission file is imported
  unmodified outside the grader sandbox.

## License

MIT.
