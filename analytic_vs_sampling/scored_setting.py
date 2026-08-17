"""
scored_setting.py — Who wins the SCORED game, as a function of the multiplier
floor and the budget headroom?

Phase-1 scoring: adjusted = MSE × max(floor, FLOPs_used / budget). This script
takes the measured per-net errors (results.json; median statistics — per-net
MSEs are heavy-tailed) and computes the scored winner over a grid of

  floor f ∈ {0.1 (Phase 1), 0.03, 0.01, 0.001, 0}
  headroom M = budget / chain_FLOPs ∈ {1, 10, 100, 1000}

Model per cell (w, d):
  analytic  score_a = med_MSE_a × max(f, 1/M)
            (the chain runs once at 1/M of budget)
  sampling  the sampler picks its sample count n freely up to the budget;
            MC mean-estimator error scales exactly as 1/n from the measured
            FLOP-matched point (n0 = 2w):
            score_s(n) = med_MSE_s × (n0/n) × max(f, n/(n0·M))
            optimal n: ride the floor — n* = f·n0·M (capped at full budget),
            giving score_s = med_MSE_s / (f·M) while n* ≤ n0·M, else
            med_MSE_s / M at full budget.

Caveats stated plainly: 1/n scaling is exact for the mean estimator; the
chain is the k=2 floor (fitted corrections lower MSE_a at ~no FLOP cost);
QMC beats 1/n where applicable (moves things toward sampling).

Usage: python scored_setting.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
res = json.loads((HERE / "results.json").read_text())

FLOORS = [0.1, 0.03, 0.01, 0.001, 0.0]
HEADROOMS = [1, 10, 100, 1000]


def med(cell, key):
    if f"per_net_{key}" in cell:
        return float(np.median(cell[f"per_net_{key}"]))
    return cell[f"mse_{key}" if key == "analytic" else "mse_sampling_matched"]


def winner(cell, f, M):
    mse_a = med(cell, "analytic")
    mse_s = med(cell, "sampling")
    score_a = mse_a * max(f, 1.0 / M)
    if f > 0 and f * M >= 1:
        n_frac = min(f * M, M)          # n*/n0
        score_s = mse_s / n_frac * max(f, n_frac / M)
    else:
        score_s = mse_s / M             # full budget, multiplier 1/M... floor 0
        score_s = mse_s / M * max(f, 1.0)
    return "A" if score_a < score_s else "S", score_a / score_s


def main() -> None:
    for cell_key in ("w256_d32", "w256_d48", "w512_d48", "w1024_d48"):
        cell = res["cells"].get(cell_key)
        if cell is None:
            continue
        print(f"\n== {cell_key} (median MSEs: analytic {med(cell,'analytic'):.2e}, "
              f"matched-MC {med(cell,'sampling'):.2e}) ==")
        hdr = "".join(f"{('M='+str(m)):>12}" for m in HEADROOMS)
        print(f"{'floor':>8}" + hdr)
        for f in FLOORS:
            row = ""
            for M in HEADROOMS:
                wnr, r = winner(cell, f, M)
                row += f"{wnr + format(r, '.2g'):>12}"
            print(f"{f:>8}" + row)
    print("\nlegend: A=analytic wins scored game, S=sampling wins; "
          "number = score_analytic/score_sampling (<1 favors analytic)")


if __name__ == "__main__":
    main()
