"""Effective rank (participation ratio) of the pre-activation covariance vs depth.

At the 2026-07-15 town hall (youtu.be/pvCgbUJ-nTo), Jacob Hilton suggested the
white-box-vs-black-box deficit at depth 32 might be recoverable by exploiting
the fact that "as the depth increases the effective rank of the covariance
matrix decreases." This measures that directly on real challenge nets using
the verified portable analytic chain (zero forward passes): per-layer
PR = (sum lam)^2 / sum(lam^2) of the pre-activation covariance.

Result (8 nets): PR contracts 128 -> 5.2 (25x) from layer 1 to layer 32 --
by the scored layer the covariance is effectively rank ~5 of 256. The K3
compressibility profile (WRITEUP.md SS4: rank-64 needed at L8, trivial by
L24) is the third-order analog of the same contraction.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "moment_chain"))
sys.argv = [sys.argv[0]]  # chain_refit_filtered_probe reads sys.argv at import

from chain_refit_filtered_probe import load_nets, step_np  # noqa: E402

N_NETS = 8


def main() -> None:
    nets = load_nets(N_NETS)
    prs = []
    for W, _ in nets:
        m, S = np.zeros(256), np.eye(256)
        pr_layers = []
        for l in range(32):
            m, S, _mu, _sig, Spre, _a = step_np(m, S, W[l])
            lam = np.clip(np.linalg.eigvalsh(Spre), 0, None)
            pr_layers.append(float(lam.sum() ** 2 / (lam**2).sum()))
        prs.append(pr_layers)
    prs = np.array(prs)
    print(f"analytic pre-activation covariance PR, mean over {N_NETS} challenge nets:")
    for l in list(range(0, 32, 4)) + [31]:
        print(f"  L{l+1:2d}: PR = {prs[:, l].mean():6.1f} +/- {prs[:, l].std():.1f}")
    print(f"contraction L1 -> L32: {prs[:, 0].mean():.0f} -> {prs[:, 31].mean():.1f} "
          f"({prs[:, 0].mean() / prs[:, 31].mean():.0f}x)")


if __name__ == "__main__":
    main()
