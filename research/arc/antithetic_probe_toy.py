"""Antithetic pairing for the cumulant probe: toy-net variance test.

Asks whether reusing each probe draw x as an antithetic pair (x, -x) reduces
the variance of the k3 estimate at matched total forward passes. The pairing
is only exact at layer 0 (z0(-x) = -z0(x)); ReLU breaks the symmetry
immediately after, so both passes must be computed and the honest comparison
is N iid draws vs N/2 antithetic pairs.

Toy setting (NOT a challenge net): one hidden ReLU layer at width 256,
He-style scaling, k3 measured at the layer-1 pre-activations against a 4e6-
sample reference. This suffices to bound the effect: if pairing barely helps
where the symmetry is freshest (one ReLU deep), it cannot rescue a 32-layer
probe. Result (logged run 2026-07-21, reproduced by this committed version):
relative k3 error^2 0.923 (iid) vs 0.854 (antithetic) -- a ~7.5% variance
reduction at matched cost. Closed as not a lever.
"""

import numpy as np

W = 256
N = 4096
TRIALS = 40

rng = np.random.default_rng(0)
W0 = rng.normal(size=(W, W)) / np.sqrt(W / 2)
W1 = rng.normal(size=(W, W)) / np.sqrt(W / 2)


def forward(x):
    return np.maximum(x @ W0, 0.0) @ W1  # pre-activation of layer 1 (skewed)


def main() -> None:
    xg = rng.standard_normal((4_000_000, W))
    zg = forward(xg)
    zc = zg - zg.mean(axis=0)
    k3_true = (zc**3).mean(axis=0)
    del xg, zg, zc

    def trial_errors(estimator):
        errs = []
        for t in range(TRIALS):
            r = np.random.default_rng(1000 + t)
            k3_hat = estimator(r)
            errs.append(np.mean((k3_hat - k3_true) ** 2))
        return float(np.mean(errs) / np.mean(k3_true**2))

    def plain(r):
        z = forward(r.standard_normal((N, W)))
        zcl = z - z.mean(axis=0)
        return (zcl**3).mean(axis=0)

    def antithetic(r):
        x = r.standard_normal((N // 2, W))
        z = np.concatenate([forward(x), forward(-x)])
        zcl = z - z.mean(axis=0)
        return (zcl**3).mean(axis=0)

    r_plain = trial_errors(plain)
    r_anti = trial_errors(antithetic)
    print(f"plain (N={N}):          rel err^2 = {r_plain:.5f}")
    print(f"antithetic (N/2 pairs): rel err^2 = {r_anti:.5f}   ratio vs plain: {r_anti / r_plain:.3f}")


if __name__ == "__main__":
    main()
