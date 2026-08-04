"""Erratum support: re-meter estimator_chain.py under FLOPScope v0.10.0.

FLOPScope v0.10.0 (2026-08, forum post 18125) made the grader's cost model
dtype-aware: float64 operations bill at 2x the float32 rate, priced by output
dtype, and data-movement operations (copy/fill/concatenate 1 per element
written; gather/sort/histogram 4) are no longer free. The graded submission
#314695 (estimator_chain.py) runs its hot path in default float64 — the probe
draws float64 normals, so every matmul against the grader's float32 weights
promotes to the 2x rate.

This script produces the erratum's quantitative claims:
  1. the billed FLOPs of the graded artifact under v0.10.0 (float64, as regraded);
  2. the billed FLOPs of a float32 port (identical arithmetic, activations and
     chain state cast to float32; scalar coefficients are Python floats and do
     not promote under NumPy 2 scalar rules);
  3. the max |difference| in the returned per-layer means between the two,
     to bound the raw-MSE effect of the dtype change.

Run (requires flopscope==0.10.0, whestbench>=0.14.0, e.g. the starterkit venv):
    ../starterkit/.venv/bin/python repricing_erratum_check.py

Result (2026-08-04, flopscope 0.10.0+np2.2.6, seeds 0-2, width 256 x depth 32):
    float64 (graded artifact):  7.4031e10 FLOPs billed per net
    float32 port:               3.7040e10 FLOPs billed per net   (ratio 1.999)
    max |delta| final-layer mean: <= 2.7e-6  (vs per-element RMSE ~2.4e-3 -> raw MSE unchanged)
Scaling the official regraded multiplier (0.300) by the measured bill ratio puts
a float32 resubmission at multiplier ~0.150 + wall, adjusted ~0.9e-6 — the
original story. We state this in the erratum rather than resubmitting: the
write-up's contribution is unchanged either way.
"""
from __future__ import annotations

import sys
from pathlib import Path

import flopscope as flops
import flopscope.numpy as fnp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import estimator_chain as ec  # noqa: E402

BUDGET_CAP = int(1e12)  # accounting headroom only; predict() ignores budget internally


class EstimatorF32(ec.Estimator):
    """estimator_chain.Estimator with the hot path cast to float32.

    Identical arithmetic to the graded #314695; the only changes are the two
    dtype casts (probe draws, chain-state init) marked below. All scalar
    coefficients are Python floats (weak scalars under NumPy 2) so intermediate
    ops stay float32 throughout.
    """

    def predict(self, mlp, budget):
        w = mlp.width
        depth = mlp.depth
        eye = fnp.eye(w).astype(fnp.float32)                       # CAST
        rng = fnp.random.default_rng(int(getattr(mlp, "seed", 0)) or 0)
        x = rng.standard_normal((ec._N_PROBE, w)).astype(fnp.float32)  # CAST
        k3s, k4s, kiijs = [], [], []
        for l in range(depth):
            z = x @ mlp.weights[l]
            mu = fnp.sum(z, axis=0) / ec._N_PROBE
            zc = z - mu
            zc2 = zc * zc
            s2 = fnp.sum(zc2, axis=0) / ec._N_PROBE
            k3s.append(fnp.sum(zc2 * zc, axis=0) / ec._N_PROBE)
            k4s.append(fnp.sum(zc2 * zc2, axis=0) / ec._N_PROBE - 3.0 * s2 * s2)
            kiijs.append(fnp.transpose(zc2) @ zc / ec._N_PROBE)
            x = fnp.maximum(z, 0.0)
        m = fnp.zeros(w).astype(fnp.float32)                       # CAST
        S = fnp.eye(w).astype(fnp.float32)                         # CAST
        layer_means = []
        for l in range(depth):
            W = mlp.weights[l]
            mu = m @ W
            Spre = fnp.transpose(W) @ S @ W
            var = fnp.clip(fnp.sum(Spre * eye, axis=0), 1e-30, None)
            sig = fnp.sqrt(var)
            a = mu / sig
            pa = ec._phi(a)
            Pa = ec._Phi(a)
            rho = fnp.clip(Spre / fnp.outer(sig, sig), -0.9999, 0.9999)
            c0 = pa + a * Pa
            m_hat = sig * c0
            coeffs = [c0, Pa, pa / 2.0]
            He_prev = fnp.ones(w).astype(fnp.float32)              # CAST
            He_cur = -a
            fact = 2.0
            for k in range(3, ec._K_H + 1):
                fact *= k
                coeffs.append(He_cur * pa / fact)
                He_prev, He_cur = He_cur, (-a) * He_cur - (k - 2) * He_prev
            S_hat = fnp.zeros((w, w)).astype(fnp.float32)          # CAST
            rk = rho
            for k in range(1, ec._K_H + 1):
                ck = coeffs[k]
                S_hat = S_hat + fnp.outer(ck, ck) * rk
                rk = rk * rho
            S_hat = S_hat * fnp.outer(sig, sig)
            d_exact = fnp.clip(var * ((1.0 + a * a) * Pa + a * pa) - m_hat * m_hat, 1e-30, None)
            k3, k4, kiij = k3s[l], k4s[l], kiijs[l]
            cm3 = -(k3 / 6.0) * (a * pa / var)
            cm4 = (k4 / 24.0) * (pa * (a * a - 1.0) / (sig * var))
            fm = (cm3, cm4, pa * sig, a * pa * sig, a * a * pa * sig,
                  cm3 * a, cm4 * a, (k3 / var) * pa)
            cv0 = k3 * pa / (3.0 * sig) - k4 * a * pa / (12.0 * var)
            fv = (cv0, var * pa, var * a * pa, var * a * a * pa,
                  k3 * pa / sig, k4 * pa / var)
            s_cond = fnp.clip(fnp.outer(fnp.ones(w).astype(fnp.float32), sig)
                              * fnp.sqrt(fnp.clip(1.0 - rho * rho, 1e-12, None)), 1e-30, None)
            m_cond0 = fnp.outer(fnp.ones(w).astype(fnp.float32), mu) - rho * fnp.outer(a, sig)
            G = fnp.outer(pa / sig, fnp.ones(w).astype(fnp.float32)) * ec._Phi(m_cond0 / s_cond)
            KG = kiij * G
            T1 = 0.5 * (KG + fnp.transpose(KG))
            Am, Av, Ao = ec._LC[l] if l < 32 else ec._LC[-1]
            dm = fnp.zeros(w).astype(fnp.float32)                  # CAST
            for c, f in zip(Am, fm):
                dm = dm + c * f
            dv = fnp.zeros(w).astype(fnp.float32)                  # CAST
            for c, f in zip(Av, fv):
                dv = dv + c * f
            m = m_hat + dm
            S = S_hat + Ao[0] * T1 + Ao[1] * (T1 * rho)
            dnew = d_exact + dv
            S = S * (1.0 - eye) + eye * fnp.clip(dnew, 1e-30, None)
            layer_means.append(fnp.maximum(m, 0.0))
        return fnp.stack(layer_means, axis=0)


def _bill(est, mlp):
    with flops.BudgetContext(flop_budget=BUDGET_CAP, quiet=True) as ctx:
        pred = est.predict(mlp, BUDGET_CAP)
        return ctx.flops_used, pred


def main() -> None:
    import numpy as np
    import whestbench.generation as gen

    print(f"flopscope {flops.__version__}")
    ratios = []
    for seed in range(3):
        mlp = gen.sample_mlp(width=256, depth=32, seed=seed)
        used64, p64 = _bill(ec.Estimator(), mlp)
        used32, p32 = _bill(EstimatorF32(), mlp)
        d_final = float(np.abs(np.asarray(p64)[-1] - np.asarray(p32)[-1]).max())
        d_all = float(np.abs(np.asarray(p64) - np.asarray(p32)).max())
        ratios.append(used64 / used32)
        print(f"seed {seed}: f64 bill {used64:.4e}  f32 bill {used32:.4e}  "
              f"ratio {used64/used32:.3f}  max|dfinal| {d_final:.2e}  max|dall| {d_all:.2e}")
    print(f"mean bill ratio f64/f32 = {sum(ratios)/len(ratios):.3f}")


if __name__ == "__main__":
    main()
