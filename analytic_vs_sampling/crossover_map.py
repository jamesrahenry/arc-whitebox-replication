"""
crossover_map.py — Where does sampling-free (analytic) moment propagation beat
FLOP-matched sampling, as a function of (width, depth)?

The measurement asked for in the Phase-1 discussion ("Wu et al. beat sampling
at sufficient width to depth 12; I lose at depth 32. Width effect, depth
effect, or depth/width?"). Self-contained: numpy required, torch optional
(GPU ground truth; falls back to numpy on CPU).

Per grid cell (w, d), K nets:
  truth      final-layer post-ReLU mean per neuron, MC at N_truth
  analytic   uncorrected k=2 Hermite/Mehler moment chain (zero fitted
             parameters — the analytic floor, not a tuned estimator)
  sampling   MC at a FLOP-matched budget. Convention (the one contestable
             choice, stated up front): chain ≈ 4·d·w³ FLOPs (covariance
             propagation), one sample ≈ 2·d·w² FLOPs → n_matched = 2·w
             samples; a 10× budget arm is included as a robustness band.
  metric     MSE across neurons vs truth, averaged over nets

Results from the committed run (12 nets/cell, N_truth = 2e6): see README.md
and results.json alongside this file.

Usage: python crossover_map.py [--k-nets 12] [--n-truth 2000000]
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

OUT = Path(__file__).with_name("results.json")

WIDTHS = [64, 128, 256, 512, 1024]
DEPTHS = [4, 8, 12, 16, 24, 32, 48]

SQ2PI = np.sqrt(2 * np.pi)
K_H = 10


# ---- He-Gaussian net generation (challenge convention: N(0, 2/fan_in),
# bias-free, weights stored (in, out), forward = x @ W, ReLU every layer) ----

def build_mlp(width: int, depth: int, seed: int = 0) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    scale = np.sqrt(2.0 / width)
    return [rng.normal(0.0, scale, size=(width, width)) for _ in range(depth)]


# ---- uncorrected k=2 Hermite/Mehler chain (as in the Phase-1 write-up's
# moment_chain line; single-layer (mean, cov) -> (mean, cov) step) ----

def phi(x):
    return np.exp(-0.5 * x * x) / SQ2PI


def Phi(x):
    z = x / np.sqrt(2.0)
    s = np.sign(z); az = np.abs(z)
    t = 1.0 / (1.0 + 0.3275911 * az)
    e = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
                - 0.284496736) * t + 0.254829592) * t * np.exp(-az * az)
    return 0.5 * (1.0 + s * e)


def hermite_coeffs(a, K):
    out = [phi(a) + a * Phi(a), Phi(a)]
    He_prev = np.ones_like(a)
    He_cur = -a
    fact = 2.0
    out.append(He_prev * phi(a) / fact)
    for k in range(3, K + 1):
        fact *= k
        out.append(He_cur * phi(a) / fact)
        He_prev, He_cur = He_cur, (-a) * He_cur - (k - 2) * He_prev
    return out


def step_np(m_act, S_act, W, K=K_H):
    mu = m_act @ W
    Spre = W.T @ S_act @ W
    var = np.clip(np.diag(Spre), 1e-30, None)
    sig = np.sqrt(var)
    a = mu / sig
    rho = np.clip(Spre / np.outer(sig, sig), -0.9999, 0.9999)
    coeffs = hermite_coeffs(a, K)
    m_post = sig * coeffs[0]
    S_post = np.zeros_like(Spre)
    rk = rho.copy()
    for k in range(1, K + 1):
        ck = coeffs[k]
        S_post = S_post + np.outer(ck, ck) * rk
        rk = rk * rho
    S_post = S_post * np.outer(sig, sig)
    d = var * ((1 + a * a) * Phi(a) + a * phi(a)) - m_post ** 2
    S_post[np.diag_indices(len(mu))] = np.clip(d, 1e-30, None)
    return m_post, S_post


def analytic_final_mean(Ws: list[np.ndarray]) -> np.ndarray:
    w = Ws[0].shape[0]
    m, S = np.zeros(w), np.eye(w)
    for W in Ws:
        m, S = step_np(m, S, np.asarray(W, dtype=np.float64))
    return np.maximum(m, 0.0)


# ---- Monte Carlo (torch/GPU when available, numpy otherwise) ----

def mc_final_mean(Ws, n: int, backend) -> np.ndarray:
    if backend is not None:
        torch, device, gen = backend
        w = Ws[0].shape[0]
        total = torch.zeros(w, dtype=torch.float64, device=device)
        chunk = min(n, max(1, int(2e8 // (w * 4))))
        done = 0
        Wt = [torch.from_numpy(np.asarray(W, dtype=np.float32)).to(device)
              for W in Ws]
        while done < n:
            b = min(chunk, n - done)
            h = torch.randn(b, w, device=device, generator=gen)
            for W in Wt:
                h = torch.relu(h @ W)
            total += h.sum(dim=0, dtype=torch.float64)
            done += b
        return (total / n).cpu().numpy()
    rng = np.random.default_rng(1)
    w = Ws[0].shape[0]
    total = np.zeros(w)
    done = 0
    while done < n:
        b = min(n - done, 65536)
        h = rng.standard_normal((b, w)).astype(np.float32)
        for W in Ws:
            h = np.maximum(h @ W.astype(np.float32), 0.0)
        total += h.sum(axis=0, dtype=np.float64)
        done += b
    return total / n


def main() -> None:
    backend = None
    try:
        import torch
        if torch.cuda.is_available():
            gen = torch.Generator(device="cuda").manual_seed(0)
            backend = (torch, "cuda", gen)
    except ImportError:
        pass
    t0 = time.time()
    cells = {}
    for w in WIDTHS:
        for d in DEPTHS:
            n_match = 2 * w
            mse_a, mse_s, mse_s10 = [], [], []
            for k in range(args.k_nets):
                Ws = build_mlp(w, d, seed=20_000 + 97 * k)
                truth = mc_final_mean(Ws, args.n_truth, backend)
                a = analytic_final_mean(Ws)
                s = mc_final_mean(Ws, n_match, backend)
                s10 = mc_final_mean(Ws, 10 * n_match, backend)
                mse_a.append(float(np.mean((a - truth) ** 2)))
                mse_s.append(float(np.mean((s - truth) ** 2)))
                mse_s10.append(float(np.mean((s10 - truth) ** 2)))
            cell = {
                "mse_analytic": float(np.mean(mse_a)),
                "mse_sampling_matched": float(np.mean(mse_s)),
                "mse_sampling_10x": float(np.mean(mse_s10)),
                "n_matched": n_match,
                "ratio": float(np.mean(mse_a) / np.mean(mse_s)),
            }
            cells[f"w{w}_d{d}"] = cell
            winner = "ANALYTIC" if cell["ratio"] < 1 else "sampling"
            print(f"w={w:<5} d={d:<3} analytic {cell['mse_analytic']:.3e}  "
                  f"matched-MC {cell['mse_sampling_matched']:.3e}  "
                  f"ratio {cell['ratio']:.3f}  -> {winner}  "
                  f"({time.time()-t0:.0f}s)", flush=True)

    OUT.write_text(json.dumps(
        {"widths": WIDTHS, "depths": DEPTHS, "k_nets": args.k_nets,
         "n_truth": args.n_truth,
         "flop_convention": "chain=4dw^3, sample=2dw^2 -> n_matched=2w",
         "cells": cells,
         "written_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")},
        indent=2))
    print(f"\nwrote {OUT}")

    print("\nd*(w) = deepest grid depth where analytic beats FLOP-matched MC:")
    for w in WIDTHS:
        dstar = max([d for d in DEPTHS if cells[f"w{w}_d{d}"]["ratio"] < 1],
                    default=None)
        print(f"  w={w:<5} d* = {dstar}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--k-nets", type=int, default=12)
    p.add_argument("--n-truth", type=int, default=2_000_000)
    args = p.parse_args()
    main()
