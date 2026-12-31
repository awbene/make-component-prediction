"""Shared MAKE definition logic (identical to 02_definitions.make, split into components for Part 2)."""
import itertools

import numpy as np

D = 24.0
LEVELS = dict(W=["discharge", "30d", "90d"], K=["any", "dependence"], T=["cr1.5", "cr2.0", "egfr25"],
              A=["last", "end"], M=["no_event", "complete_case"], B=["ref", "first", "backcalc"])
KEYS = list(LEVELS)
COMBOS = list(itertools.product(*LEVELS.values()))
NAMED = {"D1 MAKE30-SMART": ("discharge", "any", "cr2.0", "last", "no_event", "ref"),
         "D2 MAKE30 cr1.5x": ("discharge", "any", "cr1.5", "last", "no_event", "ref"),
         "D3 MAKE30 eGFR-25%": ("discharge", "any", "egfr25", "last", "no_event", "ref"),
         "D4 MAKE-discharge": ("discharge", "dependence", "cr1.5", "end", "no_event", "ref"),
         "D5 MAKE90": ("90d", "dependence", "cr1.5", "end", "no_event", "ref"),
         "D6 MAKE90 complete-case": ("90d", "dependence", "cr1.5", "end", "complete_case", "ref"),
         "D7 MAKE30-SMART back-calc": ("discharge", "any", "cr2.0", "last", "no_event", "backcalc")}


def egfr(cr, age, female):
    k, a = (0.7, -0.241) if female else (0.9, -0.302)
    return 142 * min(cr / k, 1) ** a * max(cr / k, 1) ** -1.2 * 0.9938 ** age * (1.012 if female else 1)


def window_end(p, W):
    end = min(p["dis_h"], 30 * D) if W == "discharge" else (30 * D if W == "30d" else 90 * D)
    return max(end, p["L"])


def died(p, W):
    return float(p["death_h"] <= window_end(p, W))


def krt(p, W, K):
    L, end = p["L"], window_end(p, W)
    ki, kp = p["krt_icu"], p["krt_post"]
    if K == "any":
        return float(((ki[:, 0] > L) & (ki[:, 0] <= end)).any() or ((kp > L) & (kp <= end)).any())
    idx_end = min(p["dis_h"], end)
    return float(((ki[:, 0] <= idx_end) & (ki[:, 1] >= idx_end - 72)).any()
                 or ((kp > idx_end - 84) & (kp <= idx_end)).any()
                 or ((kp > p["dis_h"]) & (kp <= end)).any())


def assessed_cr(p, W, A):
    """Creatinine used for the dysfunction component, or NaN if none is available."""
    L, end = p["L"], window_end(p, W)
    t, v = p["cr_t"], p["cr_v"]
    if A == "last":
        s = (t > L) & (t <= end)
        return v[s][-1] if s.any() else np.nan
    if W == "discharge":
        s = (t > end - 48) & (t <= end)
        return v[s][-1] if s.any() else np.nan
    lo, hi, tgt = ((23 * D, 37 * D, 30 * D) if W == "30d" else (60 * D, 120 * D, 90 * D))
    s = (t >= lo) & (t <= hi) & (t > L)
    return v[s][np.argmin(np.abs(t[s] - tgt))] if s.any() else np.nan


def cr_cut(p, T, B):
    """Creatinine at or above which the dysfunction criterion is met (eGFR is decreasing in creatinine)."""
    b = p["base"][B]
    if T == "cr1.5":
        return 1.5 * b
    if T == "cr2.0":
        return 2.0 * b
    target = 0.75 * egfr(b, p["age"], p["female"])
    lo, hi = b, 40.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if egfr(mid, p["age"], p["female"]) > target else (lo, mid)
    return hi


def make(p, W, K, T, A, M, B):
    if died(p, W):
        return 1.0
    if krt(p, W, K):
        return 1.0
    val = assessed_cr(p, W, A)
    if np.isnan(val):
        return 0.0 if M == "no_event" else np.nan
    return float(val >= cr_cut(p, T, B))


def logistic_fit(y, X, off=None, init=None, w=None, maxit=100):
    """Logistic regression MLE by Newton-Raphson with step halving (log-likelihood must not decrease).
    y: 0/1, X: design (n x q), off: offset, init: start values, w: case weights. Returns coefficients."""
    y = np.asarray(y, float)
    X = np.asarray(X, float).reshape(len(y), -1)
    off = np.zeros(len(y)) if off is None else np.asarray(off, float)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    b = np.zeros(X.shape[1]) if init is None else np.asarray(init, float).copy()

    def ll(b_):
        eta = X @ b_ + off
        return np.sum(w * (y * eta - np.logaddexp(0, eta)))

    cur = ll(b)
    for _ in range(maxit):
        eta = X @ b + off
        p = 1 / (1 + np.exp(-np.clip(eta, -35, 35)))
        H = (X * (w * p * (1 - p))[:, None]).T @ X
        step = np.linalg.solve(H + 1e-10 * np.eye(len(b)), X.T @ (w * (y - p)))
        t = 1.0
        while t > 1e-6:
            new = ll(b + t * step)
            if new >= cur - 1e-12:
                break
            t /= 2
        b, prev, cur = b + t * step, cur, new
        if np.abs(t * step).max() < 1e-9 or abs(cur - prev) < 1e-12:
            break
    return b
