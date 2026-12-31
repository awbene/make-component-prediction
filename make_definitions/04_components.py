"""
Step 4 (Part 2): component-based, definition-agnostic MAKE prediction vs dedicated models (PROTOCOL.md section 9).
Outputs: results/comp_named.csv, results/comp_named_delta.csv, results/comp_multiverse.csv, results/comp_share.csv,
figures/components.png; data/comp_preds.pkl (local only)
"""
import pickle
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from joblib import Parallel, delayed
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from make_core import COMBOS, KEYS, LEVELS, NAMED, assessed_cr, cr_cut, died, krt, make

HERE = Path(__file__).resolve().parent
T_START = time.time()
recs = pickle.load(open(HERE / "data" / "records.pkl", "rb"))
N = len(recs)
year = np.array([p["year"] for p in recs])
dev, test = year <= 2016, year >= 2017
Ws, Ks, As = LEVELS["W"], LEVELS["K"], LEVELS["A"]


# ------------------------------------------------------------------ labels -----------------------------------
def labels_chunk(idx):
    rr = pickle.load(open(HERE / "data" / "records.pkl", "rb"))
    out = {}
    for i in idx:
        p = rr[i]
        o = {("d", W): died(p, W) for W in Ws}
        o.update({("k", W, K): krt(p, W, K) for W in Ws for K in Ks})
        o.update({("v", W, A): assessed_cr(p, W, A) for W in Ws for A in As})
        o.update({("cut", T, B): cr_cut(p, T, B) for T in LEVELS["T"] for B in LEVELS["B"]})
        o["y"] = np.array([make(p, *c) for c in COMBOS])
        out[i] = o
    return out


parts = Parallel(n_jobs=24)(delayed(labels_chunk)(list(range(j, N, 24))) for j in range(24))
lab = {}
for part in parts:
    lab.update(part)
comp = {k: np.array([lab[i][k] for i in range(N)]) for k in lab[0] if k != "y"}
Y = np.vstack([lab[i]["y"] for i in range(N)])            # N x 216
base_ref = np.array([p["base"]["ref"] for p in recs])
print(f"labels done ({time.time() - T_START:.0f} s)", flush=True)

# ------------------------------------------------------------------ features (as in 03) ----------------------
X = pd.DataFrame([p["feat"] for p in recs]).astype(float)
Xl = X.copy()
for c in ["cr_last", "cr_ratio", "cr_peak_ratio", "baseline_cr", "bun", "lac"]:
    Xl[c] = np.log(Xl[c].clip(lower=0.05))
for c in ["furo_mg", "vaso_h", "ino_h", "pre_icu_days", "uo_mean", "uo_h_anuria"]:
    Xl[c] = np.log1p(Xl[c].clip(lower=0))
Xl["balance_ml"] = Xl["balance_ml"].clip(-10000, 20000) / 1000


def clf(learner):
    if learner == "LR":
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                             LogisticRegression(C=1.0, max_iter=2000))
    return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, max_leaf_nodes=15, min_samples_leaf=50,
                                          early_stopping=False, random_state=0)


def XX(learner):
    return Xl if learner == "LR" else X


def fit_prob(learner, mask, y):
    """Binary component model on development rows in mask; predicted probability for all test rows."""
    tr = dev & mask
    m = clf(learner).fit(XX(learner)[tr], y[tr].astype(int))
    return m.predict_proba(XX(learner)[test])[:, 1]


NB = 40


def fit_dist(learner, mask, z):
    """Predictive CDF of z = log(creatinine / reference baseline) for test rows: returns function F(z0 array)."""
    tr = dev & mask
    Xt = XX(learner)[test]
    if learner == "LR":
        m = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                          LinearRegression()).fit(XX(learner)[tr], z[tr])
        res = np.sort(z[tr] - m.predict(XX(learner)[tr]))
        mu = m.predict(Xt)
        return lambda z0: np.searchsorted(res, z0 - mu, side="left") / len(res)       # P(z < z0)
    edges = np.quantile(z[tr], np.linspace(0, 1, NB + 1))
    edges[0], edges[-1] = edges[0] - 1e-6, edges[-1] + 1e-6
    cls = np.clip(np.searchsorted(edges, z[tr], side="right") - 1, 0, NB - 1)
    m = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, max_leaf_nodes=15, min_samples_leaf=50,
                                       early_stopping=False, random_state=0).fit(XX(learner)[tr], cls)
    P = np.zeros((len(Xt), NB))
    P[:, m.classes_] = m.predict_proba(Xt)
    cum = np.c_[np.zeros(len(Xt)), np.cumsum(P, 1)]

    def F(z0):
        j = np.clip(np.searchsorted(edges, z0, side="right") - 1, 0, NB - 1)
        frac = np.clip((z0 - edges[j]) / (edges[j + 1] - edges[j]), 0, 1)
        r = np.arange(len(z0))
        out = cum[r, j] + frac * P[r, j]
        out[z0 <= edges[0]] = 0.0
        out[z0 >= edges[-1]] = 1.0
        return out
    return F


def assemble(learner):
    pd_ = {W: fit_prob(learner, np.ones(N, bool), comp[("d", W)]) for W in Ws}
    pk, pm, F = {}, {}, {}
    for W in Ws:
        alive = comp[("d", W)] == 0
        for K in Ks:
            pk[(W, K)] = fit_prob(learner, alive, comp[("k", W, K)])
            nok = alive & (comp[("k", W, K)] == 0)
            for A in As:
                v = comp[("v", W, A)]
                meas = ~np.isnan(v)
                pm[(W, K, A)] = fit_prob(learner, nok, meas.astype(float))
                z = np.where(meas, np.log(np.where(meas, v, 1.0) / base_ref), np.nan)
                F[(W, K, A)] = fit_dist(learner, nok & meas, z)
        print(f"  {learner} window {W} components fitted ({time.time() - T_START:.0f} s)", flush=True)
    out, share = {}, {}
    bt = base_ref[test]
    for ci, (W, K, T, A, M, B) in enumerate(COMBOS):
        cut = comp[("cut", T, B)][test]
        pf = 1 - F[(W, K, A)](np.log(cut / bt))
        d, k, m_ = pd_[W], pk[(W, K)], pm[(W, K, A)]
        num = d + (1 - d) * k + (1 - d) * (1 - k) * m_ * pf
        out[ci] = num if M == "no_event" else num / (d + (1 - d) * k + (1 - d) * (1 - k) * m_)
        share[ci] = (d, (1 - d) * k, (1 - d) * (1 - k) * m_ * pf)
    return out, share


def dedicated(learner, ci):
    y = Y[:, ci]
    ok = ~np.isnan(y)
    return fit_prob(learner, ok, np.nan_to_num(y))


def auroc(y, p):
    r = rankdata(p)
    n1 = y.sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def calib(y, p):
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    ci = sm.GLM(y, np.ones_like(lp), family=sm.families.Binomial(), offset=lp).fit().params[0]
    cs = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1]
    return ci, cs


preds = {}
for learner in ("LR", "GBM"):
    a, sh = assemble(learner)
    preds[(learner, "assembled")] = a
    preds[(learner, "share")] = sh
    preds[(learner, "dedicated")] = {}
    for ci in range(len(COMBOS)):
        preds[(learner, "dedicated")][ci] = dedicated(learner, ci)
        if ci % 36 == 35:
            print(f"  {learner} dedicated {ci + 1}/216 ({time.time() - T_START:.0f} s)", flush=True)
pickle.dump(preds, open(HERE / "data" / "comp_preds.pkl", "wb"))

print(f"predictions saved ({time.time() - T_START:.0f} s); run 05_summary.py")
