"""
Step 7: harmonised models and external validation in INSPIRE (PROTOCOL.md section 11). Fits only; metrics in
08_external_summary.py.

Fits (component / assembled model for all 216 definitions + dedicated models):
  internal  harmonised MIMIC-IV cohort (creatinine-defined t0, 21 shared predictors): development years -> test years
  external  harmonised MIMIC-IV cohort, all years -> INSPIRE (applied unchanged)
  orig      sensitivity 2: original all-AKI MIMIC-IV cohort, 33 predictors, development years -> INSPIRE
            (missing predictors left missing; dedicated models for D1-D7 only)
Output (local only): data/ext_preds.pkl, data/ext_labels.pkl
"""
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from make_core import COMBOS, LEVELS, NAMED, assessed_cr, cr_cut, died, krt, make

HERE = Path(__file__).resolve().parent
T_START = time.time()
Ws, Ks, As = LEVELS["W"], LEVELS["K"], LEVELS["A"]
FEATS21 = ["age", "female", "weight", "baseline_cr", "baseline_egfr", "baseline_pre", "t0_h", "pre_icu_days",
           "left_icu_before_lm", "cr_stage_max", "cr_last", "cr_ratio", "cr_peak_ratio", "cr_slope", "bun", "k",
           "hco3", "lac", "hb", "map_mean", "map_min"]
NAMED_IDX = [COMBOS.index(c) for c in NAMED.values()]
FILES = {"mimic_cr": "records_cr.pkl", "inspire": "records_inspire.pkl", "mimic_all": "records.pkl"}


def log(msg):
    print(f"{msg} ({time.time() - T_START:.0f} s)", flush=True)


# ------------------------------------------------------------------ labels and components ---------------------
def labels_chunk(fname, idx):
    rr = pickle.load(open(HERE / "data" / fname, "rb"))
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


def load(name):
    recs = pickle.load(open(HERE / "data" / FILES[name], "rb"))
    n = len(recs)
    parts = Parallel(n_jobs=24)(delayed(labels_chunk)(FILES[name], list(range(j, n, 24))) for j in range(24))
    lab = {}
    for part in parts:
        lab.update(part)
    comp = {k: np.array([lab[i][k] for i in range(n)]) for k in lab[0] if k != "y"}
    Y = np.vstack([lab[i]["y"] for i in range(n)])
    F = pd.DataFrame([p["feat"] for p in recs]).astype(float)
    return dict(n=n, comp=comp, Y=Y, F=F, base=np.array([p["base"]["ref"] for p in recs]),
                year=np.array([p["year"] if p["year"] is not None else -1 for p in recs]),
                sid=np.array([p["sid"] for p in recs]),
                capped=F["x_cr_capped"].to_numpy() if "x_cr_capped" in F else np.zeros(n),
                dept=np.array([p.get("department", "") for p in recs]))


def design(F, feats):
    X = F[feats].astype(float).copy()
    Xl = X.copy()
    for c in ["cr_last", "cr_ratio", "cr_peak_ratio", "baseline_cr", "bun", "lac"]:
        if c in Xl:
            Xl[c] = np.log(Xl[c].clip(lower=0.05))
    for c in ["furo_mg", "vaso_h", "ino_h", "pre_icu_days", "uo_mean", "uo_h_anuria"]:
        if c in Xl:
            Xl[c] = np.log1p(Xl[c].clip(lower=0))
    if "balance_ml" in Xl:
        Xl["balance_ml"] = Xl["balance_ml"].clip(-10000, 20000) / 1000
    return {"LR": Xl, "GBM": X}


# ------------------------------------------------------------------ learners (identical to 04) -----------------
def gbm():
    return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, max_leaf_nodes=15, min_samples_leaf=50,
                                          early_stopping=False, random_state=0)


def clf(learner):
    if learner == "LR":
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                             LogisticRegression(C=1.0, max_iter=2000))
    return gbm()


NB = 40


class Fit:
    """One train set (design dict + row mask) and one test design dict."""

    def __init__(self, Xtr, tr, Xte):
        self.Xtr, self.tr, self.Xte = Xtr, tr, Xte

    def prob(self, learner, mask, y):
        rows = self.tr & mask
        Xt = self.Xtr[learner][rows]
        # LR: predictors missing in the test data but complete in training are median-imputed without an indicator
        # (SimpleImputer's indicator ignores new missingness); GBM routes them by its learned missing branch
        m = clf(learner).fit(Xt, y[rows].astype(int))
        return m.predict_proba(self.Xte[learner])[:, 1]

    def dist(self, learner, mask, z):
        rows = self.tr & mask
        Xt, Xe = self.Xtr[learner][rows], self.Xte[learner]
        if learner == "LR":
            m = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                              LinearRegression()).fit(Xt, z[rows])
            res = np.sort(z[rows] - m.predict(Xt))
            mu = m.predict(Xe)
            return lambda z0: np.searchsorted(res, z0 - mu, side="left") / len(res)
        edges = np.quantile(z[rows], np.linspace(0, 1, NB + 1))
        edges[0], edges[-1] = edges[0] - 1e-6, edges[-1] + 1e-6
        cls = np.clip(np.searchsorted(edges, z[rows], side="right") - 1, 0, NB - 1)
        m = gbm().fit(Xt, cls)
        P = np.zeros((len(Xe), NB))
        P[:, m.classes_] = m.predict_proba(Xe)
        cum = np.c_[np.zeros(len(Xe)), np.cumsum(P, 1)]

        def F(z0):
            j = np.clip(np.searchsorted(edges, z0, side="right") - 1, 0, NB - 1)
            frac = np.clip((z0 - edges[j]) / (edges[j + 1] - edges[j]), 0, 1)
            r = np.arange(len(z0))
            out = cum[r, j] + frac * P[r, j]
            out[z0 <= edges[0]] = 0.0
            out[z0 >= edges[-1]] = 1.0
            return out
        return F


def run(train, test, tr_mask, te_mask, feats, learner, dedicated_idx):
    """Assembled predictions for all 216 definitions and dedicated predictions for dedicated_idx on test rows."""
    Xtr = design(train["F"], feats)
    Xte = {k: v[te_mask] for k, v in design(test["F"], feats).items()}
    fit = Fit(Xtr, tr_mask, Xte)
    c, N = train["comp"], train["n"]
    pd_ = {W: fit.prob(learner, np.ones(N, bool), c[("d", W)]) for W in Ws}
    pk, pm, Fz = {}, {}, {}
    for W in Ws:
        alive = c[("d", W)] == 0
        for K in Ks:
            pk[(W, K)] = fit.prob(learner, alive, c[("k", W, K)])
            nok = alive & (c[("k", W, K)] == 0)
            for A in As:
                v = c[("v", W, A)]
                meas = ~np.isnan(v)
                pm[(W, K, A)] = fit.prob(learner, nok, meas.astype(float))
                z = np.where(meas, np.log(np.where(meas, v, 1.0) / train["base"]), np.nan)
                Fz[(W, K, A)] = fit.dist(learner, nok & meas, z)
    out, share = {}, {}
    bt = test["base"][te_mask]
    for ci, (W, K, T, A, M, B) in enumerate(COMBOS):
        cut = test["comp"][("cut", T, B)][te_mask]
        pf = 1 - Fz[(W, K, A)](np.log(cut / bt))
        d, k, m_ = pd_[W], pk[(W, K)], pm[(W, K, A)]
        num = d + (1 - d) * k + (1 - d) * (1 - k) * m_ * pf
        out[ci] = num if M == "no_event" else num / (d + (1 - d) * k + (1 - d) * (1 - k) * m_)
        share[ci] = (d, (1 - d) * k, (1 - d) * (1 - k) * m_ * pf)
    ded = {}
    for ci in dedicated_idx:
        y = train["Y"][:, ci]
        ok = ~np.isnan(y)
        ded[ci] = fit.prob(learner, ok, np.nan_to_num(y))
    return dict(assembled=out, share=share, dedicated=ded)


if __name__ == "__main__":
    mc, ins, ma = load("mimic_cr"), load("inspire"), load("mimic_all")
    log(f"labels: MIMIC-IV harmonised n={mc['n']:,}, INSPIRE n={ins['n']:,}, MIMIC-IV original n={ma['n']:,}")
    pickle.dump({k: {kk: d[kk] for kk in ("Y", "comp", "year", "sid", "capped", "dept", "n")}
                 for k, d in (("mimic_cr", mc), ("inspire", ins), ("mimic_all", ma))},
                open(HERE / "data" / "ext_labels.pkl", "wb"))
    ORIG = [c for c in ma["F"].columns if not c.startswith("x_")]
    dev_c, test_c = (mc["year"] <= 2016), (mc["year"] >= 2017)
    all216 = list(range(len(COMBOS)))
    preds = {}
    for learner in ("LR", "GBM"):
        preds[("internal", learner)] = run(mc, mc, dev_c, test_c, FEATS21, learner, all216)
        log(f"{learner} internal done")
        preds[("external", learner)] = run(mc, ins, np.ones(mc["n"], bool), np.ones(ins["n"], bool), FEATS21,
                                           learner, all216)
        log(f"{learner} external done")
        preds[("orig", learner)] = run(ma, ins, ma["year"] <= 2016, np.ones(ins["n"], bool), ORIG, learner,
                                       NAMED_IDX)
        log(f"{learner} original-model sensitivity done")
        pickle.dump(preds, open(HERE / "data" / "ext_preds.pkl", "wb"))
    log("predictions saved; run 08_external_summary.py")
