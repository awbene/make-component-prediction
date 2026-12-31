"""
Step 11 (sensitivity analysis for a measurement mismatch; PROTOCOL.md section 14, step 1): effect of INSPIRE value
coding on labels and model performance, simulated in the MIMIC-IV harmonised test years.

INSPIRE codes laboratory values to ~12-21 representative values (results/inspire_codes.json) and age to 5-year
groups. Bin edges are not published; MIMIC-IV values are mapped to the nearest code (edges = midpoints between
consecutive codes); age is floored to 5 years (20-90).
Coarsened in the test records: all creatinine values after the landmark (labels), the three baselines, creatinine
features (cr_last, baseline_cr, peak -> cr_ratio, cr_peak_ratio, baseline_egfr recomputed), bun, k, hco3, lac, hb,
age. Not coarsened (raw series not stored): t0, cr_stage_max, cr_slope (step 2 rebuilds the cohort fully).
Scenarios on the test years (models fitted on development years with original values, as in 07 'internal'):
  original      original labels, original features (reference)
  labels        coarsened labels, original features
  both          coarsened labels and coarsened features
Outputs: results/binning_named.csv, results/binning_labels.csv; data/records_cr_binned_test.pkl (local only)
"""
import importlib
import json
import pickle
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ext = importlib.import_module("07_external")
from make_core import COMBOS, NAMED, egfr  # noqa: E402

CODES = {k: np.array(v, float) for k, v in json.load(open(HERE / "results" / "inspire_codes.json")).items()}


def code(x, item):
    c = CODES[item]
    x = np.asarray(x, float)
    edges = (c[1:] + c[:-1]) / 2
    out = c[np.searchsorted(edges, x)]
    return np.where(np.isnan(x), np.nan, out)


def metrics(y, p):
    ok = ~np.isnan(y)
    yy, pp = y[ok].astype(int), np.clip(p[ok], 1e-6, 1 - 1e-6)
    lp = np.log(pp / (1 - pp))
    r = rankdata(pp)
    n1 = yy.sum()
    au = (r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(yy) - n1))
    ci = sm.GLM(yy, np.ones_like(lp), family=sm.families.Binomial(), offset=lp).fit().params[0]
    cs = sm.GLM(yy, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1]
    return dict(n=int(ok.sum()), rate=yy.mean(), auroc=au, cal_intercept=ci, cal_slope=cs, mean_pred=pp.mean(),
                brier=np.mean((pp - yy) ** 2))


def coarsen(p):
    q = deepcopy(p)
    q["cr_v"] = code(p["cr_v"], "creatinine")
    q["base"] = {k: float(code(v, "creatinine")) for k, v in p["base"].items()}
    age = float(np.clip(np.floor(p["age"] / 5) * 5, 20, 90))
    q["age"] = age
    f = q["feat"]
    peak = f["cr_peak_ratio"] * f["baseline_cr"]
    f["baseline_cr"] = q["base"]["ref"]
    f["cr_last"] = float(code(f["cr_last"], "creatinine"))
    f["cr_ratio"] = f["cr_last"] / f["baseline_cr"]
    f["cr_peak_ratio"] = float(code(peak, "creatinine")) / f["baseline_cr"]
    f["baseline_egfr"] = egfr(f["baseline_cr"], age, p["female"])
    f["age"] = age
    for k, item in (("bun", "bun"), ("k", "potassium"), ("hco3", "hco3"), ("lac", "lacate"), ("hb", "hb")):
        f[k] = float(code(f[k], item))
    return q


if __name__ == "__main__":
    recs = pickle.load(open(HERE / "data" / "records_cr.pkl", "rb"))
    test_recs = [coarsen(p) for p in recs if p["year"] >= 2017]
    pickle.dump(test_recs, open(HERE / "data" / "records_cr_binned_test.pkl", "wb"))
    ext.FILES["binned_test"] = "records_cr_binned_test.pkl"
    mc = ext.load("mimic_cr")
    bt = ext.load("binned_test")
    test = mc["year"] >= 2017
    # original test subset as its own data dict (same row order as bt)
    ot = {k: (v[test] if isinstance(v, np.ndarray) and len(v) == mc["n"] else v) for k, v in mc.items()}
    ot["comp"] = {k: v[test] for k, v in mc["comp"].items()}
    ot["F"] = mc["F"][test].reset_index(drop=True)
    ot["n"] = int(test.sum())
    assert (ot["sid"] == bt["sid"]).all()
    named = {n: COMBOS.index(c) for n, c in NAMED.items()}

    # label agreement
    lab_rows = []
    for n, ci in named.items():
        a, b = ot["Y"][:, ci], bt["Y"][:, ci]
        ok = ~np.isnan(a) & ~np.isnan(b)
        po = np.mean(a[ok] == b[ok])
        pe = a[ok].mean() * b[ok].mean() + (1 - a[ok].mean()) * (1 - b[ok].mean())
        lab_rows.append(dict(definition=n, rate_original=np.nanmean(a), rate_coarsened=np.nanmean(b),
                             agreement=po, kappa=(po - pe) / (1 - pe), lost=int(np.sum((a == 1) & (b == 0))),
                             gained=int(np.sum((a == 0) & (b == 1)))))
    for W in ("discharge", "30d", "90d"):
        for A in ("last", "end"):
            for T in ("cr1.5", "cr2.0", "egfr25"):
                ci = COMBOS.index((W, "any", T, A, "no_event", "ref"))
                a, b = ot["Y"][:, ci], bt["Y"][:, ci]
                lab_rows.append(dict(definition=f"{W}/{A}/{T} (any KRT, no event, ref)", rate_original=np.nanmean(a),
                                     rate_coarsened=np.nanmean(b), agreement=np.nanmean(a == b),
                                     lost=int(np.sum((a == 1) & (b == 0))), gained=int(np.sum((a == 0) & (b == 1)))))
    lab = pd.DataFrame(lab_rows)
    lab.to_csv(HERE / "results" / "binning_labels.csv", index=False)
    pd.set_option("display.width", 250)
    print(lab.round(3).to_string())

    # models: development years, original values; predictions for original and coarsened test features
    dev = mc["year"] <= 2016
    rows = []
    for learner in ("LR", "GBM"):
        po = ext.run(mc, ot, dev, np.ones(ot["n"], bool), ext.FEATS21, learner, list(named.values()))
        pb = ext.run(mc, bt, dev, np.ones(bt["n"], bool), ext.FEATS21, learner, list(named.values()))
        for scen, P, Y in (("original", po, ot["Y"]), ("labels", po, bt["Y"]), ("both", pb, bt["Y"])):
            for n, ci in named.items():
                for kind in ("assembled", "dedicated"):
                    rows.append(dict(learner=learner, scenario=scen, definition=n, kind=kind,
                                     **metrics(Y[:, ci], P[kind][ci])))
        print(f"{learner} done", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(HERE / "results" / "binning_named.csv", index=False)
    pv = out.pivot_table(index=["learner", "definition"], columns=["scenario", "kind"],
                         values=["auroc", "cal_intercept"]).round(3)
    print(pv.to_string())
