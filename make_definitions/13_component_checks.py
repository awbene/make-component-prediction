"""
Step 13 (revision; PROTOCOL.md section 15): checks from stored predictions (no refitting except the membership model).
 (a) validation of each component (death, KRT, creatinine measured, dysfunction at each threshold/baseline):
     primary test years, harmonised test years, INSPIRE
 (b) primary test years stratified by AKI criterion at the landmark and KDIGO stage; by sex and ethnicity
 (c) harmonised internal models in surgical ICU subgroups of MIMIC-IV (case-mix check for the INSPIRE miscalibration)
 (d) membership model MIMIC-IV harmonised vs INSPIRE (Debray framework)
 (e) estimand 'MAKE if creatinine were measured in all survivors without KRT': component prediction with P(measured)=1,
     evaluated against inverse-probability-weighted observed outcomes
 (f) bootstrap 95% CIs for AUROC, calibration intercept and slope of D1-D7 (component and dedicated)
 (g) missing predictors by cohort
Outputs: results/component_validation.csv, strata.csv, surgical_subgroups.csv, membership.json, ipw_estimand.csv,
named_ci.csv, missing_predictors.csv
"""
import os
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict

from make_core import COMBOS, KEYS, LEVELS, NAMED, logistic_fit

HERE = Path(__file__).resolve().parent
EPS = 1e-6
Ws, Ks, As = LEVELS["W"], LEVELS["K"], LEVELS["A"]
NAMED_IDX = {n: COMBOS.index(c) for n, c in NAMED.items()}
FEATS21 = ["age", "female", "weight", "baseline_cr", "baseline_egfr", "baseline_pre", "t0_h", "pre_icu_days",
           "left_icu_before_lm", "cr_stage_max", "cr_last", "cr_ratio", "cr_peak_ratio", "cr_slope", "bun", "k",
           "hco3", "lac", "hb", "map_mean", "map_min"]


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def expit(x):
    return 1 / (1 + np.exp(-x))


def fit_logit(y, lp, slope, w=None):
    if slope:
        return logistic_fit(y, np.c_[np.ones_like(lp), lp], init=[0.0, 1.0], w=w)
    return logistic_fit(y, np.ones((len(lp), 1)), off=lp, w=w)


def auroc(y, p):
    r = rankdata(p)
    n1 = y.sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def metrics(y, p, w=None):
    ok = ~np.isnan(y) & ~np.isnan(p)
    yy, pp = y[ok].astype(int), np.clip(p[ok], EPS, 1 - EPS)
    ww = None if w is None else w[ok]
    if yy.sum() < 5 or yy.sum() > len(yy) - 5:
        return dict(n=int(ok.sum()), events=int(yy.sum()), auroc=np.nan, cal_intercept=np.nan, cal_slope=np.nan,
                    mean_pred=pp.mean(), observed=yy.mean())
    lp = logit(pp)
    au = auroc(yy, pp) if ww is None else roc_auc_score(yy, pp, sample_weight=ww)
    obs = yy.mean() if ww is None else np.average(yy, weights=ww)
    return dict(n=int(ok.sum()), events=int(yy.sum()), auroc=au, cal_intercept=fit_logit(yy, lp, False, ww)[0],
                cal_slope=fit_logit(yy, lp, True, ww)[1], mean_pred=pp.mean() if ww is None else np.average(pp, weights=ww),
                observed=obs)


def decompose(E):
    """Component probabilities from stored shares: d[W], k[(W,K)], m[(W,K,A)], pf[ci]."""
    D, Kp, Mp, PF = {}, {}, {}, {}
    raw = {}
    for ci, (W, K, T, A, M, B) in enumerate(COMBOS):
        d, sk, sf = E["share"][ci]
        k = sk / np.clip(1 - d, EPS, None)
        raw[ci] = (d, k, sf / np.clip((1 - d) * (1 - k), EPS, None))
        D[W], Kp[(W, K)] = d, k
        if M == "complete_case":
            num = d + sk + sf
            den = num / np.clip(E["assembled"][ci], EPS, None)
            Mp[(W, K, A)] = np.clip((den - d - (1 - d) * k) / np.clip((1 - d) * (1 - k), EPS, None), EPS, 1)
    for ci, (W, K, T, A, M, B) in enumerate(COMBOS):
        PF[ci] = np.clip(raw[ci][2] / Mp[(W, K, A)], 0, 1)
    return D, Kp, Mp, PF


def component_validation(E, comp, setting, learner):
    D, Kp, Mp, PF = decompose(E)
    rows = []
    for W in Ws:
        rows.append(dict(setting=setting, learner=learner, component="death", W=W, **metrics(comp[("d", W)], D[W])))
        alive = comp[("d", W)] == 0
        for K in Ks:
            y = np.where(alive, comp[("k", W, K)], np.nan)
            rows.append(dict(setting=setting, learner=learner, component="KRT | alive", W=W, K=K, **metrics(y, Kp[(W, K)])))
            nok = alive & (comp[("k", W, K)] == 0)
            for A in As:
                v = comp[("v", W, A)]
                meas = ~np.isnan(v)
                y = np.where(nok, meas.astype(float), np.nan)
                rows.append(dict(setting=setting, learner=learner, component="creatinine measured | alive, no KRT",
                                 W=W, K=K, A=A, **metrics(y, Mp[(W, K, A)])))
                for T in LEVELS["T"]:
                    for B in LEVELS["B"]:
                        ci = COMBOS.index((W, K, T, A, "no_event", B))
                        cut = comp[("cut", T, B)]
                        y = np.where(nok & meas, (np.where(meas, v, 0) >= cut).astype(float), np.nan)
                        rows.append(dict(setting=setting, learner=learner, component="dysfunction | measured",
                                         W=W, K=K, A=A, T=T, B=B, **metrics(y, PF[ci])))
    return rows


def sub(comp, mask):
    return {k: v[mask] for k, v in comp.items()}


if __name__ == "__main__":
    LB = pickle.load(open(HERE / "data" / "ext_labels.pkl", "rb"))
    CP = pickle.load(open(HERE / "data" / "comp_preds.pkl", "rb"))
    EP = pickle.load(open(HERE / "data" / "ext_preds.pkl", "rb"))
    ma, mc, ins = LB["mimic_all"], LB["mimic_cr"], LB["inspire"]
    tA, tC = ma["year"] >= 2017, mc["year"] >= 2017
    compA, compC = sub(ma["comp"], tA), sub(mc["comp"], tC)
    YA, YC, YI = ma["Y"][tA], mc["Y"][tC], ins["Y"]
    pd.set_option("display.width", 250)

    # ---- (a) component validation ----
    rows = []
    for learner in ("LR", "GBM"):
        rows += component_validation({"share": CP[(learner, "share")], "assembled": CP[(learner, "assembled")]},
                                     compA, "MIMIC-IV primary test", learner)
        rows += component_validation(EP[("internal", learner)], compC, "MIMIC-IV harmonised test", learner)
        rows += component_validation(EP[("external", learner)], ins["comp"], "INSPIRE", learner)
    cv = pd.DataFrame(rows)
    cv.to_csv(HERE / "results" / "component_validation.csv", index=False)
    print("(a) component validation, median [min-max] over windows / definitions")
    agg = cv.groupby(["setting", "learner", "component"]).agg(
        auroc_med=("auroc", "median"), auroc_min=("auroc", "min"), auroc_max=("auroc", "max"),
        int_med=("cal_intercept", "median"), int_min=("cal_intercept", "min"), int_max=("cal_intercept", "max"),
        slope_med=("cal_slope", "median"), n=("n", "median"))
    print(agg.round(3).to_string())

    # ---- (f) bootstrap CIs for D1-D7 ----
    rng = np.random.default_rng(2027)
    ci_rows = []
    sets = [("MIMIC-IV primary test", YA, lambda l, k, c: CP[(l, k)][c]),
            ("INSPIRE", YI, lambda l, k, c: EP[("external", l)][k][c]),
            ("MIMIC-IV harmonised test", YC, lambda l, k, c: EP[("internal", l)][k][c])]
    for setting, Yset, getp in sets:
        for learner in ("LR", "GBM"):
            for n, c in NAMED_IDX.items():
                y = Yset[:, c]
                ok = np.where(~np.isnan(y))[0]
                for kind in ("assembled", "dedicated"):
                    p = getp(learner, kind, c)
                    pt = metrics(y, p)
                    bs = []
                    for s in rng.integers(0, 2**31, 500):
                        i = np.random.default_rng(s).choice(ok, len(ok))
                        m = metrics(y[i], p[i])
                        bs.append((m["auroc"], m["cal_intercept"], m["cal_slope"]))
                    bs = np.array(bs)
                    q = np.nanquantile(bs, [.025, .975], axis=0)
                    ci_rows.append(dict(setting=setting, learner=learner, definition=n, kind=kind, **pt,
                                        auroc_lo=q[0, 0], auroc_hi=q[1, 0], int_lo=q[0, 1], int_hi=q[1, 1],
                                        slope_lo=q[0, 2], slope_hi=q[1, 2]))
    nci = pd.DataFrame(ci_rows)
    nci.to_csv(HERE / "results" / "named_ci.csv", index=False)
    print("(f) named CIs written")

    # ---- (b) strata in the primary test years ----
    recA = pickle.load(open(HERE / "data" / "records.pkl", "rb"))
    FA = pd.DataFrame([p["feat"] for p in recA])[tA].reset_index(drop=True)
    ethA = np.array([p["ethnicity"] for p in recA])[tA]
    strata = {"AKI criterion: creatinine by landmark": FA.cr_stage_max.to_numpy() >= 1,
              "AKI criterion: urine output only by landmark": FA.cr_stage_max.to_numpy() == 0,
              "maximum KDIGO stage 1": FA.stage_max.to_numpy() == 1, "maximum KDIGO stage 2": FA.stage_max.to_numpy() == 2,
              "maximum KDIGO stage 3": FA.stage_max.to_numpy() == 3,
              "female": FA.female.to_numpy() == 1, "male": FA.female.to_numpy() == 0}
    for e_ in pd.Series(ethA).value_counts().index[:4]:
        strata[f"ethnicity: {e_}"] = ethA == e_
    srows = []
    for lab, mk in strata.items():
        for learner in ("LR", "GBM"):
            for n, c in NAMED_IDX.items():
                for kind in ("assembled", "dedicated"):
                    srows.append(dict(stratum=lab, n_stratum=int(mk.sum()), learner=learner, definition=n, kind=kind,
                                      **metrics(YA[mk, c], CP[(learner, kind)][c][mk])))
    st = pd.DataFrame(srows)
    st.to_csv(HERE / "results" / "strata.csv", index=False)
    w = st.pivot_table(index=["stratum", "learner", "definition"], columns="kind", values=["auroc", "cal_intercept"])
    w.columns = ["_".join(c) for c in w.columns]
    w["d"] = w.auroc_assembled - w.auroc_dedicated
    print("(b) strata: AUROC difference component - dedicated and component intercept, range over D1-D7")
    print(w.groupby(["stratum", "learner"]).agg(d_min=("d", "min"), d_max=("d", "max"), auc_min=("auroc_assembled", "min"),
                                                auc_max=("auroc_assembled", "max"), int_min=("cal_intercept_assembled", "min"),
                                                int_max=("cal_intercept_assembled", "max")).round(3).to_string())

    # ---- (c) surgical ICU subgroups in MIMIC-IV (harmonised test years, internal models) ----
    icu = pd.read_csv(Path(os.environ.get("MIMIC4_DIR", Path.home() / "Downloads" / "mimic-iv-3.1")) / "icu/icustays.csv.gz", usecols=["stay_id", "first_careunit"])
    unit = dict(zip("mimic4-" + icu.stay_id.astype(str), icu.first_careunit))
    sidC = mc["sid"][tC]
    cu = np.array([unit.get(s, "") for s in sidC])
    cardiac = np.char.find(cu.astype(str), "Cardiac Vascular") >= 0
    surg = (((np.char.find(cu.astype(str), "Surgical") >= 0) | (np.char.find(cu.astype(str), "Trauma") >= 0))
            & (np.char.find(cu.astype(str), "Medical/Surgical") < 0)) | cardiac
    groups = {"all harmonised test": np.ones(len(cu), bool), "cardiovascular ICU (mostly cardiac surgery)": cardiac,
              "surgical, trauma or cardiovascular ICU": surg, "medical and other ICUs": ~surg}
    grows = []
    for g, mk in groups.items():
        for learner in ("LR", "GBM"):
            for n, c in NAMED_IDX.items():
                for kind in ("assembled", "dedicated"):
                    grows.append(dict(group=g, n_group=int(mk.sum()), learner=learner, definition=n, kind=kind,
                                      death30=np.mean(compC[("d", "30d")][mk]),
                                      **metrics(YC[mk, c], EP[("internal", learner)][kind][c][mk])))
    gs = pd.DataFrame(grows)
    gs.to_csv(HERE / "results" / "surgical_subgroups.csv", index=False)
    print("(c) surgical subgroups (internal harmonised models): component AUROC and intercept range over D1-D7")
    print(gs[gs.kind == "assembled"].groupby(["group", "learner"]).agg(
        n=("n_group", "first"), death30=("death30", "first"), auc_min=("auroc", "min"), auc_max=("auroc", "max"),
        int_min=("cal_intercept", "min"), int_max=("cal_intercept", "max")).round(3).to_string())

    # ---- (d) membership model ----
    recC = pickle.load(open(HERE / "data" / "records_cr.pkl", "rb"))
    recI = pickle.load(open(HERE / "data" / "records_inspire.pkl", "rb"))
    XC = pd.DataFrame([p["feat"] for p in recC])[FEATS21]
    XI = pd.DataFrame([p["feat"] for p in recI])[FEATS21]
    Xm = pd.concat([XC, XI]).astype(float).reset_index(drop=True)
    ym = np.r_[np.zeros(len(XC)), np.ones(len(XI))]
    pm = cross_val_predict(HistGradientBoostingClassifier(max_iter=200, random_state=0), Xm, ym, cv=5,
                           method="predict_proba")[:, 1]
    mem = dict(auroc=float(roc_auc_score(ym, pm)), n_mimic=len(XC), n_inspire=len(XI))
    # same check restricted to MIMIC-IV cardiovascular ICU patients (all years)
    cuC = np.array([unit.get(p["sid"], "") for p in recC])
    cvm = np.char.find(cuC.astype(str), "Cardiac Vascular") >= 0
    Xm2 = pd.concat([XC[cvm], XI]).astype(float).reset_index(drop=True)
    ym2 = np.r_[np.zeros(cvm.sum()), np.ones(len(XI))]
    pm2 = cross_val_predict(HistGradientBoostingClassifier(max_iter=200, random_state=0), Xm2, ym2, cv=5,
                            method="predict_proba")[:, 1]
    mem.update(auroc_cardiovascular=float(roc_auc_score(ym2, pm2)), n_mimic_cardiovascular=int(cvm.sum()))
    json.dump(mem, open(HERE / "results" / "membership.json", "w"), indent=1)
    print("(d) membership model", mem)

    # ---- (e) estimand: creatinine measured in all survivors without KRT ----
    erows = []
    for setting, comp, Yset, getE in (("MIMIC-IV primary test", compA, YA, lambda l: {"share": CP[(l, "share")], "assembled": CP[(l, "assembled")]}),
                                      ("INSPIRE", ins["comp"], YI, lambda l: EP[("external", l)])):
        for learner in ("LR", "GBM"):
            D, Kp, Mp, PF = decompose(getE(learner))
            for ci, (W, K, T, A, M, B) in enumerate(COMBOS):
                if M != "no_event":
                    continue
                cc = COMBOS.index((W, K, T, A, "complete_case", B))
                y = Yset[:, cc]                                     # determinable patients only
                d, k, m = D[W], Kp[(W, K)], Mp[(W, K, A)]
                p_full = d + (1 - d) * k + (1 - d) * (1 - k) * PF[ci]
                surv_nok = (comp[("d", W)] == 0) & (comp[("k", W, K)] == 0)
                wts = np.where(surv_nok, 1 / np.clip(m, 0.02, 1), 1.0)
                ok = ~np.isnan(y)
                res = metrics(np.where(ok, y, np.nan), p_full, wts)
                erows.append(dict(setting=setting, learner=learner, combo=ci, **dict(zip(KEYS, COMBOS[ci])),
                                  ipw_observed=res["observed"], mean_pred_all=float(p_full.mean()),
                                  ipw_auroc=res["auroc"], ipw_intercept=res["cal_intercept"],
                                  rate_no_event=np.nanmean(Yset[:, ci]), rate_complete_case=np.nanmean(y)))
    ee = pd.DataFrame(erows)
    ee.to_csv(HERE / "results" / "ipw_estimand.csv", index=False)
    print("(e) estimand 'all survivors measured': IPW observed vs mean predicted (median over 108 definitions)")
    print(ee.groupby(["setting", "learner"])[["rate_no_event", "ipw_observed", "mean_pred_all", "rate_complete_case",
                                               "ipw_auroc", "ipw_intercept"]].median().round(3).to_string())
    print(ee[(ee.W != "discharge")].groupby(["setting", "learner", "W"])[["rate_no_event", "ipw_observed", "mean_pred_all",
                                                                          "rate_complete_case"]].median().round(3).to_string())

    # ---- (g) missing predictors ----
    miss = {}
    for name, rr in (("MIMIC-IV primary", recA), ("MIMIC-IV harmonised", recC), ("INSPIRE", recI)):
        Fm = pd.DataFrame([p["feat"] for p in rr])
        Fm = Fm[[c for c in Fm.columns if not c.startswith("x_")]]
        miss[name] = (Fm.isna().mean() * 100).round(1)
    mp = pd.DataFrame(miss)
    mp.to_csv(HERE / "results" / "missing_predictors.csv")
    print("(g) missing predictors (%)\n", mp[(mp > 0).any(axis=1)].to_string())
