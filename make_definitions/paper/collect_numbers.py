"""Collect all numbers used in the manuscript into paper/numbers.json (aggregates only)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from make_core import COMBOS, NAMED  # noqa: E402

R = Path(__file__).resolve().parents[1] / "results"
OUT = Path(__file__).resolve().parent / "numbers.json"
N = {}


def recs(df):
    return json.loads(df.to_json(orient="records"))


def flow(f):
    return {s["step"]: s["n"] for s in json.load(open(R / f))}


N["flow"], N["flow_cr"], N["flow_ins"] = flow("flow.json"), flow("flow_cr.json"), flow("flow_inspire.json")
mv = pd.read_csv(R / "multiverse.csv")
N["mv"] = dict(median=mv.rate.median(), min=mv.rate.min(), max=mv.rate.max(), q1=mv.rate.quantile(.25),
               q3=mv.rate.quantile(.75), n=len(mv))
an = pd.read_csv(R / "multiverse_anova.csv", index_col=0)
N["anova"] = {k.replace("C(", "").replace(")", ""): v for k, v in an.share.items()}
N["flip"] = json.load(open(R / "flip.json"))
N["named_rates"] = recs(pd.read_csv(R / "named_rates.csv"))
k = pd.read_csv(R / "kappa.csv", index_col=0).to_numpy()
N["kappa"] = dict(min=k[np.triu_indices(7, 1)].min(), max=k[np.triu_indices(7, 1)].max())
ce = pd.read_csv(R / "cross_eval.csv")
cd = pd.read_csv(R / "cross_delta.csv")
own = ce[ce.model == ce.target]
N["own"] = recs(own[["learner", "target", "n", "events", "auroc", "cal_intercept", "cal_slope"]])
D7 = [t for t in ce.target.unique() if t[0] == "D"]
off = cd[(cd.model != cd.target) & cd.model.isin(D7) & cd.target.isin(D7)].merge(
    ce[["learner", "model", "target", "cal_intercept"]], on=["learner", "model", "target"])
off["transportable"] = (off.delta >= -0.02) & (off.cal_intercept.abs() <= 0.2)
N["cross"] = {l: dict(n=len(g), transportable=int(g.transportable.sum()), median=g.delta.median(), worst=g.delta.min(),
                      ci_excl0=int((g.hi < 0).sum()),
                      pairs=[f"{a[:2]}→{b[:2]}" for a, b in g[g.transportable][["model", "target"]].to_numpy()])
              for l, g in off.groupby("learner")}
cn = pd.read_csv(R / "comp_named_delta.csv")
N["comp_named"] = recs(cn)
cm = pd.read_csv(R / "comp_multiverse.csv")
w = cm.pivot_table(index=["learner", "combo"], columns="kind", values=["auroc", "cal_intercept", "cal_slope"])
w.columns = ["_".join(c) for c in w.columns]
w["d"] = w.auroc_assembled - w.auroc_dedicated
w["pass"] = (w.d >= -0.02) & (w.cal_intercept_assembled.abs() <= 0.2)
N["comp_mv"] = {l: dict(median=g.d.median(), min=g.d.min(), max=g.d.max(), npass=int(g["pass"].sum()),
                        int_ok=(g.cal_intercept_assembled.abs() <= 0.2).mean(),
                        slope_asm_min=g.cal_slope_assembled.min(), slope_asm_max=g.cal_slope_assembled.max())
                for l, g in w.reset_index().groupby("learner")}
N["comp_share"] = recs(pd.read_csv(R / "comp_share.csv"))
N["ext_named"] = recs(pd.read_csv(R / "ext_named.csv"))
em = pd.read_csv(R / "ext_multiverse.csv")
we = em.pivot_table(index=["fit", "learner", "combo"], columns="kind", values=["auroc", "cal_intercept"])
we.columns = ["_".join(c) for c in we.columns]
we["d"] = we.auroc_assembled - we.auroc_dedicated
we["pass"] = (we.d >= -0.02) & (we.cal_intercept_assembled.abs() <= 0.2)
N["ext_mv"] = {f"{f}|{l}": dict(median=g.d.median(), p5=g.d.quantile(.05), p95=g.d.quantile(.95), min=g.d.min(),
                                max=g.d.max(), npass=int(g["pass"].sum()),
                                int_med_asm=g.cal_intercept_assembled.median(),
                                int_med_ded=g.cal_intercept_dedicated.median(),
                                int_min=g.cal_intercept_assembled.min(), int_max=g.cal_intercept_assembled.max())
               for (f, l), g in we.reset_index().groupby(["fit", "learner"])}
ec = pd.read_csv(R / "ext_cross.csv")
eo = ec[ec.model != ec.target]
N["ext_cross"] = {l: dict(median=g.d_vs_own.median(), worst=g.d_vs_own.min(), within002=int((g.d_vs_own >= -0.02).sum()),
                          n=len(g)) for l, g in eo.groupby("learner")}
es = pd.read_csv(R / "ext_sensitivity.csv")
N["ext_sens"] = recs(es[es.kind == "assembled"][["subset", "n_subset", "fit", "learner", "definition", "auroc",
                                                   "cal_intercept"]])
N["ext_sens_ded"] = recs(es[es.kind == "dedicated"][["subset", "fit", "learner", "definition", "auroc", "cal_intercept"]])
N["ext_share"] = recs(pd.read_csv(R / "ext_share.csv"))
ri = pd.read_csv(R / "recal_intercepts.csv")
N["recal_int"] = {l: g.drop(columns="learner").median().to_dict() for l, g in ri.groupby("learner")}
N["comprecal_named"] = recs(pd.read_csv(R / "comprecal_named.csv"))
cr = pd.read_csv(R / "comprecal_multiverse.csv")
N["comprecal_mv"] = recs(cr.groupby(["learner", "kind"]).apply(
    lambda g: pd.Series(dict(share_ok=(g.cal_intercept.abs() <= 0.2).mean(), int_med=g.cal_intercept.median(),
                             slope_med=g.cal_slope.median(), auroc_med=g.auroc.median(),
                             brier_med=g.brier.median()))).reset_index())
crw = cr.pivot_table(index=["learner", "combo"], columns="kind", values="auroc")
N["comprecal_d"] = {l: dict(median=(g["assembled, per-component (33)"] - g["dedicated, per-definition intercept (216)"]).median(),
                            p5=(g["assembled, per-component (33)"] - g["dedicated, per-definition intercept (216)"]).quantile(.05),
                            p95=(g["assembled, per-component (33)"] - g["dedicated, per-definition intercept (216)"]).quantile(.95))
                    for l, g in crw.reset_index().groupby("learner")}
ok_t = cr[cr.kind == "assembled, per-component (33)"].assign(ok=lambda d: d.cal_intercept.abs() <= 0.2)
N["comprecal_by_T"] = recs(ok_t.groupby(["learner", "T"]).ok.mean().reset_index())
bl = pd.read_csv(R / "binning_labels.csv")
N["bin_labels"] = recs(bl.head(7))
bn = pd.read_csv(R / "binning_named.csv")
piv = bn.pivot_table(index=["learner", "definition", "kind"], columns="scenario", values=["auroc", "cal_intercept"])
piv.columns = ["_".join(c) for c in piv.columns]
piv["d_auroc"] = piv.auroc_both - piv.auroc_original
piv["d_int"] = piv.cal_intercept_both - piv.cal_intercept_original
N["bin"] = dict(d_auroc_min=piv.d_auroc.min(), d_auroc_max=piv.d_auroc.max(), d_int_min=piv.d_int.min(),
                d_int_max=piv.d_int.max(), kappa_min=bl.head(7).kappa.min(), kappa_max=bl.head(7).kappa.max())

# ---------------- revision additions (PROTOCOL.md section 15) ----------------
N["mv_by_M"] = {m: dict(min=g.rate.min(), max=g.rate.max(), median=g.rate.median(), n=len(g)) for m, g in mv.groupby("M")}
N["ext_below"] = {f"{f}|{l}": dict(n_below=int((g.d < -0.02).sum()), min=g.d.min())
                  for (f, l), g in we.reset_index().groupby(["fit", "learner"])}
tu = pd.read_csv(R / "transfer_update.csv")
tu = tu[tu.source != tu.target].copy()
tu["auc_ok"], tu["auc_ok_ci"] = tu.d_auroc >= -0.02, tu.d_lo >= -0.02
tu["cal_ok"] = tu.cal_intercept.abs() <= 0.2
tu["both"] = tu.auc_ok & tu.cal_ok
def tsum(d):
    return {f"{l}|{u}": dict(n=len(g), auc_ok=int(g.auc_ok.sum()), auc_ok_ci=int(g.auc_ok_ci.sum()),
                             cal_ok=int(g.cal_ok.sum()), both=int(g.both.sum()), median=g.d_auroc.median(),
                             min=g.d_auroc.min(), slope_med=g.cal_slope.median())
            for (l, u), g in d.groupby(["learner", "update"])}
N["transfer"] = tsum(tu)
N["transfer_noD6"] = tsum(tu[(tu.source != "D6") & (tu.target != "D6")])
sc = pd.read_csv(R / "simple_comparators.csv")
sc["pass"] = (sc.d_auroc >= -0.02) & (sc.cal_intercept.abs() <= 0.2)
N["simple"] = {f"{l}|{c}": dict(d_median=g.d_auroc.median(), d_min=g.d_auroc.min(), d_max=g.d_auroc.max(),
                                int_ok=(g.cal_intercept.abs() <= 0.2).mean(), npass=int(g["pass"].sum()),
                                slope_med=g.cal_slope.median(), brier_med=g.brier.median(),
                                auc_ok=int((g.d_auroc >= -0.02).sum()))
               for (l, c), g in sc.groupby(["learner", "comparator"])}
nidx = {COMBOS.index(c): n[:2] for n, c in NAMED.items()}
scn = sc[sc.combo.isin(nidx)].assign(definition=lambda d: d.combo.map(nidx))
N["simple_named"] = recs(scn[["learner", "comparator", "definition", "d_auroc", "auroc", "cal_intercept", "cal_slope", "pass"]])
cv = pd.read_csv(R / "component_validation.csv")
cv.loc[cv.cal_slope.abs() > 20, "cal_slope"] = np.nan
cv["compo"] = cv.component.str.split(" ").str[0]
N["compval"] = recs(cv.groupby(["setting", "learner", "component"]).agg(
    auroc_med=("auroc", "median"), auroc_min=("auroc", "min"), auroc_max=("auroc", "max"),
    int_med=("cal_intercept", "median"), int_min=("cal_intercept", "min"), int_max=("cal_intercept", "max"),
    slope_med=("cal_slope", "median"), slope_min=("cal_slope", "min"), slope_max=("cal_slope", "max"),
    n_rows=("auroc", "size")).reset_index())
kd = cv[cv.component.str.startswith("KRT")]
N["compval_krt"] = recs(kd.groupby(["setting", "learner", "K"]).agg(
    int_min=("cal_intercept", "min"), int_max=("cal_intercept", "max"), events_min=("events", "min"),
    events_max=("events", "max"), mean_pred=("mean_pred", "median"), observed=("observed", "median")).reset_index())
dys = cv[cv.component.str.startswith("dysfunction")]
N["compval_dys_T"] = recs(dys.groupby(["setting", "learner", "T"]).cal_intercept.median().reset_index())
N["named_ci"] = recs(pd.read_csv(R / "named_ci.csv"))
st = pd.read_csv(R / "strata.csv")
sw = st.pivot_table(index=["stratum", "n_stratum", "learner", "definition"], columns="kind",
                    values=["auroc", "cal_intercept"]).reset_index()
sw.columns = ["_".join([c for c in col if c]) for col in sw.columns]
sw["d"] = sw.auroc_assembled - sw.auroc_dedicated
sw["pass"] = (sw.d >= -0.02) & (sw.cal_intercept_assembled.abs() <= 0.2)
N["strata"] = recs(sw.groupby(["stratum", "n_stratum", "learner"]).agg(
    d_min=("d", "min"), d_max=("d", "max"), auc_min=("auroc_assembled", "min"), auc_max=("auroc_assembled", "max"),
    int_min=("cal_intercept_assembled", "min"), int_max=("cal_intercept_assembled", "max"),
    npass=("pass", "sum")).reset_index())
sg_ = pd.read_csv(R / "surgical_subgroups.csv")
sg_ = sg_[sg_.kind == "assembled"]
N["surg"] = recs(sg_.groupby(["group", "n_group", "learner"]).agg(
    death30=("death30", "first"), auc_min=("auroc", "min"), auc_max=("auroc", "max"),
    int_min=("cal_intercept", "min"), int_max=("cal_intercept", "max"),
    slope_min=("cal_slope", "min"), slope_max=("cal_slope", "max")).reset_index())
N["membership"] = json.load(open(R / "membership.json"))
ip = pd.read_csv(R / "ipw_estimand.csv")
N["ipw"] = recs(ip.groupby(["setting", "learner"])[["rate_no_event", "ipw_observed", "mean_pred_all",
                                                     "rate_complete_case", "ipw_auroc", "ipw_intercept"]]
                .median().reset_index())
mp = pd.read_csv(R / "missing_predictors.csv", index_col=0)
N["missing_pred"] = {c: mp[c][mp[c] > 0].round(1).to_dict() for c in mp.columns}
spl = pd.read_csv(R / "comprecal_splits.csv")
N["comprecal_splits"] = recs(spl.groupby(["learner", "kind"]).ok.agg(
    mean="mean", lo=lambda s_: s_.quantile(.025), hi=lambda s_: s_.quantile(.975)).reset_index())
N["comprecal_by_T_all"] = recs(cr.assign(ok=lambda d: d.cal_intercept.abs() <= 0.2)
                               .groupby(["learner", "kind", "T"]).ok.mean().reset_index())
t1 = pd.read_csv(R / "table1.csv", dtype=str).fillna("")
N["table1"] = recs(t1)
json.dump(N, open(OUT, "w"), indent=1, default=float)
print("written", OUT, "keys:", list(N))
for k_ in ("mv", "anova", "kappa", "cross", "comp_mv", "ext_cross", "recal_int", "comprecal_d", "bin"):
    print(k_, json.dumps(N[k_], default=float)[:600])
