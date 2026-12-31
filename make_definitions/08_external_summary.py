"""
Step 8: metrics for the harmonised internal reference and the INSPIRE external validation (PROTOCOL.md section 11).
Reads data/ext_preds.pkl and data/ext_labels.pkl (07_external.py).
Outputs: results/ext_multiverse.csv (all fits x 216 definitions x assembled/dedicated), results/ext_named.csv
(D1-D7 with bootstrap CI of the AUROC difference, success flags), results/ext_cross.csv (cross-definition transfer of
dedicated models in INSPIRE), results/ext_sensitivity.csv, results/ext_share.csv, figures/external.png
"""
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from scipy.stats import rankdata

from make_core import COMBOS, KEYS, NAMED

HERE = Path(__file__).resolve().parent
P = pickle.load(open(HERE / "data" / "ext_preds.pkl", "rb"))
LB = pickle.load(open(HERE / "data" / "ext_labels.pkl", "rb"))
NAMED_IDX = {n: COMBOS.index(c) for n, c in NAMED.items()}
INV = {v: k for k, v in NAMED_IDX.items()}
mc, ins = LB["mimic_cr"], LB["inspire"]
Y_TEST = {"internal": mc["Y"][mc["year"] >= 2017], "external": ins["Y"], "orig": ins["Y"]}
LEARNERS = [l for l in ("LR", "GBM") if ("external", l) in P]


def auroc(y, p):
    r = rankdata(p)
    n1 = y.sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def calib(y, p):
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    ci = sm.GLM(y, np.ones_like(lp), family=sm.families.Binomial(), offset=lp).fit().params[0]
    cs = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1]
    return ci, cs


def metrics(y, p):
    ok = ~np.isnan(y)
    yy, pp = y[ok].astype(int), p[ok]
    if yy.sum() < 5 or yy.sum() > len(yy) - 5:
        return dict(n=int(ok.sum()), events=int(yy.sum()), rate=yy.mean(), auroc=np.nan, brier=np.nan,
                    cal_intercept=np.nan, cal_slope=np.nan, mean_pred=pp.mean())
    c_i, c_s = calib(yy, pp)
    return dict(n=int(ok.sum()), events=int(yy.sum()), rate=yy.mean(), auroc=auroc(yy, pp),
                brier=np.mean((pp - yy) ** 2), cal_intercept=c_i, cal_slope=c_s, mean_pred=pp.mean())


def evaluate(fit, learner, rows=None, subset=""):
    Y = Y_TEST[fit] if rows is None else Y_TEST[fit][rows]
    out = []
    for kind in ("assembled", "dedicated"):
        for ci, p in P[(fit, learner)][kind].items():
            p = p if rows is None else p[rows]
            out.append(dict(fit=fit, subset=subset, learner=learner, kind=kind, combo=ci, named=INV.get(ci, ""),
                            **dict(zip(KEYS, COMBOS[ci])), **metrics(Y[:, ci], p)))
    return out


rows = []
for fit in ("internal", "external", "orig"):
    for learner in LEARNERS:
        rows += evaluate(fit, learner)
mv = pd.DataFrame(rows)
mv.to_csv(HERE / "results" / "ext_multiverse.csv", index=False)
w = mv.pivot_table(index=["fit", "learner", "combo", "named"], columns="kind",
                   values=["auroc", "cal_intercept", "cal_slope", "brier"]).reset_index()
w.columns = ["_".join([c for c in col if c]) for col in w.columns]
w["d_auroc"] = w.auroc_assembled - w.auroc_dedicated
w["pass"] = (w.d_auroc >= -0.02) & (w.cal_intercept_assembled.abs() <= 0.2)
print("216 definitions: assembled minus dedicated AUROC")
print(w[w.fit != "orig"].groupby(["fit", "learner"]).d_auroc.describe(percentiles=[.05, .5, .95]).round(4).to_string())
print("success criterion met (of 216):", w[w.fit != "orig"].groupby(["fit", "learner"])["pass"].sum().to_dict())
print("|intercept|<=0.2 assembled:", w[w.fit != "orig"].groupby(["fit", "learner"]).cal_intercept_assembled
      .apply(lambda s: round((s.abs() <= 0.2).mean(), 3)).to_dict(),
      "dedicated:", w[w.fit != "orig"].groupby(["fit", "learner"]).cal_intercept_dedicated
      .apply(lambda s: round((s.abs() <= 0.2).mean(), 3)).to_dict())

# ---- named definitions: paired bootstrap of the AUROC difference ----
rng = np.random.default_rng(2027)


def boot(fit, learner, ci, B=1000):
    y = Y_TEST[fit][:, ci]
    ok = np.where(~np.isnan(y))[0]
    pa, pdd = P[(fit, learner)]["assembled"][ci], P[(fit, learner)]["dedicated"][ci]
    out = []
    for s in rng.integers(0, 2**31, B):
        idx = np.random.default_rng(s).choice(ok, len(ok))
        yy = y[idx].astype(int)
        if 0 < yy.sum() < len(yy):
            out.append(auroc(yy, pa[idx]) - auroc(yy, pdd[idx]))
    return np.quantile(out, [.025, .975])


nd = []
for fit in ("internal", "external"):
    for learner in LEARNERS:
        for n, ci in NAMED_IDX.items():
            r = w[(w.fit == fit) & (w.learner == learner) & (w.combo == ci)].iloc[0]
            m = mv[(mv.fit == fit) & (mv.learner == learner) & (mv.combo == ci) & (mv.kind == "assembled")].iloc[0]
            lo, hi = boot(fit, learner, ci)
            nd.append(dict(fit=fit, learner=learner, definition=n, n=m.n, events=m.events, rate=m.rate,
                           auroc_assembled=r.auroc_assembled, auroc_dedicated=r.auroc_dedicated, d_auroc=r.d_auroc,
                           lo=lo, hi=hi, cal_int_assembled=r.cal_intercept_assembled,
                           cal_int_dedicated=r.cal_intercept_dedicated, cal_slope_assembled=r.cal_slope_assembled,
                           cal_slope_dedicated=r.cal_slope_dedicated, brier_assembled=r.brier_assembled,
                           brier_dedicated=r.brier_dedicated, passed=bool(r["pass"])))
nd = pd.DataFrame(nd)
nd.to_csv(HERE / "results" / "ext_named.csv", index=False)
pd.set_option("display.width", 250)
print("\nnamed definitions\n", nd.drop(columns=["brier_assembled", "brier_dedicated"]).round(3).to_string())

# ---- secondary (b): cross-definition transfer of dedicated models in INSPIRE ----
cr = []
for learner in LEARNERS:
    for nm, cm in NAMED_IDX.items():
        for nt, ct in NAMED_IDX.items():
            y = ins["Y"][:, ct]
            a = metrics(y, P[("external", learner)]["dedicated"][cm])
            own = metrics(y, P[("external", learner)]["dedicated"][ct])
            asm = metrics(y, P[("external", learner)]["assembled"][ct])
            cr.append(dict(learner=learner, model=nm[:2], target=nt[:2], auroc=a["auroc"], d_vs_own=a["auroc"] - own["auroc"],
                           cal_intercept=a["cal_intercept"], d_assembled_vs_own=asm["auroc"] - own["auroc"],
                           transportable=(a["auroc"] - own["auroc"] >= -0.02) and abs(a["cal_intercept"]) <= 0.2))
cr = pd.DataFrame(cr)
cr.to_csv(HERE / "results" / "ext_cross.csv", index=False)
off = cr[cr.model != cr.target]
print("\ncross-definition transfer in INSPIRE (42 off-diagonal pairs): transportable",
      off.groupby("learner").transportable.sum().to_dict(), "| median d", off.groupby("learner").d_vs_own.median().round(3).to_dict(),
      "| worst", off.groupby("learner").d_vs_own.min().round(3).to_dict())

# ---- sensitivity analyses (named definitions, external fit) ----
sens = []
masks = {"all INSPIRE": np.ones(ins["n"], bool), "no capped creatinine": ins["capped"] == 0,
         "cardiothoracic surgery": ins["dept"] == "CTS", "other surgery": ins["dept"] != "CTS"}
for label, mk in masks.items():
    for learner in LEARNERS:
        for kind_fit in ("external", "orig"):
            for n, ci in NAMED_IDX.items():
                for kind in ("assembled", "dedicated"):
                    p = P[(kind_fit, learner)][kind][ci][mk]
                    sens.append(dict(subset=label, n_subset=int(mk.sum()), fit=kind_fit, learner=learner,
                                     definition=n[:2], kind=kind, **metrics(ins["Y"][mk, ci], p)))
sens = pd.DataFrame(sens)
sens.to_csv(HERE / "results" / "ext_sensitivity.csv", index=False)
sv = sens.pivot_table(index=["subset", "fit", "learner", "definition"], columns="kind",
                      values=["auroc", "cal_intercept"]).round(3)
print("\nsensitivity analyses\n", sv.to_string())

# ---- share of predicted risk (INSPIRE vs internal) ----
sr = []
for fit in ("internal", "external"):
    for learner in LEARNERS:
        for n, ci in NAMED_IDX.items():
            d, k, f = P[(fit, learner)]["share"][ci]
            tot = d + k + f
            sr.append(dict(fit=fit, learner=learner, definition=n, mean_risk=P[(fit, learner)]["assembled"][ci].mean(),
                           death=d.sum() / tot.sum(), krt=k.sum() / tot.sum(), dysfunction=f.sum() / tot.sum()))
sr = pd.DataFrame(sr)
sr.to_csv(HERE / "results" / "ext_share.csv", index=False)
print("\nshare of predicted risk\n", sr.round(3).to_string())

# ---- figure: A AUROC assembled vs dedicated in INSPIRE; B calibration intercepts; C decile calibration D1-D7 ----
plt.rcParams.update({"font.size": 12})
pal = sns.color_palette("colorblind")
fig, axes = plt.subplots(1, 3, figsize=(20, 6.3))
we = w[w.fit == "external"]
ax = axes[0]
for i, learner in enumerate(LEARNERS):
    s = we[we.learner == learner]
    ax.scatter(s.auroc_dedicated, s.auroc_assembled, s=14, alpha=0.7, color=pal[i],
               label=("Logistic" if learner == "LR" else "Gradient boosting") + f" (n={len(s)} definitions)")
lo_ = we[["auroc_dedicated", "auroc_assembled"]].min().min() - 0.01
hi_ = we[["auroc_dedicated", "auroc_assembled"]].max().max() + 0.01
ax.plot([lo_, hi_], [lo_, hi_], color="grey", lw=1)
ax.plot([lo_, hi_], [lo_ - 0.02, hi_ - 0.02], color="grey", lw=1, ls="--")
ax.set_xlabel("AUROC, dedicated model per definition")
ax.set_ylabel("AUROC, one component model (assembled)")
ax.legend(frameon=False, fontsize=11)
ax.set_title(f"A  Discrimination, INSPIRE (n={ins['n']:,} patients)")
ax = axes[1]
for i, learner in enumerate(LEARNERS):
    s = we[we.learner == learner]
    ax.scatter(s.cal_intercept_dedicated, s.cal_intercept_assembled, s=14, alpha=0.7, color=pal[i])
ax.axhspan(-0.2, 0.2, color="grey", alpha=0.12, lw=0)
ax.axvspan(-0.2, 0.2, color="grey", alpha=0.12, lw=0)
ax.axhline(0, color="grey", lw=0.8)
ax.axvline(0, color="grey", lw=0.8)
ax.set_xlabel("Calibration intercept, dedicated model")
ax.set_ylabel("Calibration intercept, assembled")
ax.set_title("B  Calibration-in-the-large, INSPIRE (shaded: ±0.2)")
ax = axes[2]
lg = "GBM" if "GBM" in LEARNERS else LEARNERS[0]
for i, (n, ci) in enumerate(NAMED_IDX.items()):
    y = ins["Y"][:, ci]
    ok = ~np.isnan(y)
    p = P[("external", lg)]["assembled"][ci][ok]
    q = pd.qcut(p, 10, labels=False, duplicates="drop")
    g = pd.DataFrame({"p": p, "y": y[ok], "q": q}).groupby("q").mean()
    ax.plot(g.p, g.y, marker="o", ms=4, lw=1.3, color=pal[i % len(pal)], label=f"{n[:2]} (n={int(ok.sum()):,})")
ax.plot([0, 1], [0, 1], color="grey", lw=1)
mx = 0.9
ax.set_xlim(0, mx)
ax.set_ylim(0, mx)
ax.set_xlabel("Predicted risk, assembled (decile mean)")
ax.set_ylabel("Observed MAKE proportion")
ax.legend(frameon=False, fontsize=10, title="Definition", title_fontsize=11)
ax.set_title(f"C  Calibration by decile, INSPIRE ({'gradient boosting' if lg == 'GBM' else 'logistic'})")
for a in axes:
    sns.despine(ax=a)
plt.tight_layout()
plt.savefig(HERE / "figures" / "external.png", dpi=300, bbox_inches="tight")
print("done")
