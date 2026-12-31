"""
Step 5 (Part 2): metrics, bootstrap and figure for the component-based model (reads data/comp_preds.pkl from 04).
Outputs: results/comp_multiverse.csv, results/comp_named_delta.csv, results/comp_share.csv, figures/components.png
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
from joblib import Parallel, delayed
from scipy.stats import rankdata

from make_core import COMBOS, KEYS, NAMED, make

HERE = Path(__file__).resolve().parent
recs = pickle.load(open(HERE / "data" / "records.pkl", "rb"))
year = np.array([p["year"] for p in recs])
test = year >= 2017
preds = pickle.load(open(HERE / "data" / "comp_preds.pkl", "rb"))


def ychunk(idx):
    rr = pickle.load(open(HERE / "data" / "records.pkl", "rb"))
    return [[make(rr[i], *c) for c in COMBOS] for i in idx]


N = len(recs)
parts = Parallel(n_jobs=24)(delayed(ychunk)(list(range(j, N, 24))) for j in range(24))
Y = np.full((N, len(COMBOS)), np.nan)
for j, part in enumerate(parts):
    Y[list(range(j, N, 24))] = np.array(part)


def auroc(y, p):
    r = rankdata(p)
    n1 = y.sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def calib(y, p):
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    ci = sm.GLM(y, np.ones_like(lp), family=sm.families.Binomial(), offset=lp).fit().params[0]
    cs = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1]
    return ci, cs


rows = []
named_idx = {n: COMBOS.index(c) for n, c in NAMED.items()}
inv = {v: k for k, v in named_idx.items()}
for learner in ("LR", "GBM"):
    for ci, cmb in enumerate(COMBOS):
        y = Y[test, ci]
        ok = ~np.isnan(y)
        for kind in ("assembled", "dedicated"):
            p = preds[(learner, kind)][ci][ok]
            yy = y[ok].astype(int)
            c_i, c_s = calib(yy, p)
            rows.append(dict(learner=learner, kind=kind, combo=ci, named=inv.get(ci, ""), **dict(zip(KEYS, cmb)),
                             n=int(ok.sum()), rate=yy.mean(), auroc=auroc(yy, p), brier=np.mean((p - yy) ** 2),
                             cal_intercept=c_i, cal_slope=c_s, mean_pred=p.mean()))
mv = pd.DataFrame(rows)
mv.to_csv(HERE / "results" / "comp_multiverse.csv", index=False)
w = mv.pivot_table(index=["learner", "combo", "named"], columns="kind",
                   values=["auroc", "cal_intercept", "cal_slope", "brier"]).reset_index()
w.columns = ["_".join([c for c in col if c]) for col in w.columns]
w["d_auroc"] = w.auroc_assembled - w.auroc_dedicated
print("\nmultiverse (216 definitions): assembled minus dedicated AUROC")
print(w.groupby("learner").d_auroc.describe(percentiles=[.05, .5, .95]).round(4).to_string())
print("calibration intercept |.|<=0.2: assembled",
      w.groupby("learner").cal_intercept_assembled.apply(lambda s: (s.abs() <= 0.2).mean()).round(3).to_dict(),
      "dedicated", w.groupby("learner").cal_intercept_dedicated.apply(lambda s: (s.abs() <= 0.2).mean()).round(3).to_dict())
print("calibration slope assembled median", w.groupby("learner").cal_slope_assembled.median().round(3).to_dict(),
      "dedicated", w.groupby("learner").cal_slope_dedicated.median().round(3).to_dict())
w["pass"] = (w.d_auroc >= -0.02) & (w.cal_intercept_assembled.abs() <= 0.2)
print("definitions meeting the success criterion:", w.groupby("learner")["pass"].sum().to_dict(), "of 216")

# named definitions: bootstrap of the AUROC difference
rng = np.random.default_rng(2027)


def boot_all(learner, ci, B=1000):
    """Paired patient bootstrap in one process (avoids copying the predictions to workers)."""
    y = Y[test, ci]
    ok = np.where(~np.isnan(y))[0]
    pa, pdd = preds[(learner, "assembled")][ci], preds[(learner, "dedicated")][ci]
    out = []
    for s in rng.integers(0, 2**31, B):
        idx = np.random.default_rng(s).choice(ok, len(ok))
        yy = y[idx].astype(int)
        out.append(auroc(yy, pa[idx]) - auroc(yy, pdd[idx]))
    return out


nd = []
for learner in ("LR", "GBM"):
    for n, ci in named_idx.items():
        bs = boot_all(learner, ci)
        r = w[(w.learner == learner) & (w.combo == ci)].iloc[0]
        nd.append(dict(learner=learner, definition=n, auroc_assembled=r.auroc_assembled,
                       auroc_dedicated=r.auroc_dedicated, d_auroc=r.d_auroc, lo=np.quantile(bs, .025),
                       hi=np.quantile(bs, .975), cal_int_assembled=r.cal_intercept_assembled,
                       cal_int_dedicated=r.cal_intercept_dedicated, cal_slope_assembled=r.cal_slope_assembled,
                       cal_slope_dedicated=r.cal_slope_dedicated, passed=bool(r["pass"])))
nd = pd.DataFrame(nd)
nd.to_csv(HERE / "results" / "comp_named_delta.csv", index=False)
print("\nnamed definitions\n", nd.round(3).to_string())

# share of predicted risk by component (test years, GBM and LR)
sr = []
for learner in ("LR", "GBM"):
    for n, ci in named_idx.items():
        d, k, f = preds[(learner, "share")][ci]
        tot = d + k + f
        sr.append(dict(learner=learner, definition=n, mean_risk=preds[(learner, "assembled")][ci].mean(), death=d.sum() / tot.sum(),
                       krt=k.sum() / tot.sum(), dysfunction=f.sum() / tot.sum()))
sr = pd.DataFrame(sr)
sr.to_csv(HERE / "results" / "comp_share.csv", index=False)
print("\nshare of predicted risk\n", sr.round(3).to_string())

# ---- figure ----
plt.rcParams.update({"font.size": 12})
pal = sns.color_palette("colorblind")
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
ax = axes[0]
for i, learner in enumerate(("LR", "GBM")):
    s = w[w.learner == learner]
    ax.scatter(s.auroc_dedicated, s.auroc_assembled, s=14, alpha=0.7, color=pal[i],
               label=("Logistic" if learner == "LR" else "Gradient boosting") + f" (n={len(s)} definitions)")
lo_, hi_ = w[["auroc_dedicated", "auroc_assembled"]].min().min() - 0.01, w[["auroc_dedicated", "auroc_assembled"]].max().max() + 0.01
ax.plot([lo_, hi_], [lo_, hi_], color="grey", lw=1)
ax.plot([lo_, hi_], [lo_ - 0.02, hi_ - 0.02], color="grey", lw=1, ls="--")
ax.set_xlabel("AUROC, dedicated model per definition")
ax.set_ylabel("AUROC, one component model (assembled)")
ax.legend(frameon=False, fontsize=11)
ax.set_title("A  Discrimination (test years)")
ax = axes[1]
for i, learner in enumerate(("LR", "GBM")):
    s = w[w.learner == learner]
    ax.scatter(s.cal_intercept_dedicated, s.cal_intercept_assembled, s=14, alpha=0.7, color=pal[i])
ax.axhspan(-0.2, 0.2, color="grey", alpha=0.12, lw=0)
ax.axvspan(-0.2, 0.2, color="grey", alpha=0.12, lw=0)
ax.axhline(0, color="grey", lw=0.8)
ax.axvline(0, color="grey", lw=0.8)
ax.set_xlabel("Calibration intercept, dedicated model")
ax.set_ylabel("Calibration intercept, assembled")
ax.set_title("B  Calibration-in-the-large (shaded: ±0.2)")
for a in axes:
    sns.despine(ax=a)
plt.tight_layout()
plt.savefig(HERE / "figures" / "components.png", dpi=300, bbox_inches="tight")
print("done")
