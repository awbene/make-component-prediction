"""
Step 3: prediction models for each MAKE definition (development years) and cross-evaluation on the test years.
Outputs: results/cross_eval.csv (model x target x learner), results/cross_delta.csv (bootstrap CI of
cross-definition minus own-definition AUROC), results/rank_agreement.csv, results/coefficients.csv,
results/gbm_importance.csv, figures/cross_eval.png, figures/coefficients.png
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
from scipy.stats import rankdata, spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
recs = pickle.load(open(HERE / "data" / "records.pkl", "rb"))
lab = pd.read_parquet(HERE / "data" / "labels.parquet")
X = pd.DataFrame([p["feat"] for p in recs]).astype(float)
assert (lab.sid.to_numpy() == np.array([p["sid"] for p in recs])).all()
LOG = ["cr_last", "cr_ratio", "cr_peak_ratio", "baseline_cr", "bun", "lac"]
LOG1P = ["furo_mg", "vaso_h", "ino_h", "pre_icu_days", "uo_mean", "uo_h_anuria"]
Xl = X.copy()
for c in LOG:
    Xl[c] = np.log(Xl[c].clip(lower=0.05))
for c in LOG1P:
    Xl[c] = np.log1p(Xl[c].clip(lower=0))
Xl["balance_ml"] = Xl["balance_ml"].clip(-10000, 20000) / 1000
dev = (lab.year <= 2016).to_numpy()
test = ~dev
TARGETS = [c for c in lab.columns if c[:1] in "DC"]
print("features:", X.shape[1], "| development", dev.sum(), "| test", test.sum())
print("missing (%):", (X.isna().mean() * 100).round(1)[X.isna().mean() > 0].to_dict())


def lr_model():
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                         LogisticRegression(C=1.0, max_iter=2000))


def gbm_model():
    return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, max_leaf_nodes=15, min_samples_leaf=50,
                                          early_stopping=False, random_state=0)


def auroc(y, p):
    r = rankdata(p)
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def calib(y, p):
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    inter = sm.GLM(y, np.ones_like(lp), family=sm.families.Binomial(), offset=lp).fit().params[0]
    slope = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1]
    return inter, slope


preds, coefs = {}, {}
for learner, mk in (("LR", lr_model), ("GBM", gbm_model)):
    XX = Xl if learner == "LR" else X
    for t in TARGETS:
        y = lab[t].to_numpy()
        tr = dev & ~np.isnan(y)
        m = mk().fit(XX[tr], y[tr].astype(int))
        preds[(learner, t)] = m.predict_proba(XX[test])[:, 1]
        if learner == "LR":
            coefs[t] = pd.Series(m[-1].coef_[0][:X.shape[1]], index=X.columns)
        else:
            yt = y[test]
            ok = ~np.isnan(yt)
            pim = permutation_importance(m, XX[test][ok], yt[ok].astype(int), scoring="roc_auc", n_repeats=5,
                                         random_state=0, n_jobs=24)
            coefs[("GBM", t)] = pd.Series(pim.importances_mean, index=X.columns)
        print(f"fitted {learner} {t}", flush=True)

rows = []
for (learner, mt), p in preds.items():
    for tt in TARGETS:
        y = lab[tt].to_numpy()[test]
        ok = ~np.isnan(y)
        yy, pp = y[ok].astype(int), p[ok]
        ci, cs = calib(yy, pp)
        rows.append(dict(learner=learner, model=mt, target=tt, n=int(ok.sum()), events=int(yy.sum()),
                         auroc=auroc(yy, pp), brier=np.mean((pp - yy) ** 2), cal_intercept=ci, cal_slope=cs,
                         mean_pred=pp.mean(), observed=yy.mean()))
ce = pd.DataFrame(rows)
ce.to_csv(HERE / "results" / "cross_eval.csv", index=False)
for learner in ("LR", "GBM"):
    print(f"\n{learner} AUROC (rows = model developed for, columns = evaluated on)")
    print(ce[ce.learner == learner].pivot(index="model", columns="target", values="auroc").round(3).to_string())
    print(f"{learner} calibration intercept")
    print(ce[ce.learner == learner].pivot(index="model", columns="target", values="cal_intercept").round(2).to_string())

# bootstrap: AUROC(model i on target j) - AUROC(model j on target j); paired patient resamples
rng = np.random.default_rng(2027)
B = 1000


def boot_one(seed, learner, tt):
    r = np.random.default_rng(seed)
    y = lab[tt].to_numpy()[test]
    ok = np.where(~np.isnan(y))[0]
    idx = r.choice(ok, len(ok))
    yy = y[idx].astype(int)
    own = auroc(yy, preds[(learner, tt)][idx])
    return [auroc(yy, preds[(learner, mt)][idx]) - own for mt in TARGETS] + [own]


drows = []
for learner in ("LR", "GBM"):
    for tt in TARGETS:
        bs = np.array(Parallel(n_jobs=24)(delayed(boot_one)(s, learner, tt) for s in rng.integers(0, 2**31, B)))
        own_pt = ce[(ce.learner == learner) & (ce.model == tt) & (ce.target == tt)].auroc.iloc[0]
        for i, mt in enumerate(TARGETS):
            pt = ce[(ce.learner == learner) & (ce.model == mt) & (ce.target == tt)].auroc.iloc[0] - own_pt
            drows.append(dict(learner=learner, model=mt, target=tt, own_auroc=own_pt,
                              own_lo=np.quantile(bs[:, -1], .025), own_hi=np.quantile(bs[:, -1], .975),
                              delta=pt, lo=np.quantile(bs[:, i], .025), hi=np.quantile(bs[:, i], .975)))
dl = pd.DataFrame(drows)
dl.to_csv(HERE / "results" / "cross_delta.csv", index=False)
print("\nLR delta AUROC (model on target minus own model), 95% CI")
x = dl[dl.learner == "LR"]
print(x.assign(s=x.apply(lambda r: f"{r.delta:+.3f} ({r.lo:+.3f};{r.hi:+.3f})", axis=1))
      .pivot(index="model", columns="target", values="s").to_string())

# ranking agreement
ra = []
for learner in ("LR", "GBM"):
    for a in TARGETS:
        for b in TARGETS:
            pa, pb = preds[(learner, a)], preds[(learner, b)]
            ta, tb = pa >= np.quantile(pa, .9), pb >= np.quantile(pb, .9)
            ra.append(dict(learner=learner, a=a, b=b, spearman=spearmanr(pa, pb)[0],
                           top10_overlap=(ta & tb).sum() / ta.sum()))
ra = pd.DataFrame(ra)
ra.to_csv(HERE / "results" / "rank_agreement.csv", index=False)
print("\nLR Spearman\n", ra[ra.learner == "LR"].pivot(index="a", columns="b", values="spearman").round(2).to_string())
print("LR top-10% overlap\n", ra[ra.learner == "LR"].pivot(index="a", columns="b", values="top10_overlap").round(2).to_string())
cf = pd.DataFrame({t: coefs[t] for t in TARGETS})
cf.to_csv(HERE / "results" / "coefficients.csv")
gi = pd.DataFrame({t: coefs[("GBM", t)] for t in TARGETS})
gi.to_csv(HERE / "results" / "gbm_importance.csv")
print("\nLR standardised coefficients\n", cf.round(2).to_string())
print("\nGBM permutation importance top 5 per target")
for t in TARGETS:
    print(t, gi[t].sort_values(ascending=False).head(5).round(3).to_dict())

# ---- figures ----
plt.rcParams.update({"font.size": 12})
pal = sns.color_palette("colorblind")
short = {t: t.split()[0] for t in TARGETS}
fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))
for ax, learner in zip(axes, ("LR", "GBM")):
    M = ce[ce.learner == learner].pivot(index="model", columns="target", values="auroc").loc[TARGETS, TARGETS]
    M = M.rename(index=short, columns=short)
    sns.heatmap(M, annot=True, fmt=".2f", cmap="viridis", ax=ax, cbar_kws={"label": "AUROC (test years)"},
                annot_kws={"fontsize": 10})
    ax.set_xlabel("Evaluated on definition")
    ax.set_ylabel("Model developed for definition")
    ax.set_title("Logistic regression" if learner == "LR" else "Gradient boosting")
plt.tight_layout()
plt.savefig(HERE / "figures" / "cross_eval.png", dpi=300, bbox_inches="tight")

top = cf.abs().max(axis=1).sort_values(ascending=False).head(15).index
fig, ax = plt.subplots(figsize=(12.5, 8))
Dn = [t for t in TARGETS if t.startswith("D")]
for i, t in enumerate(Dn + ["C1 death 30d", "C2 new KRT 30d"]):
    ax.scatter(cf.loc[top, t], np.arange(len(top)) + (i - 4) * 0.08, s=28,
               color=pal[i % 10], label=t, marker="o" if t.startswith("D") else "s", zorder=3)
ax.axvline(0, color="grey", lw=0.8)
ax.set_yticks(np.arange(len(top)))
ax.set_yticklabels(top)
ax.invert_yaxis()
ax.set_xlabel("Standardised log-odds coefficient (logistic regression)")
ax.legend(frameon=False, fontsize=10, loc="upper left", bbox_to_anchor=(1.01, 1))
sns.despine()
plt.tight_layout()
plt.savefig(HERE / "figures" / "coefficients.png", dpi=300, bbox_inches="tight")
print("saved figures")
