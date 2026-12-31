"""
Step 2: MAKE definition multiverse (216 definitions) + named definitions D1-D7 and components.
Outputs: data/labels.parquet (local only), results/multiverse.csv, results/multiverse_anova.csv,
results/named_rates.csv, results/kappa.csv, results/flip.json, figures/multiverse.png
"""
import itertools
import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.formula.api as smf
from joblib import Parallel, delayed
from sklearn.metrics import cohen_kappa_score

HERE = Path(__file__).resolve().parent
D = 24.0
recs = pickle.load(open(HERE / "data" / "records.pkl", "rb"))


def egfr(cr, age, female):
    k, a = (0.7, -0.241) if female else (0.9, -0.302)
    return 142 * min(cr / k, 1) ** a * max(cr / k, 1) ** -1.2 * 0.9938 ** age * (1.012 if female else 1)


LEVELS = dict(W=["discharge", "30d", "90d"], K=["any", "dependence"], T=["cr1.5", "cr2.0", "egfr25"],
              A=["last", "end"], M=["no_event", "complete_case"], B=["ref", "first", "backcalc"])


def make(p, W, K, T, A, M, B):
    """Returns (MAKE 0/1/NaN, component: 'death'|'krt'|'dysfunction'|'none'|'missing')."""
    L = p["L"]
    end = min(p["dis_h"], 30 * D) if W == "discharge" else (30 * D if W == "30d" else 90 * D)
    end = max(end, L)
    if p["death_h"] <= end:
        return 1.0, "death"
    ki, kp = p["krt_icu"], p["krt_post"]
    if K == "any":
        krt = bool(((ki[:, 0] > L) & (ki[:, 0] <= end)).any() or ((kp > L) & (kp <= end)).any())
    else:
        idx_end = min(p["dis_h"], end)
        krt = bool(((ki[:, 0] <= idx_end) & (ki[:, 1] >= idx_end - 72)).any()
                   or ((kp > idx_end - 84) & (kp <= idx_end)).any()           # ward codes are dated (midday)
                   or ((kp > p["dis_h"]) & (kp <= end)).any())
    if krt:
        return 1.0, "krt"
    t, v = p["cr_t"], p["cr_v"]
    if A == "last":
        s = (t > L) & (t <= end)
        val = v[s][-1] if s.any() else None
    elif W == "discharge":
        s = (t > end - 48) & (t <= end)
        val = v[s][-1] if s.any() else None
    else:
        lo, hi, tgt = ((23 * D, 37 * D, 30 * D) if W == "30d" else (60 * D, 120 * D, 90 * D))
        s = (t >= lo) & (t <= hi) & (t > L)
        val = v[s][np.argmin(np.abs(t[s] - tgt))] if s.any() else None
    if val is None:
        return (0.0, "missing") if M == "no_event" else (np.nan, "missing")
    b = p["base"][B]
    if T == "cr1.5":
        pos = val >= 1.5 * b
    elif T == "cr2.0":
        pos = val >= 2.0 * b
    else:
        pos = egfr(val, p["age"], p["female"]) <= 0.75 * egfr(b, p["age"], p["female"])
    return (1.0, "dysfunction") if pos else (0.0, "none")


combos = list(itertools.product(*LEVELS.values()))
keys = list(LEVELS)


def run_chunk(chunk):
    """Each worker loads the records once (avoids sending them with every task)."""
    rr = pickle.load(open(HERE / "data" / "records.pkl", "rb"))
    out = []
    for cmb in chunk:
        o = [make(p, *cmb) for p in rr]
        out.append((np.array([x[0] for x in o]), np.array([x[1] for x in o])))
    return out


chunks = [combos[i::24] for i in range(24)]
parts = Parallel(n_jobs=24)(delayed(run_chunk)(c) for c in chunks)
res = [None] * len(combos)
for i, part in enumerate(parts):
    for j, r_ in enumerate(part):
        res[i + 24 * j] = r_
year = np.array([p["year"] for p in recs])
rows = []
for cmb, (y, comp) in zip(combos, res):
    ok = ~np.isnan(y)
    rows.append(dict(zip(keys, cmb), n=int(ok.sum()), rate=float(np.nanmean(y)),
                     rate_dev=float(np.nanmean(y[year <= 2016])), rate_test=float(np.nanmean(y[year >= 2017])),
                     share_death=float((comp == "death").sum() / max(1, np.nansum(y))),
                     share_krt=float((comp == "krt").sum() / max(1, np.nansum(y))),
                     share_dysf=float((comp == "dysfunction").sum() / max(1, np.nansum(y))),
                     missing_frac=float((comp == "missing").mean())))
mv = pd.DataFrame(rows)
mv.to_csv(HERE / "results" / "multiverse.csv", index=False)
print(f"multiverse: {len(mv)} definitions; MAKE rate median {mv.rate.median():.3f}, "
      f"range {mv.rate.min():.3f}-{mv.rate.max():.3f}, IQR {mv.rate.quantile(.25):.3f}-{mv.rate.quantile(.75):.3f}")

# variance decomposition (balanced full factorial -> main-effect sums of squares are orthogonal)
fit = smf.ols("rate ~ C(W) + C(K) + C(T) + C(A) + C(M) + C(B)", data=mv).fit()
import statsmodels.api as sm
an = sm.stats.anova_lm(fit, typ=1)
an["share"] = an["sum_sq"] / an["sum_sq"].sum()
an.to_csv(HERE / "results" / "multiverse_anova.csv")
print(an[["sum_sq", "share"]].round(4).to_string())
for k in keys:
    print(k, mv.groupby(k).rate.agg(["median", "min", "max"]).round(3).to_dict("index"))

# patient-level status flips across the 108 'no_event' definitions
Y = np.column_stack([y for cmb, (y, _) in zip(combos, res) if cmb[4] == "no_event"])
pos_any, pos_all = (Y == 1).any(1), (Y == 1).all(1)
flip = dict(n=len(recs), positive_any=float(pos_any.mean()), positive_all=float(pos_all.mean()),
            status_depends_on_definition=float((pos_any & ~pos_all).mean()),
            among_positive_any_share_unstable=float((pos_any & ~pos_all).sum() / pos_any.sum()))
json.dump(flip, open(HERE / "results" / "flip.json", "w"), indent=1)
print("flip:", {k: round(v, 3) for k, v in flip.items()})

# named definitions
NAMED = {"D1 MAKE30-SMART": ("discharge", "any", "cr2.0", "last", "no_event", "ref"),
         "D2 MAKE30 cr1.5x": ("discharge", "any", "cr1.5", "last", "no_event", "ref"),
         "D3 MAKE30 eGFR-25%": ("discharge", "any", "egfr25", "last", "no_event", "ref"),
         "D4 MAKE-discharge": ("discharge", "dependence", "cr1.5", "end", "no_event", "ref"),
         "D5 MAKE90": ("90d", "dependence", "cr1.5", "end", "no_event", "ref"),
         "D6 MAKE90 complete-case": ("90d", "dependence", "cr1.5", "end", "complete_case", "ref"),
         "D7 MAKE30-SMART back-calc": ("discharge", "any", "cr2.0", "last", "no_event", "backcalc")}
lab = pd.DataFrame({"sid": [p["sid"] for p in recs], "year": year})
comp_named = {}
for name, cmb in NAMED.items():
    y, comp = res[combos.index(cmb)]
    lab[name] = y
    comp_named[name] = comp
lab["C1 death 30d"] = np.array([float(p["death_h"] <= 30 * D) for p in recs])
lab["C2 new KRT 30d"] = np.array([float(((p["krt_icu"][:, 0] > p["L"]) & (p["krt_icu"][:, 0] <= 30 * D)).any()
                                        or ((p["krt_post"] > p["L"]) & (p["krt_post"] <= 30 * D)).any()) for p in recs])
lab.to_parquet(HERE / "data" / "labels.parquet")
nr = []
for name in list(NAMED) + ["C1 death 30d", "C2 new KRT 30d"]:
    y = lab[name].to_numpy()
    r = dict(definition=name, n=int((~np.isnan(y)).sum()), rate=np.nanmean(y),
             rate_dev=np.nanmean(y[year <= 2016]), rate_test=np.nanmean(y[year >= 2017]))
    if name in comp_named:
        c = comp_named[name]
        r.update(n_death=int((c == "death").sum()), n_krt=int((c == "krt").sum()),
                 n_dysf=int((c == "dysfunction").sum()), n_missing_cr=int((c == "missing").sum()))
    nr.append(r)
nr = pd.DataFrame(nr)
nr.to_csv(HERE / "results" / "named_rates.csv", index=False)
print(nr.round(3).to_string())
names = list(NAMED)
K = pd.DataFrame(index=names, columns=names, dtype=float)
P = pd.DataFrame(index=names, columns=names, dtype=float)
for a in names:
    for b in names:
        ok = lab[a].notna() & lab[b].notna()
        K.loc[a, b] = cohen_kappa_score(lab.loc[ok, a], lab.loc[ok, b])
        P.loc[a, b] = (lab.loc[ok, a] != lab.loc[ok, b]).mean()
K.to_csv(HERE / "results" / "kappa.csv")
P.to_csv(HERE / "results" / "disagreement.csv")
print("kappa\n", K.round(2).to_string())

# ---- figure: specification curve of MAKE rates ----
plt.rcParams.update({"font.size": 12})
pal = sns.color_palette("colorblind")
mv_s = mv.sort_values("rate").reset_index(drop=True)
fig, axes = plt.subplots(2, 1, figsize=(12, 8.5), gridspec_kw={"height_ratios": [1.2, 1.6]}, sharex=True)
ax = axes[0]
ax.scatter(mv_s.index, mv_s.rate * 100, s=14, c=[pal[0] if m == "no_event" else pal[3] for m in mv_s.M], zorder=3)
for nm, cmb in NAMED.items():
    j = mv_s.index[(mv_s[keys].apply(tuple, axis=1) == cmb)][0]
    ax.annotate(nm.split()[0], (j, mv_s.rate[j] * 100), xytext=(0, 9), textcoords="offset points", ha="center",
                fontsize=10)
ax.set_ylabel("MAKE rate (%)")
ax.set_title(f"MAKE event rate across {len(mv)} definitions (n={len(recs):,} patients)")
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([], [], marker="o", ls="", color=pal[0], label="missing creatinine = no event"),
                   Line2D([], [], marker="o", ls="", color=pal[3], label="complete case")], frameon=False, fontsize=11,
          loc="upper left")
ax = axes[1]
ylab, yy = [], 0
for k in keys:
    for lv in LEVELS[k]:
        hit = mv_s.index[mv_s[k] == lv]
        ax.scatter(hit, np.full(len(hit), yy), s=6, color="black", marker="|")
        ylab.append(f"{k}: {lv}")
        yy -= 1
    yy -= 0.6
ticks = []
yy = 0
for k in keys:
    for lv in LEVELS[k]:
        ticks.append(yy); yy -= 1
    yy -= 0.6
ax.set_yticks(ticks)
ax.set_yticklabels(ylab, fontsize=10)
ax.set_xlabel("Definitions, ranked by MAKE rate")
for a in axes:
    sns.despine(ax=a)
plt.tight_layout()
plt.savefig(HERE / "figures" / "multiverse.png", dpi=300, bbox_inches="tight")
print("saved figure")
