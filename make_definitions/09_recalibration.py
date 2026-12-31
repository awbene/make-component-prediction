"""
Step 9 (post hoc, PROTOCOL.md section 12): recalibration of the death component only vs per-definition intercept
update of the dedicated models, 200 random 50/50 splits of INSPIRE.
Reads data/ext_preds.pkl, data/ext_labels.pkl. Outputs: results/recal_named.csv, results/recal_multiverse.csv,
results/recal_intercepts.csv, figures/recalibration.png
"""
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from joblib import Parallel, delayed
from scipy.stats import rankdata

from make_core import COMBOS, KEYS, LEVELS, NAMED

HERE = Path(__file__).resolve().parent
P = pickle.load(open(HERE / "data" / "ext_preds.pkl", "rb"))
ins = pickle.load(open(HERE / "data" / "ext_labels.pkl", "rb"))["inspire"]
Y, N = ins["Y"], ins["n"]
Ws = LEVELS["W"]
NS = 200
NAMED_IDX = {n: COMBOS.index(c) for n, c in NAMED.items()}
EPS = 1e-6


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def expit(x):
    return 1 / (1 + np.exp(-x))


def fit_intercept(y, off):
    """MLE of a in logit P(y=1) = a + off (Newton)."""
    a = 0.0
    for _ in range(50):
        p = expit(a + off)
        g, h = np.sum(y - p), np.sum(p * (1 - p))
        step = g / max(h, 1e-12)
        a += step
        if abs(step) < 1e-10:
            break
    return a


def fit_slope(y, lp):
    """MLE of (b0, b1) in logit P(y=1) = b0 + b1 lp (Newton); returns b1."""
    X = np.c_[np.ones_like(lp), lp]
    b = np.zeros(2)
    for _ in range(50):
        p = expit(X @ b)
        g = X.T @ (y - p)
        H = (X * (p * (1 - p))[:, None]).T @ X
        step = np.linalg.solve(H + 1e-12 * np.eye(2), g)
        b += step
        if np.abs(step).max() < 1e-10:
            break
    return b[1]


def auroc(y, p):
    r = rankdata(p)
    n1 = y.sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def metrics(y, p):
    ok = ~np.isnan(y)
    yy, pp = y[ok], p[ok]
    lp = logit(pp)
    return (fit_intercept(yy, lp), fit_slope(yy, lp), auroc(yy, pp), np.mean((pp - yy) ** 2))


def decompose(learner):
    """Per definition: death prob d, KRT prob k, measurement prob m (NaN if not recoverable) and m*pf."""
    out = {}
    for ci, (W, K, T, A, M, B) in enumerate(COMBOS):
        d, sk, sf = P[("external", learner)]["share"][ci]
        k = sk / np.clip(1 - d, EPS, None)
        mpf = sf / np.clip((1 - d) * (1 - k), EPS, None)
        m = None
        if M == "complete_case":
            num = d + sk + sf
            den = num / np.clip(P[("external", learner)]["assembled"][ci], EPS, None)
            m = np.clip((den - d - (1 - d) * k) / np.clip((1 - d) * (1 - k), EPS, None), EPS, 1)
        out[ci] = (W, M, d, k, m, mpf)
    return out


def assemble(W, M, d, k, m, mpf):
    num = d + (1 - d) * k + (1 - d) * (1 - k) * mpf
    return num if M == "no_event" else num / (d + (1 - d) * k + (1 - d) * (1 - k) * m)


def one_split(learner, seed, dec):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(N)
    rc, ev = perm[: N // 2], perm[N // 2:]
    # death-only update: one intercept per window, estimated on the recalibration half
    d_by_w = {W: next(v[2] for v in dec.values() if v[0] == W) for W in Ws}
    a = {W: fit_intercept(ins["comp"][("d", W)][rc], logit(d_by_w[W][rc])) for W in Ws}
    rows = []
    for ci, (W, M, d, k, m, mpf) in dec.items():
        y = Y[:, ci]
        p0 = P[("external", learner)]["assembled"][ci]
        d1 = expit(logit(d) + a[W])
        p1 = assemble(W, M, d1, k, m, mpf)
        pd0 = P[("external", learner)]["dedicated"][ci]
        okr = ~np.isnan(y[rc])
        b = fit_intercept(y[rc][okr], logit(pd0[rc][okr]))
        pd1 = expit(logit(pd0) + b)
        for kind, p in (("assembled, none", p0), ("assembled, death-only update", p1),
                        ("dedicated, none", pd0), ("dedicated, per-definition intercept", pd1)):
            ci_, cs, au, br = metrics(y[ev], p[ev])
            rows.append((seed, learner, ci, kind, ci_, cs, au, br))
    return rows, {W: a[W] for W in Ws}


if __name__ == "__main__":
    seeds = np.random.default_rng(2027).integers(0, 2**31, NS)
    res, ints = [], []
    for learner in ("LR", "GBM"):
        dec = decompose(learner)
        # sanity: re-assembly without update reproduces the stored assembled predictions
        err = max(np.nanmax(np.abs(assemble(*v) - P[("external", learner)]["assembled"][ci])) for ci, v in dec.items())
        print(f"{learner}: max re-assembly error {err:.2e}", flush=True)
        out = Parallel(n_jobs=24, prefer="threads")(delayed(one_split)(learner, s, dec) for s in seeds)
        for rows, a in out:
            res += rows
            ints.append(dict(learner=learner, **{f"a_{W}": v for W, v in a.items()}))
    df = pd.DataFrame(res, columns=["seed", "learner", "combo", "kind", "cal_intercept", "cal_slope", "auroc", "brier"])
    ia = pd.DataFrame(ints)
    ia.to_csv(HERE / "results" / "recal_intercepts.csv", index=False)
    print("death intercept updates (median over splits; odds ratio = exp(a)):")
    print(ia.groupby("learner").median().round(3).to_string())

    q = lambda s: s.quantile(0.025)
    Q = lambda s: s.quantile(0.975)
    named = df[df.combo.isin(NAMED_IDX.values())].copy()
    inv = {v: k for k, v in NAMED_IDX.items()}
    named["definition"] = named.combo.map(inv)
    nt = (named.groupby(["learner", "definition", "kind"])
          .agg(cal_int=("cal_intercept", "median"), cal_int_lo=("cal_intercept", q), cal_int_hi=("cal_intercept", Q),
               cal_slope=("cal_slope", "median"), auroc=("auroc", "median"), brier=("brier", "median")).reset_index())
    # paired AUROC difference: assembled death-only vs dedicated per-definition intercept (same split)
    pv = named.pivot_table(index=["seed", "learner", "definition"], columns="kind", values="auroc").reset_index()
    pv["d"] = pv["assembled, death-only update"] - pv["dedicated, per-definition intercept"]
    dd = pv.groupby(["learner", "definition"]).d.agg(d_auroc="median", d_lo=q, d_hi=Q).reset_index()
    nt.to_csv(HERE / "results" / "recal_named.csv", index=False)
    pd.set_option("display.width", 250)
    print("\nD1-D7, evaluation halves (median over 200 splits)\n", nt.round(3).to_string())
    print("\nAUROC difference assembled (death-only update) minus dedicated (intercept update)\n", dd.round(3).to_string())
    crit = (nt[nt.kind == "assembled, death-only update"].set_index(["learner", "definition"]).cal_int.abs() <= 0.2) \
        & (dd.set_index(["learner", "definition"]).d_auroc >= -0.02)
    print("\ncriterion met (|intercept|<=0.2 and dAUROC>=-0.02):", crit.groupby(level=0).sum().to_dict(), "of 7")

    mvq = df.groupby(["learner", "combo", "kind"]).agg(cal_intercept=("cal_intercept", "median"),
                                                       cal_slope=("cal_slope", "median"),
                                                       auroc=("auroc", "median")).reset_index()
    for i, k_ in enumerate(KEYS):
        mvq[k_] = mvq.combo.map(lambda c: COMBOS[c][i])
    mvq.to_csv(HERE / "results" / "recal_multiverse.csv", index=False)
    print("\n216 definitions: share with median |intercept| <= 0.2")
    print(mvq.groupby(["learner", "kind"]).cal_intercept.apply(lambda s: round((s.abs() <= 0.2).mean(), 3)).to_string())
    print("\n216 definitions: median calibration intercept by W (death-only update)")
    print(mvq[mvq.kind == "assembled, death-only update"].groupby(["learner", "W"]).cal_intercept
          .describe()[["min", "50%", "max"]].round(3).to_string())

    # ---- figure: calibration intercept per definition before / after (216 definitions) ----
    plt.rcParams.update({"font.size": 12})
    pal = sns.color_palette("colorblind")
    kinds = ["assembled, none", "assembled, death-only update", "dedicated, none", "dedicated, per-definition intercept"]
    labels = ["Component\nno update", "Component\ndeath-only\n(3 parameters)", "Dedicated\nno update",
              "Dedicated\nintercept each\n(216 parameters)"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), sharey=False)
    for ax, learner in zip(axes, ("LR", "GBM")):
        s = mvq[mvq.learner == learner]
        for i, k_ in enumerate(kinds):
            v = s[s.kind == k_].cal_intercept.to_numpy()
            ax.violinplot(v, positions=[i], widths=0.8, showextrema=False)
            ax.scatter(i + np.random.default_rng(i).uniform(-0.15, 0.15, len(v)), v, s=8, alpha=0.5, color=pal[i])
            ax.hlines(np.median(v), i - 0.3, i + 0.3, color="black", lw=2)
        ax.axhspan(-0.2, 0.2, color="grey", alpha=0.15, lw=0)
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_xticks(range(4))
        ax.set_xticklabels([f"{l}\n(n=216)" for l in labels], fontsize=11)
        ax.set_ylabel("Calibration intercept, evaluation half\n(median over 200 splits)")
        ax.set_title(("A  Logistic regression" if learner == "LR" else "B  Gradient boosting"))
        sns.despine(ax=ax)
    plt.tight_layout()
    plt.savefig(HERE / "figures" / "recalibration.png", dpi=300, bbox_inches="tight")
    print("done")
