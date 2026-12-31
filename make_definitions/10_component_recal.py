"""
Step 10 (post hoc, exploratory; PROTOCOL.md section 13): per-component intercept recalibration (33 parameters) of the
assembled model in INSPIRE vs death-only update (3) and per-definition intercept update of dedicated models (216).
Same 200 random 50/50 splits as 09_recalibration.py. Reads data/ext_preds.pkl, data/ext_labels.pkl.
Outputs: results/comprecal_named.csv, results/comprecal_multiverse.csv, figures/component_recalibration.png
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

from make_core import COMBOS, KEYS, LEVELS, NAMED, logistic_fit

HERE = Path(__file__).resolve().parent
Ws, Ks, As = LEVELS["W"], LEVELS["K"], LEVELS["A"]
NS = 200
EPS = 1e-6
NAMED_IDX = {n: COMBOS.index(c) for n, c in NAMED.items()}
KINDS = ["assembled, none", "assembled, death-only (3)", "assembled, per-component (33)",
         "dedicated, none", "dedicated, per-definition intercept (216)",
         # added in revision (PROTOCOL.md section 15): slope updating and per-definition updating of the assembled model
         "assembled, per-component intercept+slope (66)", "assembled, per-definition intercept (216)",
         "dedicated, per-definition intercept+slope (432)"]


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def expit(x):
    return 1 / (1 + np.exp(-x))


def fit_intercept(y, off):
    return logistic_fit(y, np.ones((len(off), 1)), off=off)[0]


def fit_slope(y, lp):
    return logistic_fit(y, np.c_[np.ones_like(lp), lp], init=[0.0, 1.0])[1]


def fit_ab(y, lp):
    """Logistic recalibration: intercept and slope on the logit of the original prediction."""
    return logistic_fit(y, np.c_[np.ones_like(lp), lp], init=[0.0, 1.0])


def upd(p, ab):
    return expit(ab[0] + ab[1] * logit(p))


def auroc(y, p):
    r = rankdata(p)
    n1 = y.sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def metrics(y, p):
    ok = ~np.isnan(y)
    yy, pp = y[ok], p[ok]
    lp = logit(pp)
    return fit_intercept(yy, lp), fit_slope(yy, lp), auroc(yy, pp), np.mean((pp - yy) ** 2)


def assemble(M, d, k, m, pf):
    num = d + (1 - d) * k + (1 - d) * (1 - k) * m * pf
    return num if M == "no_event" else num / (d + (1 - d) * k + (1 - d) * (1 - k) * m)


def build(learner):
    """Component probabilities per definition: d (by W), k (by W,K), m (by W,K,A), pf (per definition)."""
    P = pickle.load(open(HERE / "data" / "ext_preds.pkl", "rb"))
    E = P[("external", learner)]
    raw = {}
    for ci, (W, K, T, A, M, B) in enumerate(COMBOS):
        d, sk, sf = E["share"][ci]
        k = sk / np.clip(1 - d, EPS, None)
        mpf = sf / np.clip((1 - d) * (1 - k), EPS, None)
        raw[ci] = (d, k, mpf)
    D, Kp, Mp, PF = {}, {}, {}, {}
    for ci, (W, K, T, A, M, B) in enumerate(COMBOS):
        d, k, mpf = raw[ci]
        D[W], Kp[(W, K)] = d, k
        if M == "complete_case":
            num = d + (1 - d) * k + (1 - d) * (1 - k) * mpf
            den = num / np.clip(E["assembled"][ci], EPS, None)
            Mp[(W, K, A)] = np.clip((den - d - (1 - d) * k) / np.clip((1 - d) * (1 - k), EPS, None), EPS, 1)
    for ci, (W, K, T, A, M, B) in enumerate(COMBOS):
        PF[ci] = np.clip(raw[ci][2] / Mp[(W, K, A)], 0, 1)
    asm = {ci: E["assembled"][ci] for ci in range(len(COMBOS))}
    ded = {ci: E["dedicated"][ci] for ci in range(len(COMBOS))}
    err = max(np.max(np.abs(assemble(c[4], D[c[0]], Kp[c[:2]], Mp[(c[0], c[1], c[3])], PF[ci]) - asm[ci]))
              for ci, c in enumerate(COMBOS))
    return dict(D=D, K=Kp, M=Mp, PF=PF, asm=asm, ded=ded, err=err)


def run_seeds(learner, seeds):
    C = build(learner)
    L = pickle.load(open(HERE / "data" / "ext_labels.pkl", "rb"))["inspire"]
    Y, c, N = L["Y"], L["comp"], L["n"]
    ref_ci = {(W, K, A): COMBOS.index((W, K, "cr1.5", A, "no_event", "ref")) for W in Ws for K in Ks for A in As}
    rows = []
    for seed in seeds:
        perm = np.random.default_rng(seed).permutation(N)
        rc, ev = np.zeros(N, bool), np.zeros(N, bool)
        rc[perm[: N // 2]] = True
        ev[perm[N // 2:]] = True
        a = {W: fit_intercept(c[("d", W)][rc], logit(C["D"][W][rc])) for W in Ws}
        a2 = {W: fit_ab(c[("d", W)][rc], logit(C["D"][W][rc])) for W in Ws}
        b, g, e, b2, g2, e2 = {}, {}, {}, {}, {}, {}
        for W in Ws:
            alive = rc & (c[("d", W)] == 0)
            for K in Ks:
                b[(W, K)] = fit_intercept(c[("k", W, K)][alive], logit(C["K"][(W, K)][alive]))
                b2[(W, K)] = fit_ab(c[("k", W, K)][alive], logit(C["K"][(W, K)][alive]))
                nok = alive & (c[("k", W, K)] == 0)
                for A in As:
                    v = c[("v", W, A)]
                    meas = ~np.isnan(v)
                    g[(W, K, A)] = fit_intercept(meas[nok].astype(float), logit(C["M"][(W, K, A)][nok]))
                    g2[(W, K, A)] = fit_ab(meas[nok].astype(float), logit(C["M"][(W, K, A)][nok]))
                    rs = nok & meas
                    ci0 = ref_ci[(W, K, A)]
                    ydys = (v[rs] >= c[("cut", "cr1.5", "ref")][rs]).astype(float)
                    e[(W, K, A)] = fit_intercept(ydys, logit(C["PF"][ci0][rs]))
                    e2[(W, K, A)] = fit_ab(ydys, logit(C["PF"][ci0][rs]))
        for ci, (W, K, T, A, M, B) in enumerate(COMBOS):
            y = Y[:, ci]
            d0, k0, m0, pf0 = C["D"][W], C["K"][(W, K)], C["M"][(W, K, A)], C["PF"][ci]
            d1 = expit(logit(d0) + a[W])
            p_death = assemble(M, d1, k0, m0, pf0)
            p_comp = assemble(M, d1, expit(logit(k0) + b[(W, K)]), expit(logit(m0) + g[(W, K, A)]),
                              expit(logit(pf0) + e[(W, K, A)]))
            okr = rc & ~np.isnan(y)
            pd0 = C["ded"][ci]
            pd1 = expit(logit(pd0) + fit_intercept(y[okr], logit(pd0[okr])))
            p_comp2 = assemble(M, upd(d0, a2[W]), upd(k0, b2[(W, K)]), upd(m0, g2[(W, K, A)]), upd(pf0, e2[(W, K, A)]))
            pa0 = C["asm"][ci]
            pa1 = expit(logit(pa0) + fit_intercept(y[okr], logit(pa0[okr])))
            pd2 = upd(pd0, fit_ab(y[okr], logit(pd0[okr])))
            for kind, p in zip(KINDS, (pa0, p_death, p_comp, pd0, pd1, p_comp2, pa1, pd2)):
                rows.append((seed, learner, ci, kind, *metrics(y[ev], p[ev])))
    return rows, C["err"]


if __name__ == "__main__":
    seeds = np.random.default_rng(2027).integers(0, 2**31, NS)      # identical to 09_recalibration.py
    chunks = np.array_split(seeds, 24)
    res = []
    for learner in ("LR", "GBM"):
        out = Parallel(n_jobs=24)(delayed(run_seeds)(learner, list(ch)) for ch in chunks)
        print(f"{learner}: max re-assembly error {max(o[1] for o in out):.2e}", flush=True)
        for rows, _ in out:
            res += rows
    df = pd.DataFrame(res, columns=["seed", "learner", "combo", "kind", "cal_intercept", "cal_slope", "auroc", "brier"])
    # per-split proportion of the 216 definitions with |intercept| <= 0.2 (aggregates only)
    sp = (df.assign(ok=df.cal_intercept.abs() <= 0.2).groupby(["seed", "learner", "kind"]).ok.mean().reset_index())
    sp.to_csv(HERE / "results" / "comprecal_splits.csv", index=False)
    print("per-split share |intercept|<=0.2: median (2.5-97.5%)")
    print(sp.groupby(["learner", "kind"]).ok.describe(percentiles=[.025, .5, .975]).round(3).to_string())
    q, Q = (lambda s: s.quantile(0.025)), (lambda s: s.quantile(0.975))
    inv = {v: k for k, v in NAMED_IDX.items()}
    named = df[df.combo.isin(NAMED_IDX.values())].copy()
    named["definition"] = named.combo.map(inv)
    nt = (named.groupby(["learner", "definition", "kind"])
          .agg(cal_int=("cal_intercept", "median"), cal_int_lo=("cal_intercept", q), cal_int_hi=("cal_intercept", Q),
               cal_slope=("cal_slope", "median"), auroc=("auroc", "median"), brier=("brier", "median")).reset_index())
    pv = named.pivot_table(index=["seed", "learner", "definition"], columns="kind", values="auroc").reset_index()
    pv["d"] = pv[KINDS[2]] - pv[KINDS[4]]
    dd = pv.groupby(["learner", "definition"]).d.agg(d_auroc="median", d_lo=q, d_hi=Q).reset_index()
    nt = nt.merge(dd, on=["learner", "definition"], how="left")
    nt.loc[nt.kind != KINDS[2], ["d_auroc", "d_lo", "d_hi"]] = np.nan
    nt.to_csv(HERE / "results" / "comprecal_named.csv", index=False)
    pd.set_option("display.width", 250)
    print("\nD1-D7, evaluation halves (median over 200 splits)")
    print(nt[nt.kind.isin([KINDS[2], KINDS[4]])].round(3).to_string())
    s = nt[nt.kind == KINDS[2]].set_index(["learner", "definition"])
    crit = (s.cal_int.abs() <= 0.2) & (s.d_auroc >= -0.02)
    print("\ncriterion met (per-component update):", crit.groupby(level=0).sum().to_dict(), "of 7")

    mvq = df.groupby(["learner", "combo", "kind"]).agg(cal_intercept=("cal_intercept", "median"),
                                                       cal_slope=("cal_slope", "median"), auroc=("auroc", "median"),
                                                       brier=("brier", "median")).reset_index()
    for i, k_ in enumerate(KEYS):
        mvq[k_] = mvq.combo.map(lambda c_: COMBOS[c_][i])
    mvq.to_csv(HERE / "results" / "comprecal_multiverse.csv", index=False)
    print("\n216 definitions: share with median |intercept| <= 0.2")
    print(mvq.groupby(["learner", "kind"]).cal_intercept.apply(lambda s_: round((s_.abs() <= 0.2).mean(), 3)).to_string())
    print("\n216 definitions: median calibration intercept / slope / AUROC")
    print(mvq.groupby(["learner", "kind"])[["cal_intercept", "cal_slope", "auroc", "brier"]].median().round(3).to_string())
    w = mvq.pivot_table(index=["learner", "combo"], columns="kind", values="auroc")
    print("\n216 definitions: AUROC per-component minus dedicated-intercept, quantiles")
    print((w[KINDS[2]] - w[KINDS[4]]).groupby(level=0).describe(percentiles=[.05, .5, .95]).round(3).to_string())
    print("\nper-component update by T and W: share |intercept|<=0.2")
    print(mvq[mvq.kind == KINDS[2]].groupby(["learner", "W", "T"]).cal_intercept
          .apply(lambda s_: round((s_.abs() <= 0.2).mean(), 2)).unstack().to_string())

    # ---- figure ----
    plt.rcParams.update({"font.size": 12})
    pal = sns.color_palette("colorblind")
    labels = ["Component\nno update", "Component\ndeath only\n(3 param.)", "Component\nper component\n(33 param.)",
              "Dedicated\nno update", "Dedicated\nintercept each\n(216 param.)"]
    fig, axes = plt.subplots(1, 2, figsize=(17, 6.4))
    for ax, learner in zip(axes, ("LR", "GBM")):
        s_ = mvq[mvq.learner == learner]
        for i, k_ in enumerate(KINDS[:5]):
            v = s_[s_.kind == k_].cal_intercept.to_numpy()
            vp = ax.violinplot(v, positions=[i], widths=0.8, showextrema=False)
            for b_ in vp["bodies"]:
                b_.set_facecolor(pal[i]); b_.set_alpha(0.35)
            ax.scatter(i + np.random.default_rng(i).uniform(-0.15, 0.15, len(v)), v, s=8, alpha=0.5, color=pal[i])
            ax.hlines(np.median(v), i - 0.3, i + 0.3, color="black", lw=2)
        ax.axhspan(-0.2, 0.2, color="grey", alpha=0.15, lw=0)
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_xticks(range(5))
        ax.set_xticklabels([f"{l}\n(n=216)" for l in labels], fontsize=11)
        ax.set_ylabel("Calibration intercept, evaluation half\n(median over 200 splits)")
        ax.set_title("A  Logistic regression" if learner == "LR" else "B  Gradient boosting")
        sns.despine(ax=ax)
    plt.tight_layout()
    plt.savefig(HERE / "figures" / "component_recalibration.png", dpi=300, bbox_inches="tight")
    print("done")
