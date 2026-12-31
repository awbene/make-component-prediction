"""
Manuscript figures redrawn from the result tables with plain-language labels (revision, PROTOCOL.md section 15).
Figure 1: MAKE rate across 216 definitions (results/multiverse.csv)
Figure 3: component model vs dedicated models, primary test years (results/comp_multiverse.csv)
Figure 4: INSPIRE external validation (results/ext_multiverse.csv; smoothed calibration from data/ext_preds.pkl)
Figure 5: recalibration in INSPIRE (results/comprecal_multiverse.csv)
Figure S-cal: smoothed calibration curves D1-D7, primary test years and INSPIRE (component model)
Only aggregate curves are plotted (lowess on a grid of predicted risk); no individual data are shown.
"""
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from statsmodels.nonparametric.smoothers_lowess import lowess

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from make_core import COMBOS, NAMED  # noqa: E402

FIG = ROOT / "figures"
plt.rcParams.update({"font.size": 12})
PAL = sns.color_palette("colorblind")
LEARN = {"LR": "Logistic regression", "GBM": "Gradient boosting"}
NAMED_IDX = {n.split()[0]: COMBOS.index(c) for n, c in NAMED.items()}
PLAIN = {
    "W": ("Time window", {"discharge": "until hospital discharge (max. 30 d)", "30d": "30 days", "90d": "90 days"}),
    "K": ("Kidney replacement therapy", {"any": "any new KRT", "dependence": "KRT dependence at window end"}),
    "T": ("Kidney dysfunction threshold", {"cr1.5": "creatinine ≥1.5× baseline", "cr2.0": "creatinine ≥2× baseline",
                                           "egfr25": "eGFR decline ≥25%"}),
    "A": ("Creatinine used", {"last": "last value in window", "end": "value at window end"}),
    "M": ("Missing creatinine", {"no_event": "counted as no event", "complete_case": "patient excluded"}),
    "B": ("Baseline creatinine", {"ref": "reference (baseline used for AKI staging)", "first": "first in hospital",
                                  "backcalc": "pre-admission, else back-calculated"}),
}


def fig1():
    mv = pd.read_csv(ROOT / "results" / "multiverse.csv")
    mv["combo"] = [COMBOS.index(tuple(r)) for r in mv[list("WKTAMB")].itertuples(index=False)]
    mv = mv.sort_values("rate").reset_index(drop=True)
    rows = [(k, lv) for k in "WKTAMB" for lv in PLAIN[k][1]]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(15, 12), gridspec_kw=dict(height_ratios=[1, 1.35]), sharex=True)
    for j, (M, lab) in enumerate((("no_event", "missing creatinine counted as no event"),
                                  ("complete_case", "patients without creatinine excluded"))):
        s = mv[mv.M == M]
        a1.scatter(s.index, 100 * s.rate, s=18, color=PAL[j * 3], label=f"{lab} (n={len(s)} definitions)")
    for n, ci in NAMED_IDX.items():
        i = mv.index[mv.combo == ci][0]
        a1.annotate(n, (i, 100 * mv.rate[i]), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=12)
    a1.set_ylabel("MAKE rate (%)")
    a1.set_title(f"MAKE event rate across 216 definitions (n={int(mv.n.max()):,} patients)")
    a1.legend(frameon=False, loc="upper left")
    ylab, y = [], 0
    for k in "WKTAMB":
        for lv, txt in PLAIN[k][1].items():
            idx = mv.index[mv[k] == lv]
            a2.scatter(idx, np.full(len(idx), -y), marker="|", s=60, color="black")
            ylab.append((-y, f"{PLAIN[k][0]}: {txt}"))
            y += 1
        y += 0.6
    a2.set_yticks([p for p, _ in ylab])
    a2.set_yticklabels([t for _, t in ylab], fontsize=12)
    a2.set_xlabel("Definitions, ranked by MAKE rate")
    sns.despine()
    plt.tight_layout()
    plt.savefig(FIG / "multiverse.png", dpi=300, bbox_inches="tight")
    plt.close()


def scatter_pair(axA, axB, s, title_sfx, shade_note=True):
    for j, l in enumerate(("LR", "GBM")):
        a = s[(s.learner == l) & (s.kind == "assembled")].set_index("combo")
        d = s[(s.learner == l) & (s.kind == "dedicated")].set_index("combo").loc[a.index]
        axA.scatter(d.auroc, a.auroc, s=14, alpha=0.75, color=PAL[j], label=f"{LEARN[l]} (n=216 definitions)")
        axB.scatter(d.cal_intercept, a.cal_intercept, s=14, alpha=0.75, color=PAL[j], label=f"{LEARN[l]} (n=216)")
    lo, hi = s.auroc.min() - 0.01, s.auroc.max() + 0.01
    axA.plot([lo, hi], [lo, hi], color="grey", lw=1, label="equal AUROC")
    axA.plot([lo, hi], [lo - 0.02, hi - 0.02], color="grey", lw=1, ls="--", label="0.02 lower (margin)")
    axA.set_xlabel("AUROC, separate model for each definition")
    axA.set_ylabel("AUROC, component model")
    axA.set_title(f"A  Discrimination{title_sfx}")
    axA.legend(frameon=False, fontsize=11, loc="upper left")
    axB.axhspan(-0.2, 0.2, color="grey", alpha=0.15, lw=0)
    axB.axhline(0, color="grey", lw=0.8)
    axB.axvline(0, color="grey", lw=0.8)
    axB.set_xlabel("Calibration intercept, separate model for each definition")
    axB.set_ylabel("Calibration intercept, component model")
    axB.set_title(f"B  Calibration-in-the-large{title_sfx}\n(0 = correct average risk; shaded: ±0.2)")


def fig3():
    s = pd.read_csv(ROOT / "results" / "comp_multiverse.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(16, 6.8))
    scatter_pair(a, b, s, ", MIMIC-IV test years")
    for j, l in enumerate(("LR", "GBM")):
        x = s[(s.learner == l) & (s.kind == "assembled")].set_index("combo")
        y = s[(s.learner == l) & (s.kind == "dedicated")].set_index("combo").loc[x.index]
        fail = ((x.auroc - y.auroc) < -0.02) | (x.cal_intercept.abs() > 0.2)
        b.text(0.02, 0.97 - 0.06 * j, f"{LEARN[l]}: {int((~fail).sum())}/216 meet both criteria",
               transform=b.transAxes, color=PAL[j], fontsize=11, va="top")
    sns.despine()
    plt.tight_layout()
    plt.savefig(FIG / "components.png", dpi=300, bbox_inches="tight")
    plt.close()


def smooth_cal(y, p, grid):
    ok = ~np.isnan(y)
    y, p = y[ok], np.clip(p[ok], 1e-4, 1 - 1e-4)
    lp = np.log(p / (1 - p))
    sm = lowess(y, lp, frac=0.3, it=0, return_sorted=True)
    g = np.log(grid / (1 - grid))
    inside = (g >= sm[0, 0]) & (g <= sm[-1, 0])
    out = np.full(len(grid), np.nan)
    out[inside] = np.interp(g[inside], sm[:, 0], sm[:, 1])
    lo_hi = np.quantile(p, [0.01, 0.99])
    out[(grid < lo_hi[0]) | (grid > lo_hi[1])] = np.nan
    return out, ok.sum()


def cal_panel(ax, Y, P, title):
    grid = np.linspace(0.01, 0.95, 120)
    for j, (n, ci) in enumerate(NAMED_IDX.items()):
        c, k = smooth_cal(Y[:, ci], P[ci], grid)
        ax.plot(grid, c, color=PAL[j], lw=1.8, label=f"{n} (n={k:,})")
    ax.plot([0, 1], [0, 1], color="grey", lw=1)
    ax.set_xlim(0, 0.95)
    ax.set_ylim(0, 0.95)
    ax.set_xlabel("Predicted risk, component model")
    ax.set_ylabel("Observed MAKE proportion (smoothed)")
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=10, title="Definition", loc="upper left")


def fig4():
    s = pd.read_csv(ROOT / "results" / "ext_multiverse.csv")
    s = s[(s.fit == "external") & s.subset.isna()]
    EP = pickle.load(open(ROOT / "data" / "ext_preds.pkl", "rb"))
    Y = pickle.load(open(ROOT / "data" / "ext_labels.pkl", "rb"))["inspire"]["Y"]
    fig, ax = plt.subplots(1, 3, figsize=(23, 7))
    scatter_pair(ax[0], ax[1], s, ", INSPIRE")
    for j, l in enumerate(("LR", "GBM")):
        x = s[(s.learner == l) & (s.kind == "assembled")].set_index("combo")
        y = s[(s.learner == l) & (s.kind == "dedicated")].set_index("combo").loc[x.index]
        d = x.auroc - y.auroc
        ax[0].text(0.98, 0.04 + 0.06 * j, f"{LEARN[l]}: {int((d < -0.02).sum())}/216 below margin"
                   + (f" (min {d.min():+.3f})" if (d < -0.02).any() else ""),
                   transform=ax[0].transAxes, color=PAL[j], fontsize=11, ha="right")
    cal_panel(ax[2], Y, EP[("external", "GBM")]["assembled"], "C  Smoothed calibration, INSPIRE (gradient boosting)")
    sns.despine()
    plt.tight_layout()
    plt.savefig(FIG / "external.png", dpi=300, bbox_inches="tight")
    plt.close()


def fig_cal_internal():
    LB = pickle.load(open(ROOT / "data" / "ext_labels.pkl", "rb"))["mimic_all"]
    CP = pickle.load(open(ROOT / "data" / "comp_preds.pkl", "rb"))
    t = LB["year"] >= 2017
    Y = LB["Y"][t]
    fig, ax = plt.subplots(1, 2, figsize=(15, 7))
    for a, l, lab in zip(ax, ("LR", "GBM"), ("A", "B")):
        cal_panel(a, Y, CP[(l, "assembled")], f"{lab}  {LEARN[l]}, MIMIC-IV test years")
    sns.despine()
    plt.tight_layout()
    plt.savefig(FIG / "calibration_internal.png", dpi=300, bbox_inches="tight")
    plt.close()


def fig5():
    mv = pd.read_csv(ROOT / "results" / "comprecal_multiverse.csv")
    kinds = [("assembled, none", "Component model\nno update"),
             ("assembled, death-only (3)", "Component model\ndeath risk updated\n(3 parameters)"),
             ("assembled, per-component (33)", "Component model\neach component updated\n(33 parameters)"),
             ("dedicated, none", "Separate models\nno update"),
             ("dedicated, per-definition intercept (216)", "Separate models\neach updated\n(216 parameters)")]
    fig, axes = plt.subplots(1, 2, figsize=(18, 6.8))
    for ax, l in zip(axes, ("LR", "GBM")):
        s = mv[mv.learner == l]
        for i, (k, _) in enumerate(kinds):
            v = s[s.kind == k].cal_intercept.to_numpy()
            vp = ax.violinplot(v, positions=[i], widths=0.8, showextrema=False)
            for b in vp["bodies"]:
                b.set_facecolor(PAL[i]); b.set_alpha(0.35)
            ax.scatter(i + np.random.default_rng(i).uniform(-0.15, 0.15, len(v)), v, s=8, alpha=0.5, color=PAL[i])
            ax.hlines(np.median(v), i - 0.3, i + 0.3, color="black", lw=2)
            ax.text(i, ax.get_ylim()[0] if False else np.max(v) + 0.08, f"{100 * np.mean(np.abs(v) <= 0.2):.0f}%\nwithin ±0.2",
                    ha="center", fontsize=10)
        ax.axhspan(-0.2, 0.2, color="grey", alpha=0.15, lw=0)
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_xticks(range(len(kinds)))
        ax.set_xticklabels([f"{t}\n(n=216)" for _, t in kinds], fontsize=11)
        ax.set_ylabel("Calibration intercept in evaluation half\n(median over 200 random splits)")
        ax.set_title(f"{'A' if l == 'LR' else 'B'}  {LEARN[l]}, INSPIRE")
        sns.despine(ax=ax)
    plt.tight_layout()
    plt.savefig(FIG / "component_recalibration.png", dpi=300, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    which = sys.argv[1:] or ["1", "3", "4", "5", "cal"]
    for w in which:
        {"1": fig1, "3": fig3, "4": fig4, "5": fig5, "cal": fig_cal_internal}[w]()
        print("figure", w, "done", flush=True)
