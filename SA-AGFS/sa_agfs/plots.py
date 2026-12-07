"""Figures 2-5 of the manuscript (and the SA-AGFS size curves)."""
import json
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

# Held-out PR-AUC of the preliminary single-split pipeline (Table 4 of the manuscript).
REFERENCE_PIPELINE = pd.DataFrame({
    "Configuration": ["E0 median baseline", "E5 adaptive preprocessing", "E6 fixed embedded",
                      "E7 adaptive embedded", "Dummy (prevalence)"],
    "DHS 2017": [0.4247, 0.4338, 0.4904, 0.4910, 0.3756],
    "MICS 2022": [0.2716, 0.2716, 0.2548, 0.2573, 0.1634],
    "SSGI 2024": [0.1963, 0.1971, 0.1744, 0.1764, 0.0916]})


def fig2_reference_pipeline(out_dir):
    REFERENCE_PIPELINE.to_csv(f"{out_dir}/table4_reference_pipeline.csv", index=False)
    ax = REFERENCE_PIPELINE.set_index("Configuration").T.plot.bar(figsize=(6.5, 3.2), width=0.8, rot=0)
    ax.set_ylabel("Held-out PR-AUC")
    ax.legend(fontsize=7, ncol=2)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/fig2_reference_pipeline.png", dpi=300)
    plt.close()


def fig3_pareto(agg, methods, datasets, out_dir):
    """Accuracy-stability trade-off of the compared strategies."""
    fig, axes = plt.subplots(1, len(datasets), figsize=(4.0 * len(datasets), 3.4))
    for ax, d in zip(np.atleast_1d(axes), datasets):
        a = agg[(agg.dataset == d) & agg.method.isin(methods)]
        for _, r_ in a.iterrows():
            sa = r_.method == "SA-AGFS"
            x = r_.phi if not np.isnan(r_.phi) else 1.0
            ax.scatter(x, r_.AP_m, s=60 if sa else 28, c="#c0392b" if sa else "#34495e",
                       marker="*" if sa else "o", zorder=3)
            ax.annotate(r_.method, (x, r_.AP_m), fontsize=6.5, xytext=(3, 2), textcoords="offset points")
        ax.set_title(d)
        ax.set_xlabel("Selection stability (Nogueira)")
        ax.set_ylabel("Mean outer-fold AP")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/fig3_pareto_ap_stability.png", dpi=300)
    plt.close(fig)


def cd_diagram(ax, ranks, cd, title):
    """Demsar-style critical-difference diagram: best ranks on the right, labels with elbow leaders."""
    ranks = ranks.sort_values()
    k = len(ranks)
    ax.set_xlim(k + 0.5, 0.5)
    ax.set_ylim(0.85 - 0.075 * math.ceil(k / 2), 1.22)
    ax.axis("off")
    ax.hlines(1.0, 1, k, color="k", lw=0.8)
    for t in range(1, k + 1):
        ax.vlines(t, 0.98, 1.02, color="k", lw=0.8)
        ax.text(t, 1.05, str(t), ha="center", fontsize=7)
    half = int(math.ceil(k / 2))
    for i, (m, rv) in enumerate(ranks.items()):
        right = i < half  # better half -> label on the right-hand side
        level = i if right else k - 1 - i
        y_ = 0.9 - 0.075 * level
        x_end = 0.6 if right else k + 0.4
        col = "#c0392b" if m == "SA-AGFS" else "k"
        ax.plot([rv, rv, x_end], [1.0, y_, y_], color="#555" if col == "k" else col, lw=0.7)
        ax.text(x_end, y_, f" {m} ({rv:.2f}) " if right else f" ({rv:.2f}) {m} ", va="center",
                ha="left" if right else "right", fontsize=7, color=col)
    best = ranks.iloc[0]
    end = min(best + cd, k)
    ax.hlines(1.12, best, end, color="#c0392b", lw=2)
    ax.text((best + end) / 2, 1.14, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=7)
    ax.set_title(title, fontsize=9, pad=12)


def fig4_cd_diagrams(ranks, t7, datasets, out_dir):
    """Average ranks and Nemenyi critical difference (descriptive)."""
    fig, axes = plt.subplots(len(datasets), 1, figsize=(7.0, 2.1 * len(datasets)))
    for ax, d in zip(np.atleast_1d(axes), datasets):
        cd_diagram(ax, ranks[d], t7[t7.dataset == d].nemenyi_CD.iloc[0], d)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/fig4_cd_diagrams.png", dpi=300)
    plt.close(fig)


def fig5_selection_frequency(selections, universe, datasets, out_dir, labels=None, top=19):
    """Selection frequency of the candidate questions under SA-AGFS across outer folds."""
    labels = labels or {}
    fig, axes = plt.subplots(1, len(datasets), figsize=(4.0 * len(datasets), 4.6))
    for ax, d in zip(np.atleast_1d(axes), datasets):
        sets = selections[d]["SA-AGFS"]
        freq = pd.Series({c: np.mean([c in s for s in sets]) for c in universe[d]}).sort_values().tail(top)
        names = [f"{c} ({labels[c]})" if c in labels else c for c in freq.index]
        ax.barh(names, freq.values, color="#2e86c1")
        ax.set_xlim(0, 1)
        ax.set_title(d)
        ax.set_xlabel("Selection frequency across outer folds")
    fig.tight_layout()
    fig.savefig(f"{out_dir}/fig5_selection_frequency.png", dpi=300)
    plt.close(fig)


def fig6_sa_agfs_curves(out_dir, datasets):
    """J(k), normalised AP(k) and stability(k) in the first outer fold of each survey (not in the paper)."""
    with open(f"{out_dir}/sa_agfs_curves.json") as fh:
        sa_info = json.load(fh)
    fig, axes = plt.subplots(1, len(datasets), figsize=(4.0 * len(datasets), 3.0))
    for ax, d in zip(np.atleast_1d(axes), datasets):
        info = [i for i in sa_info if i["dataset"] == d][0]
        ap = np.array(info["ap"])
        ax.plot(info["k_grid"], ap / ap.max(), "o-", label="AP (normalised)")
        ax.plot(info["k_grid"], info["phi"], "s-", label="Stability")
        ax.plot(info["k_grid"], info["J"], "^-", label="J(k)")
        ax.axvline(info["k"], ls="--", c="grey")
        ax.set_xlabel("k (source variables)")
        ax.set_title(d)
    np.atleast_1d(axes)[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/fig6_sa_agfs_curves.png", dpi=300)
    plt.close(fig)
