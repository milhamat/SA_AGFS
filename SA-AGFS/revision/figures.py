"""Figures 2-5 of the revised manuscript, drawn in the style of the submitted figures."""
import json
import math
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RES = sys.argv[1] if len(sys.argv) > 1 else "/home/claude/revres"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/home/claude/rev2/figs"
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False, "mathtext.fontset": "dejavuserif"})
RED, INK, GREY = "#c0392b", "#2c3e50", "#7f8c8d"
DS = ["BDHS 2017-18", "MICS 2022", "SSGI 2024"]
TITLE = {"BDHS 2017-18": "BDHS 2017-18", "MICS 2022": "MICS 2022", "SSGI 2024": "SSGI 2024"}
ORIG = ["NONE", "MI", "CHI2", "mRMR", "RFE-XGB", "L1-LR", "RF-PI", "XGB-Fixed", "XGB-Adaptive", "Boruta",
        "SHAP-TopK", "SA-AGFS"]
ALL = ORIG[:-1] + ["CPSS-Group", "Consensus-TopK", "SA-AGFS"]

LABELS = {
    "BD4": "drank from a bottle", "BD7A": "drank plain water", "BD7D": "drank infant formula",
    "BD7E": "drank animal milk", "BD9": "times ate solid foods", "IM11": "ever vaccinated",
    "UB9": "health insurance", "P913": "pregnancy-care item", "P914": "pregnancy-care item",
    "P801": "Block VIII item", "P804": "Block VIII item", "P807": "Block VIII item",
    "M5": "months of breastfeeding", "M4": "duration of breastfeeding", "V191": "wealth score",
    "V438": "mother's height", "V437": "mother's weight", "M15": "place of delivery", "M19": "birth weight",
    "V024": "division", "V101": "division (de jure)", "V113": "drinking-water source", "V116": "toilet facility",
    "V136": "household size", "V137": "children under 5 in household", "V106": "mother's education",
    "V190": "wealth quintile", "V025": "urban/rural", "V161": "cooking fuel", "B4": "sex of child",
    "H2": "BCG received", "H3": "DPT1 received", "H4": "polio 1 received", "H5": "DPT2 received",
    "H6": "polio 2 received", "H7": "DPT3 received", "H8": "polio 3 received", "H9": "measles received",
    "H11": "recent diarrhoea", "H22": "recent fever", "H31": "recent cough", "H34": "vitamin A received",
    "BD2": "ever breastfed", "BD3": "currently breastfed", "DDS": "dietary diversity score", "HH6": "urban/rural",
    "HH7": "region", "HH7A": "province", "HL4": "sex of child", "NutritionSupport": "nutrition-support indicator",
    "UB2": "child's age", "melevel": "mother's education", "windex5": "wealth quintile",
    "MDD": "minimum dietary diversity", "P1503": "mother's weight", "P409_IBU": "mother's education",
    "P409_ayah": "father's education", "P410_ayah": "father's occupation", "P501": "drinking-water source",
    "P605": "cooking fuel", "P910": "ANC place", "P915FK3": "birth weight", "P915GK3": "birth length",
    "P602": "floor area", "P915DK3": "iron tablets taken in pregnancy", "P202": "household size",
    "P915EK2": "gestational-age info source", "P410_IBU": "mother's occupation", "P903": "mother's age at pregnancy",
    "P901": "pregnancy order", "P902": "birth interval", "P509": "toilet facility", "P203": "children under 5"}


def fig2():
    tab = pd.DataFrame({"Configuration": ["E0 median baseline", "E5 adaptive preproc.", "E6 fixed embedded",
                                          "E7 adaptive embedded"],
                        "MICS 2022": [0.2716, 0.2716, 0.2548, 0.2573], "SSGI 2024": [0.1963, 0.1971, 0.1744, 0.1764]})
    prev = {"MICS 2022": 0.1634, "SSGI 2024": 0.0916}
    cols = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    w = 0.19
    for j, d in enumerate(["MICS 2022", "SSGI 2024"]):
        for i, (_, r_) in enumerate(tab.iterrows()):
            x = j + (i - 1.5) * (w + 0.01)
            ax.bar(x, r_[d], w, color=cols[i], label=r_.Configuration if j == 0 else None)
            ax.text(x, r_[d] + 0.004, f"{r_[d]:.3f}", rotation=90, ha="center", va="bottom", fontsize=7)
        ax.hlines(prev[d], j - 0.42, j + 0.42, colors="#222", linestyles="--", lw=1.2,
                  label="Prevalence (no-skill AP)" if j == 0 else None)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["MICS 2022", "SSGI 2024"])
    ax.set_ylabel("Held-out PR-AUC")
    ax.set_ylim(0, 0.34)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7, ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig2_preliminary.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


ZOOM = {"SSGI 2024": (0.335, 0.495, 0.18290, 0.18460, (0.300, 0.535, 0.18255, 0.18480), [0.04, 0.05, 0.50, 0.55])}

INSET_POS = {"SSGI 2024": {"L1-LR": (5, 4, "left", "bottom"), "MI": (-5, 4, "right", "bottom"),
                           "Consensus-TopK": (-6, 22, "center", "bottom"), "SHAP-TopK": (10, 24, "right", "bottom"),
                           "RFE-XGB": (-12, -24, "right", "top"), "XGB-Adaptive": (2, -38, "center", "top"),
                           "CHI2": (16, -20, "left", "top")}}


def _place_labels(ax, fig, pts, labels, fixed=()):
    """Greedy label placement: try offsets around each point until the text box
    overlaps no other label, no marker and stays inside the axes."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    axbb = ax.get_window_extent(rend)
    marks = [ax.transData.transform(p) for p in pts]
    placed = [b for b in fixed]
    pad = 5
    def hits(bb, own):
        if bb.x0 < axbb.x0 + 2 or bb.x1 > axbb.x1 - 2 or bb.y0 < axbb.y0 + 2 or bb.y1 > axbb.y1 - 2:
            return True
        for b in placed:
            if bb.x1 + pad > b.x0 and bb.x0 - pad < b.x1 and bb.y1 + pad > b.y0 and bb.y0 - pad < b.y1:
                return True
        for j, m in enumerate(marks):
            r = 9 if j != own else 6
            if bb.x1 > m[0] - r and bb.x0 < m[0] + r and bb.y1 > m[1] - r and bb.y0 < m[1] + r:
                return True
        return False
    angles = [20, -20, 160, -160, 50, -50, 130, -130, 80, -80, 100, -100, 0, 180]
    for i, (p, (txt, kw)) in enumerate(zip(pts, labels)):
        done = False
        crowded = any(j != i and np.hypot(*(marks[j] - marks[i])) < 60 for j in range(len(marks)))
        for rad in ((7,) if not crowded else ()) + (13, 20, 28, 38, 50, 64, 80, 100):
            for a in angles:
                dx, dy = rad * np.cos(np.radians(a)), rad * np.sin(np.radians(a))
                ha = "left" if dx > 1 else ("right" if dx < -1 else "center")
                va = "bottom" if dy > 1 else ("top" if dy < -1 else "center")
                t = ax.annotate(txt, p, xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, **kw)
                bb = t.get_window_extent(rend)
                if hits(bb, i):
                    t.remove()
                    continue
                if rad >= 13:
                    t.remove()
                    t = ax.annotate(txt, p, xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                                    arrowprops=dict(arrowstyle="-", color="#7f8c8d", lw=0.7, shrinkA=1, shrinkB=4,
                                                    relpos=({"left": 0.0, "right": 1.0, "center": 0.5}[ha],
                                                            {"bottom": 0.0, "top": 1.0, "center": 0.5}[va])),
                                    **kw)
                placed.append(bb)
                done = True
                break
            if done:
                break
        if not done:
            print("fallback label:", txt)
            t = ax.annotate(txt, p, xytext=(4, 3), textcoords="offset points", **kw)
            placed.append(t.get_window_extent(rend))


def fig3(summ):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6))
    jobs = []
    for ax, d in zip(axes, DS):
        a = summ[(summ.dataset == d) & summ.method.isin(ALL)]
        none = a[a.method == "NONE"].AP.iloc[0]
        ax.axhline(none, ls="--", color=GREY, lw=1, zorder=1)
        rows = a[a.method != "NONE"].copy()
        rows["x"] = rows.phi.fillna(1.0)
        order = {"SA-AGFS": 0, "CPSS-Group": 1, "Consensus-TopK": 2}
        rows["o"] = rows.method.map(order).fillna(3)
        rows = rows.sort_values(["o", "AP"], ascending=[True, False])
        pts, labs = [], []
        for _, r_ in rows.iterrows():
            sa = r_.method == "SA-AGFS"
            new = r_.method in ("CPSS-Group", "Consensus-TopK")
            col = RED if sa else ("#1f6fb2" if new else INK)
            ax.scatter(r_.x, r_.AP, s=90 if sa else 30, c=col, marker="*" if sa else ("D" if new else "o"), zorder=3)
            pts.append((r_.x, r_.AP))
            labs.append((r_.method, dict(fontsize=7, color=col, weight="bold" if sa else "normal")))
        ax.set_xlim(-0.05, 1.12)
        lo, hi = min(rows.AP.min(), none), max(rows.AP.max(), none)
        span = hi - lo
        ax.set_ylim(lo - 0.08 * span, hi + 0.16 * span)
        ax.set_title(TITLE[d], fontsize=11)
        ax.set_xlabel("Selection stability (Nogueira index)")
        ax.set_ylabel("Mean outer-fold AP")
        ax.grid(alpha=0.3)
        jobs.append((ax, d, none, pts, labs))
    fig.tight_layout()
    for ax, d, none, pts, labs in jobs:
        fig.canvas.draw()
        nt = ax.text(0.0, none, " NONE (all variables)", color=GREY, fontsize=7, ha="left", va="bottom",
                     transform=ax.get_yaxis_transform())
        # move the NONE caption along the line to a free spot
        rend = fig.canvas.get_renderer()
        best = None
        for xf in np.linspace(0.0, 0.62, 32):
            for va in ("bottom", "top"):
                nt.set_x(xf); nt.set_va(va)
                bb = nt.get_window_extent(rend)
                clash = any(bb.x1 > m[0] - 9 and bb.x0 < m[0] + 9 and bb.y1 > m[1] - 9 and bb.y0 < m[1] + 9
                            for m in (ax.transData.transform(p) for p in pts))
                if not clash:
                    best = (xf, va)
                    break
            if best:
                break
        nt.set_x(best[0] if best else 0.0); nt.set_va(best[1] if best else "bottom")
        z = ZOOM.get(d)
        if z is None:
            _place_labels(ax, fig, pts, labs, fixed=[nt.get_window_extent(rend)])
            continue
        x0, x1, y0, y1, (v0, v1, w0, w1), rect = z
        inside = [(x0 <= p[0] <= x1 and y0 <= p[1] <= y1) for p in pts]
        ins = ax.inset_axes(rect)
        for p, (txt, kw), f in zip(pts, labs, inside):
            if f:
                mk = "*" if txt == "SA-AGFS" else ("D" if txt in ("CPSS-Group", "Consensus-TopK") else "o")
                ins.scatter(p[0], p[1], s=26, c=kw["color"], marker=mk, zorder=3)
        ins.set_xlim(v0, v1); ins.set_ylim(w0, w1)
        ins.set_xticks([]); ins.set_yticks([])
        ins.set_facecolor("white")
        ins.text(0.02, 0.97, "zoom", transform=ins.transAxes, fontsize=6, color=GREY, va="top")
        for sp in ins.spines.values():
            sp.set_visible(True); sp.set_color("#9aa5b1")
        from matplotlib.patches import Rectangle
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="#9aa5b1", lw=0.8, zorder=2))
        ax.annotate("", xy=(0.5, 1), xycoords=ins.transAxes, xytext=((x0 + x1) / 2, y0),
                    textcoords="data", arrowprops=dict(arrowstyle="-", color="#9aa5b1", lw=0.6))
        fig.canvas.draw()
        for p, (txt, kw), f in zip(pts, labs, inside):
            if not f:
                continue
            dx, dy, ha, va = INSET_POS[d][txt]
            arrow = None
            if abs(dx) + abs(dy) > 9:
                arrow = dict(arrowstyle="-", color="#7f8c8d", lw=0.7, shrinkA=1, shrinkB=4,
                             relpos=({"left": 0.0, "right": 1.0, "center": 0.5}[ha],
                                     {"bottom": 0.0, "top": 1.0, "center": 0.5}[va]))
            ins.annotate(txt, p, xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, arrowprops=arrow, **kw)
        _place_labels(ax, fig, [p for p, f in zip(pts, inside) if not f], [l for l, f in zip(labs, inside) if not f],
                      fixed=[nt.get_window_extent(rend), ins.get_window_extent(rend).expanded(1.0, 1.0)])
    fig.savefig(f"{OUT}/fig3_pareto.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def cd_diagram(ax, ranks, cd, title):
    ranks = ranks.sort_values()
    k = len(ranks)
    ax.set_xlim(k + 3.2, -2.2)
    ax.set_ylim(0.88 - 0.075 * math.ceil(k / 2), 1.24)
    ax.axis("off")
    ax.hlines(1.0, 1, k, color="k", lw=1)
    for t in range(1, k + 1):
        ax.vlines(t, 0.985, 1.015, color="k", lw=1)
        ax.text(t, 1.035, str(t), ha="center", fontsize=8)
    half = int(math.ceil(k / 2))
    for i, (m, rv) in enumerate(ranks.items()):
        right = i < half
        level = i if right else k - 1 - i
        y_ = 0.93 - 0.075 * level
        x_end = 0.6 if right else k + 0.4
        col = RED if m == "SA-AGFS" else "k"
        ax.plot([rv, rv, x_end], [1.0, y_, y_], color="#555" if col == "k" else col, lw=0.9)
        ax.text(x_end, y_, f" {m} ({rv:.2f})" if right else f"({rv:.2f}) {m} ", va="center",
                ha="left" if right else "right", fontsize=8, color=col, weight="bold" if m == "SA-AGFS" else "normal")
    best = ranks.iloc[0]
    end = min(best + cd, k)
    ax.hlines(1.15, best, end, color=RED, lw=2.5)
    ax.text((best + end) / 2, 1.165, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_title(title, fontsize=10, pad=6)


def fig4(ranks, t7):
    fig, axes = plt.subplots(3, 1, figsize=(7.4, 7.6))
    for ax, d in zip(axes, DS):
        r = pd.Series(ranks[d])
        row = t7[t7.dataset == d].iloc[0]
        p = row.friedman_p
        ptxt = f"{p:.1e}".replace("e-0", " × 10^-").replace("e-", " × 10^-")
        base, exp = ptxt.split(" × 10^")
        cd_diagram(ax, r, row.nemenyi_CD, f"{TITLE[d]}  (Friedman p = ${base} \\times 10^{{{exp}}}$, N = 15 folds)")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig4_cd.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig5(main):
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.6))
    for ax, d in zip(axes, DS):
        g = main[(main.dataset == d) & (main.method == "SA-AGFS")]
        U = g.universe.iloc[0].split("|")
        sets = [set(s.split("|")) for s in g.selected]
        freq = pd.Series({c: np.mean([c in s for s in sets]) for c in U})
        freq = freq.sort_values(kind="stable")
        if len(freq) > 19:
            freq = freq.tail(19)
        names = [f"{c} ({LABELS[c]})" if c in LABELS else c for c in freq.index]
        ax.barh(names, freq.values, color=[RED if v >= 0.8 - 1e-9 else "#2e86c1" for v in freq.values])
        ax.axvline(0.8, ls=":", color=GREY, lw=1)
        ax.set_xlim(0, 1)
        ax.set_title(f"{TITLE[d]} (d = {len(U)})", fontsize=11)
        ax.set_xlabel(f"Selection frequency over {len(g)} outer folds")
        ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig5_frequency.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    import os
    os.makedirs(OUT, exist_ok=True)
    summ = pd.read_csv(f"{RES}/summary.csv")
    main = pd.read_csv(f"{RES}/results_main.csv", low_memory=False)
    t7 = pd.read_csv(f"{RES}/table7.csv")
    ranks = json.load(open(f"{RES}/ranks.json"))
    fig2()
    fig3(summ)
    fig4(ranks, t7)
    fig5(main)
    print("figures written to", OUT)
