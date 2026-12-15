"""Figures and the wall-clock table of the manuscript, from the artefacts in data/processed/routing/.

Writes to figures/:
  fig_calibration_2x2.pdf  optimal queries and expansions for each head (point, Gaussian) and calibration
                           level (per node, per query), calibrated in each of the 11 settings (eps = 0.01)
  fig_shift.pdf            optimal queries with the Ghent constants used unchanged on other cities and
                           wind speeds, against per-query recalibration in each setting (eps = 0.01)
  fig_coverage.pdf         guaranteed coverage against the number of calibration queries (i.i.d. and
                           goal-disjoint) and against the number of calibration goals (goal-level rule)
  graphical_abstract.pdf   optimal queries in Berlin and in calm air: Ghent constants used unchanged
                           against per-query recalibration, for both heads (eps = 0.01)

Reads only CSV files written by 02-04; trains and searches nothing.
"""
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import common as C

O = C.OUT
FIG = C.ROOT / "figures"
FIG.mkdir(exist_ok=True)

# Categorical slots 1 and 2 of a colour-vision-deficiency-checked palette; every series also has its own
# marker, so identity never rests on colour alone.
BLUE, ORANGE, GREY, INK = "#257de0", "#f47230", "#8c8c8c", "#191919"
HEAD_COLOR = {"point": BLUE, "gauss": ORANGE}
HEAD_NAME = {"point": "Point head", "gauss": "Gaussian head"}

plt.rcParams.update({
    "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#666666",
    "axes.linewidth": 0.6, "xtick.color": "#666666", "ytick.color": "#666666", "axes.labelcolor": INK,
    "text.color": INK, "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e6e6e6", "grid.linewidth": 0.5,
    "lines.linewidth": 1.2, "lines.markersize": 4.5, "pdf.fonttype": 42, "legend.frameon": False,
})
MM = 1 / 25.4
FULL_W = 190 * MM                                     # Elsevier full text width


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    print("wrote", FIG / name)


# ----------------------------------------------------------------------------- the 11 settings
WINDS = [0.0, 2.5, 5.0, 7.5, 10.0]                    # Ghent, 1.0 km legs; 5 m/s is the training wind
CITIES = ["ghent", "barcelona", "lisbon", "amsterdam", "berlin", "ghent_merged_1.0km"]
CITY_LABEL = {"ghent": "Ghent", "barcelona": "Barcelona", "lisbon": "Lisbon", "amsterdam": "Amsterdam",
              "berlin": "Berlin", "ghent_merged_1.0km": "Ghent\nmerged"}

bw = pd.read_csv(O / "baselines_wind.csv").set_index(["v_w", "arm"])
bm = pd.read_csv(O / "baselines_multicity.csv").set_index(["graph", "arm"])
ws = pd.read_csv(O / "wind_sweep.csv").set_index("v_w")
tr = pd.read_csv(O / "transfer.csv").set_index("graph")
assert sorted(ws.index) == WINDS and sorted(tr.index) == sorted(CITIES)


def val(setting, arm, col="opt_pct"):
    kind, key = setting
    return float((bw if kind == "wind" else bm).loc[(key, arm), col])


SETTINGS = [("wind", v) for v in WINDS] + [("city", g) for g in CITIES]

# The summary tables of 03 and 04 must agree with the per-arm rows used here.
for arm, ccol, wcol in [("nn_node_zs", "zs_opt_reopen_pct", "nn_opt_pct"),
                        ("nn_query_zs_e01", "nn_query_zs_opt_pct", "nn_query_zs_opt_pct"),
                        ("gauss_zs_e01", "gauss_zs_opt_pct", "gauss_zs_opt_pct"),
                        ("gauss_node_zs_e01", "gauss_node_zs_opt_pct", "gauss_node_zs_opt_pct"),
                        ("nn_query_e01", "q_opt_reopen_pct", "nn_q_opt_pct"),
                        ("gauss_conf_e01", "gauss_q_opt_pct", "gauss_q_opt_pct"),
                        ("nn_node", "recal_opt_reopen_pct", "nn_recal_opt_pct")]:
    for g in CITIES:
        assert val(("city", g), arm) == tr.loc[g, ccol], (arm, g)
    for v in WINDS:
        assert val(("wind", v), arm) == ws.loc[v, wcol], (arm, v)

# head x level -> arm, calibrated in each setting
ARM2x2 = {("point", "node"): "nn_node", ("point", "query"): "nn_query_e01",
          ("gauss", "node"): "gauss_node_e01", ("gauss", "query"): "gauss_conf_e01"}
LEVEL_STYLE = {"node": dict(marker="^", mfc="white"), "query": dict(marker="o")}
LEVEL_NAME = {"node": "per-node calibration", "query": "per-query calibration"}


def setting_axis(ax):
    x = list(range(len(SETTINGS)))
    ax.set_xticks(x)
    ax.set_xticklabels([f"{v:g}" for v in WINDS] + [CITY_LABEL[g] for g in CITIES])
    ax.axvline(len(WINDS) - 0.5, color="#bbbbbb", lw=0.6)
    ax.set_xlim(-0.6, len(SETTINGS) - 0.4)
    return x


# ----------------------------------------------------------------------------- Fig.: 2 x 2 design
fig, axs = plt.subplots(2, 1, figsize=(FULL_W, 105 * MM), sharex=True)
offs = {("point", "node"): -0.24, ("point", "query"): -0.08, ("gauss", "node"): 0.08, ("gauss", "query"): 0.24}
lo = 100.0
for (head, level), arm in ARM2x2.items():
    opt = [val(s, arm) for s in SETTINGS]
    rel = [val(s, arm, "exp_mean") / val(s, "astar_lb", "exp_mean") for s in SETTINGS]
    lo = min(lo, min(opt))
    xs = [i + offs[(head, level)] for i in range(len(SETTINGS))]
    kw = dict(color=HEAD_COLOR[head], mec=HEAD_COLOR[head], ls="none", **LEVEL_STYLE[level])
    axs[0].plot(xs, opt, **kw)
    axs[1].plot(xs, rel, **kw)
axs[0].axhline(99, color=GREY, ls="--", lw=0.8)
axs[0].text(len(SETTINGS) - 0.45, 99, r"$1-\varepsilon$", va="bottom", ha="right", color="#666666", fontsize=6.5)
axs[0].set_ylim(math.floor(lo) - 1, 100.6)
axs[0].axvline(len(WINDS) - 0.5, color="#bbbbbb", lw=0.6)
axs[0].set_ylabel("Optimal queries (%)")
axs[0].set_title("(a) Share of queries answered with an optimal route", loc="left")
axs[1].axhline(1, color=GREY, ls="--", lw=0.8)
axs[1].text(len(SETTINGS) - 0.45, 1, r"A* with $h_{lb}$", va="bottom", ha="right", color="#666666", fontsize=6.5)
axs[1].set_ylim(0, None)
axs[1].set_ylabel("Expansions / A* with $h_{lb}$")
axs[1].set_title("(b) Node expansions relative to A* with the admissible wind bound", loc="left")
setting_axis(axs[1])
axs[1].text((len(WINDS) - 1) / 2, -0.30, "Ghent, 1.0 km legs: wind speed (m/s); trained at 5 m/s",
            transform=axs[1].get_xaxis_transform(), ha="center", va="top", fontsize=7)
axs[1].text(len(WINDS) + (len(CITIES) - 1) / 2, -0.30, "Cities, wind 5 m/s",
            transform=axs[1].get_xaxis_transform(), ha="center", va="top", fontsize=7)
handles = [Line2D([], [], color=HEAD_COLOR[h], mec=HEAD_COLOR[h], ls="none", **LEVEL_STYLE[l],
                  label=f"{HEAD_NAME[h]}, {LEVEL_NAME[l]}") for (h, l) in ARM2x2]
fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.03))
fig.tight_layout(rect=(0, 0, 1, 0.96))
save(fig, "fig_calibration_2x2.pdf")

# ----------------------------------------------------------------------------- Fig.: distribution shift
SHIFT = {"point": [("nn_node_zs", "node", "Ghent constant, per node"),
                   ("nn_query_zs_e01", "query", "Ghent constant, per query"),
                   ("nn_query_e01", "recal", "Recalibrated per query")],
         "gauss": [("gauss_node_zs_e01", "node", "Ghent constant, per node"),
                   ("gauss_zs_e01", "query", "Ghent constant, per query"),
                   ("gauss_conf_e01", "recal", "Recalibrated per query")]}
SHIFT_STYLE = {"node": dict(marker="^", mfc="white", ls=":"), "query": dict(marker="o", mfc="white", ls="--"),
               "recal": dict(marker="o", ls="-")}
fig, axs = plt.subplots(2, 2, figsize=(FULL_W, 110 * MM), sharey=True,
                        gridspec_kw={"width_ratios": [len(CITIES), len(WINDS)]})
for r, head in enumerate(("point", "gauss")):
    for arm, kind, _ in SHIFT[head]:
        st = dict(color=HEAD_COLOR[head], mec=HEAD_COLOR[head], **SHIFT_STYLE[kind])
        axs[r, 0].plot(range(len(CITIES)), [val(("city", g), arm) for g in CITIES], **{**st, "ls": "none"})
        axs[r, 1].plot(WINDS, [val(("wind", v), arm) for v in WINDS], **st)
    axs[r, 0].set_ylabel(f"{HEAD_NAME[head]}\noptimal queries (%)")
    for c in (0, 1):
        axs[r, c].axhline(99, color=GREY, ls="--", lw=0.8)
    axs[r, 0].set_xticks(range(len(CITIES)))
    axs[r, 0].set_xticklabels([CITY_LABEL[g] for g in CITIES] if r == 1 else [])
    axs[r, 1].set_xticks(WINDS)
    axs[r, 1].set_xticklabels([f"{v:g}" for v in WINDS] if r == 1 else [])
    axs[r, 1].axvline(C.V_W, color="#bbbbbb", lw=0.6)
axs[0, 0].set_title("(a) Other cities, wind 5 m/s", loc="left")
axs[0, 1].set_title("(b) Ghent, 1.0 km legs, other wind speeds", loc="left")
axs[1, 1].set_xlabel("Wind speed (m/s); trained at 5 m/s")
axs[0, 0].set_ylim(0, 103)
handles = [Line2D([], [], color=INK, mec=INK, **SHIFT_STYLE[k], label=lab) for _, k, lab in SHIFT["point"]]
handles += [Line2D([], [], color=GREY, ls="--", lw=0.8, label=r"$1-\varepsilon$ ($\varepsilon$ = 0.01)")]
fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.03))
fig.tight_layout(rect=(0, 0, 1, 0.95))
save(fig, "fig_shift.pdf")

# ----------------------------------------------------------------------------- Fig.: coverage
cov = pd.read_csv(O / "conformal_coverage.csv")
gsw = pd.read_csv(O / "conformal_goal_sweep.csv")
EPS = [0.01, 0.05, 0.10]
RULES = {"point": [("node", "iid", "Per node, i.i.d. queries", "node"),
                   ("query", "iid", "Per query, i.i.d. queries", "recal"),
                   ("query", "goal-disjoint", "Per query, unseen goals", "query")],
         "gauss": [("gauss_node", "iid", "Per node, i.i.d. queries", "node"),
                   ("gauss_conf", "iid", "Per query, i.i.d. queries", "recal"),
                   ("gauss_conf", "goal-disjoint", "Per query, unseen goals", "query")]}
fig, axs = plt.subplots(3, 3, figsize=(FULL_W, 150 * MM), sharey="col")
for c, eps in enumerate(EPS):
    for r, head in enumerate(("point", "gauss")):
        ax = axs[r, c]
        for j, (rule, scheme, _, kind) in enumerate(RULES[head]):
            d = cov[(cov.rule == rule) & (cov.scheme == scheme) & (cov.eps.round(2) == eps)].sort_values("n_cal")
            assert len(d) == 4, (rule, scheme, eps)
            x = d.n_cal * (1 + 0.06 * (j - 1))
            st = dict(color=HEAD_COLOR[head], mec=HEAD_COLOR[head], **SHIFT_STYLE[kind])
            ax.plot(x, d.guaranteed_mean, **st)
            ax.vlines(x, d.guaranteed_p5, d.guaranteed_mean, color=HEAD_COLOR[head], lw=0.7)
        ax.set_xscale("log")
        ax.set_xticks([100, 200, 500, 1000])
        ax.set_xticklabels(["100", "200", "500", "1000"])
        ax.minorticks_off()
        if r == 1:
            ax.set_xlabel("Calibration queries")
    ax = axs[2, c]
    for head in ("point", "gauss"):
        d = gsw[(gsw["head"] == ("nn" if head == "point" else "gauss")) & (gsw.eps.round(2) == eps)].sort_values("n_goals")
        x = d.n_goals * (0.96 if head == "point" else 1.04)
        ax.plot(x, d.guaranteed_mean, color=HEAD_COLOR[head], mec=HEAD_COLOR[head], marker="s", ls="-")
        ax.vlines(x, d.guaranteed_p5, d.guaranteed_mean, color=HEAD_COLOR[head], lw=0.7)
    ax.set_xscale("log")
    ax.set_xticks([20, 40, 60, 100, 200])
    ax.set_xticklabels(["20", "40", "60", "100", "200"])
    ax.minorticks_off()
    ax.set_xlim(15, 260)
    ax.set_xlabel("Calibration goals")
    for r in range(3):
        axs[r, c].axhline(1 - eps, color=GREY, ls="--", lw=0.8)
    axs[0, c].set_title(rf"$\varepsilon$ = {eps:.2f}", loc="center")
for r, lab in enumerate(("Point head", "Gaussian head", "Per goal, unseen goals")):
    axs[r, 0].set_ylabel(f"{lab}\nguaranteed coverage")
handles = [Line2D([], [], color=INK, mec=INK, **SHIFT_STYLE[k], label=lab) for _, _, lab, k in RULES["point"]]
handles += [Line2D([], [], color=c_, mec=c_, marker="s", label="Per goal, " + {"point": "point head", "gauss": "Gaussian head"}[h])
            for h, c_ in HEAD_COLOR.items()]
handles += [Line2D([], [], color=GREY, ls="--", lw=0.8, label=r"$1-\varepsilon$")]
fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.05))
fig.tight_layout(rect=(0, 0, 1, 0.95))
save(fig, "fig_coverage.pdf")

# ----------------------------------------------------------------------------- graphical abstract
# Two shifts from the training setting (Ghent, 1.0 km legs, 5 m/s): another city (Berlin) and calm air.
GA = [(("city", "berlin"), "Another city (Berlin)"), (("wind", 0.0), "Calm air (trained at 5 m/s)")]
GA_CAT = ["Transferred,\nper node", "Transferred,\nper query", "Recalibrated,\nper query"]
fig, axs = plt.subplots(1, 2, figsize=(130 * MM, 62 * MM), sharey=True)
for ax, (setting, title) in zip(axs, GA):
    for h, head in enumerate(("point", "gauss")):
        vals = [val(setting, arm) for arm, _, _ in SHIFT[head]]
        xs = [i + (h - 0.5) * 0.36 for i in range(3)]
        ax.bar(xs, vals, width=0.34, color=HEAD_COLOR[head], edgecolor="white", linewidth=0.8,
               label=HEAD_NAME[head])
        for x, v in zip(xs, vals):
            ax.text(x, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=6.5, color=INK)
    ax.axhline(99, color=GREY, ls="--", lw=0.8)
    ax.set_xticks(range(3))
    ax.set_xticklabels(GA_CAT, fontsize=6.5)
    ax.set_title(title, loc="left")
    ax.grid(False)
axs[0].set_ylim(0, 112)
axs[0].set_yticks([0, 25, 50, 75, 100])
axs[0].set_ylabel("Queries with an optimal route (%)")
fig.text(0.5, -0.02, "Transferred: constants calibrated in Ghent at 5 m/s, used unchanged", ha="center", fontsize=6.5, color="#666666")
axs[0].text(-0.42, 100,r"$1-\varepsilon$", va="bottom", ha="left", color="#666666", fontsize=6.5)
fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.06))
fig.tight_layout(rect=(0, 0, 1, 0.93))
save(fig, "graphical_abstract.pdf")
