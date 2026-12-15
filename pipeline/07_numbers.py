"""Every number the manuscript quotes, as LaTeX macros, from the artefacts in data/processed/routing/.

Writes data/processed/routing/numbers.tex (\\newcommand{\\Vname}{value}) and prints a readable list.
The manuscript \\input's this file; a macro that is not defined stops the compilation, so no
number can be quoted that this script did not produce.
"""
import argparse
import json
import re

import pandas as pd

import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import common as C

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="")
args = ap.parse_args()
sfx = f"_{args.tag}" if args.tag else ""
O = C.OUT
M = {}


def put(name, value, fmt="{:.1f}"):
    assert re.fullmatch(r"[A-Za-z]+", name), name
    assert name not in M, f"macro defined twice: {name}"
    M[name] = fmt.format(value) if not isinstance(value, str) else value


tm = json.load(open(O / f"train_meta{sfx}.json"))
put("alphak", tm["alpha_k"], "{:.4f}"); put("testInadPct", tm["test_inadmissible_node_pct"], "{:.2f}")
put("ghentNodes", tm["graph"]["nodes"], "{:d}"); put("ghentEdges", tm["graph"]["edges"], "{:,}")
put("vc", C.V_C, "{:.0f}"); put("Pcruise", C.P_CRUISE_W, "{:.1f}"); put("Epack", C.E_PACK_WH, "{:.1f}")
put("epochsRun", tm["epochs_run"], "{:d}"); put("trainMin", tm["train_seconds"] / 60, "{:.0f}")
put("kTrainMax", tm["kstar_train"]["max"], "{:.3f}"); put("kTrainMean", tm["kstar_train"]["mean"], "{:.3f}")

b = json.load(open(O / f"bench_ghent_summary{sfx}.json"))
for key, tag in (("dijkstra", "dijk"), ("bidir", "bidir"), ("h_lb", "lb"), ("h_nowind", "nw"), ("neural_reopen", "nn"), ("neural_noreopen", "nnNoRe")):
    d = b[key]
    put(f"{tag}Exp", d["exp_mean"]); put(f"{tag}Spd", d["speedup_vs_dijkstra"], "{:.2f}")
    if "opt_pct" in d:
        put(f"{tag}Opt", d["opt_pct"]); put(f"{tag}GapMax", d["gap_max"], "{:.2f}"); put(f"{tag}GapP", d["gap_p95"], "{:.2f}")
    if "ms_mean" in d:
        put(f"{tag}Ms", d["ms_mean"], "{:.2f}")
put("nwSubopt", 100 - b["h_nowind"]["opt_pct"])
fc = b["failure_causes_noreopen"]
put("failSub", fc["suboptimal"], "{:d}"); put("failInad", fc["with_inadmissible_node_on_opt_path"], "{:d}"); put("failIncons", fc["inconsistency_only"], "{:d}")
put("gapMaxWh", b["gap_abs"]["max_Wh"], "{:.2f}"); put("gapPWh", b["gap_abs"]["p95_Wh"], "{:.2f}")
put("nnFeatMs", b["neural_time_ms"]["feat"], "{:.1f}"); put("nnFwdMs", b["neural_time_ms"]["fwd"], "{:.1f}"); put("nnSearchMs", b["neural_time_ms"]["search"], "{:.2f}")
put("drlOk", b["drl_bc"]["success_pct"]); put("drlOpt", b["drl_bc"]["opt_pct"])

w = pd.read_csv(O / f"wind_sweep{sfx}.csv")
for _, r in w.iterrows():
    t = {0.0: "Zero", 2.5: "TwoFive", 5.0: "Five", 7.5: "SevenFive", 10.0: "Ten"}[r["v_w"]]
    put(f"sweep{t}NN", r["nn_exp"]); put(f"sweep{t}LB", r["lb_exp"]); put(f"sweep{t}NNopt", r["nn_opt_pct"]); put(f"sweep{t}NWsub", r["nw_subopt_pct"])
    put(f"sweep{t}NNinad", r["nn_inad_node_pct"]); put(f"sweep{t}Alpha", r["alpha_recal"], "{:.3f}")
    put(f"sweep{t}RCopt", r["nn_recal_opt_pct"]); put(f"sweep{t}RCinad", r["nn_recal_inad_node_pct"]); put(f"sweep{t}RC", r["nn_recal_exp"])

tr = pd.read_csv(O / f"transfer{sfx}.csv")
for _, r in tr.iterrows():
    t = {"ghent": "Gh", "amsterdam": "Am", "barcelona": "Ba", "berlin": "Be", "lisbon": "Li", "ghent_merged_1.0km": "Gm"}[r["graph"]]
    for c in ("zs_inad_node_pct", "recal_inad_node_pct", "zs_opt_reopen_pct", "recal_opt_reopen_pct", "zs_opt_noreopen_pct", "zs_speedup_reopen", "recal_speedup_reopen"):
        put(t + "".join(p.capitalize() for p in c.split("_")).replace("Pct", ""), r[c])
    put(f"{t}LbSpd", r["lb_speedup"], "{:.2f}"); put(f"{t}ZsGainLb", r["zs_gain_over_lb"], "{:.2f}"); put(f"{t}RecalGainLb", r["recal_gain_over_lb"], "{:.2f}")
    put(f"{t}AlphaLoc", r["alpha_local"], "{:.3f}"); put(f"{t}RecalSec", r["recal_seconds"], "{:.1f}")

tg = json.load(open(O / f"timing{sfx}.json"))
put("breakEvenN", tg["ghent_1.0km"]["break_even_N"], "{:.0f}")

kd = json.load(open(O / f"kstar_decomposition{sfx}.json"))
put("kMax", kd["k_max"], "{:.3f}"); put("kWindBound", kd["wind_part_bound"], "{:.2f}"); put("kAboveWindPct", kd["share_k_above_wind_bound_pct"])

rv = pd.read_csv(O / f"routes_vs_direct{sfx}.csv")
for city, d in rv.groupby("city"):
    t = {"ghent": "Gh", "amsterdam": "Am", "barcelona": "Ba", "berlin": "Be", "lisbon": "Li"}[city]
    put(f"{t}RouteFeas", 100 * (d["route_soc"] <= C.SOC_USABLE).mean())
    put(f"{t}DirectFeas", 100 * (d["direct_soc"] <= C.SOC_USABLE).mean())
    put(f"{t}RouteOverDirect", d["route_over_direct"].median(), "{:.3f}")

# ----------------------------------------------------------------------------- N6: conformal calibration and comparison arms
EPSW = {"e01": "One", "e05": "Five", "e10": "Ten", 0.01: "One", 0.05: "Five", 0.1: "Ten"}
NCW = {100: "Hundred", 200: "TwoHundred", 500: "FiveHundred", 1000: "Thousand"}


def tok(arm):
    """Arm name -> letters only: nn_query_e01 -> NnQueryOne, wastar_w1.05 -> WastarWFive."""
    out = []
    for p in arm.split("_"):
        if p in EPSW:
            out.append(EPSW[p])
        elif p.startswith("w1."):
            out.append("W" + {"01": "One", "05": "Five", "10": "Ten"}[p[3:]])
        else:
            out.append(p.capitalize())
    return "".join(out)


def put_opt(name, value, fmt):
    put(name, value if value is not None and value == value else "n/a", fmt)


put("alphakPct", tm["alpha_k_percentile"], "{:.4f}"); put("alphakOrderK", tm["alpha_k_order_k"], "{:d}")
put("nCalRatios", tm["n_cal_ratios"], "{:,}")
cq = json.load(open(O / f"conformal_query_meta{sfx}.json"))
cal = cq["calibration"]
put("nCalQ", cal["n_queries"], "{:d}"); put("nCalQGoals", cal["n_goals"], "{:d}"); put("sahayDelta", cal["sahay_delta_s"], "{:.1f}")
put("SqInfPct", 100 * cq["S_q_inf_share"])
for e, d in cal["eps"].items():
    t = EPSW[e]
    put_opt(f"alphaQ{t}", d["query"]["value"], "{:.4f}"); put(f"alphaQk{t}", d["query"]["k"], "{:d}")
    put_opt(f"alphaGoal{t}", d["goal"]["value"], "{:.4f}"); put_opt(f"alphaNode{t}", d["node"]["value"], "{:.4f}")
    put_opt(f"nolearnC{t}", d["nolearn"]["value"], "{:.4f}"); put_opt(f"gaussZ{t}", d["gauss_z"]["value"], "{:.3f}")
    put(f"gaussZuncal{t}", d["gauss_z_uncal"], "{:.3f}")
    put_opt(f"gaussNodeZ{t}", d["gauss_node_z"]["value"], "{:.3f}")

cv = pd.read_csv(O / f"conformal_coverage{sfx}.csv")
for _, r in cv.iterrows():
    if r["rule"] != "query" and r["n_cal"] != 500:
        continue
    t = {"iid": "Iid", "goal-disjoint": "Gd"}[r["scheme"]] + tok(r["rule"]) + EPSW[round(r["eps"], 2)] + NCW[r["n_cal"]]
    for col, nm in (("guaranteed_mean", "GuarMean"), ("guaranteed_p5", "GuarPfive"), ("realized_mean", "RealMean"),
                    ("realized_p5", "RealPfive"), ("realized_p95", "RealPninetyfive"), ("constant_mean", "Const")):
        put(f"cov{t}{nm}", 100 * r[col] if nm != "Const" else r[col], "{:.2f}" if nm != "Const" else "{:.4f}")
    if r["n_cal"] == 500 and r["rule"] in ("node", "query", "gauss_node", "gauss_conf") and r.get("expanded_inad_pct") == r.get("expanded_inad_pct"):
        put(f"cov{t}ExpInad", r["expanded_inad_pct"], "{:.2f}"); put(f"cov{t}CalInad", r["cal_node_inad_pct"], "{:.2f}")
    if r["rule"] in ("node", "gauss_node"):
        put(f"cov{t}NodeCov", 100 * r["node_cov_mean"], "{:.2f}")

bl = pd.read_csv(O / f"baselines_ghent{sfx}.csv")
for _, r in bl.iterrows():
    t = "bl" + tok(r["arm"])
    put(f"{t}Opt", r["opt_pct"]); put(f"{t}GapMax", r["gap_max_pct"], "{:.2f}"); put(f"{t}GapMaxWh", r["gap_max_Wh"], "{:.2f}")
    put(f"{t}GapMean", r["gap_mean_pct"], "{:.3f}"); put(f"{t}Exp", r["exp_mean"]); put(f"{t}ExpMed", r["exp_median"], "{:.0f}")
    put(f"{t}Reopen", r["reopen_mean"], "{:.2f}"); put(f"{t}Ms", r["ms_mean"], "{:.1f}")

for _, r in tr.iterrows():
    t = {"ghent": "Gh", "amsterdam": "Am", "barcelona": "Ba", "berlin": "Be", "lisbon": "Li", "ghent_merged_1.0km": "Gm"}[r["graph"]]
    put_opt(f"{t}AlphaQ", r["alpha_q_local"], "{:.3f}"); put(f"{t}RecalQSec", r["recal_q_seconds"], "{:.1f}")
    put(f"{t}QOpt", r["q_opt_reopen_pct"]); put(f"{t}QGuar", r["q_guaranteed_pct"]); put(f"{t}QGainLb", r["q_gain_over_lb"], "{:.2f}")
bm = pd.read_csv(O / f"baselines_multicity{sfx}.csv")
for _, r in bm.iterrows():
    t = "bm" + {"ghent": "Gh", "amsterdam": "Am", "barcelona": "Ba", "berlin": "Be", "lisbon": "Li", "ghent_merged_1.0km": "Gm"}[r["graph"]] + tok(r["arm"])
    put(f"{t}Opt", r["opt_pct"]); put(f"{t}Exp", r["exp_mean"]); put(f"{t}GapMax", r["gap_max_pct"], "{:.2f}")

for _, r in w.iterrows():
    t = {0.0: "Zero", 2.5: "TwoFive", 5.0: "Five", 7.5: "SevenFive", 10.0: "Ten"}[r["v_w"]]
    put_opt(f"sweep{t}AlphaQ", r["alpha_q_recal"], "{:.3f}"); put(f"sweep{t}QOpt", r["nn_q_opt_pct"]); put(f"sweep{t}QGuar", r["nn_q_guaranteed_pct"])
    put(f"sweep{t}QExp", r["nn_q_exp"]); put(f"sweep{t}RecalQSec", r["recal_q_seconds"], "{:.1f}")
bw = pd.read_csv(O / f"baselines_wind{sfx}.csv")
for _, r in bw.iterrows():
    t = "bw" + {0.0: "Zero", 2.5: "TwoFive", 5.0: "Five", 7.5: "SevenFive", 10.0: "Ten"}[r["v_w"]] + tok(r["arm"])
    put(f"{t}Opt", r["opt_pct"]); put(f"{t}Exp", r["exp_mean"]); put(f"{t}GapMax", r["gap_max_pct"], "{:.2f}")

# ----------------------------------------------------------------------------- N7: goal-level sweep, hospital scenario, wall-clock cost
NGW = {20: "Twenty", 40: "Forty", 60: "Sixty", 100: "Hundred", 200: "TwoHundred"}
HEADW = {"nn": "Point", "gauss": "Gauss"}
GRW = {"ghent_1.0km": "GhTrain", "ghent": "Gh", "ghent_1.5km": "Gh", "barcelona": "Ba", "barcelona_1.5km": "Ba", "lisbon": "Li",
       "lisbon_1.5km": "Li", "amsterdam": "Am", "amsterdam_1.5km": "Am", "berlin": "Be", "berlin_1.5km": "Be", "ghent_merged_1.0km": "Gm"}
gs = pd.read_csv(O / f"conformal_goal_sweep{sfx}.csv")
for _, r in gs.iterrows():
    t = "gs" + HEADW[r["head"]] + EPSW[round(r["eps"], 2)] + NGW[r["n_goals"]]
    put(f"{t}GuarMean", 100 * r["guaranteed_mean"], "{:.2f}"); put(f"{t}GuarPfive", 100 * r["guaranteed_p5"], "{:.2f}")
    put(f"{t}RealMean", 100 * r["realized_mean"], "{:.2f}"); put(f"{t}GuarBelow", r["guaranteed_below_target_pct"])
    put(f"{t}Const", r["constant_mean"], "{:.4f}"); put(f"{t}Exp", r["exp_mean"]); put(f"{t}TestGoals", r["n_test_goals"], "{:d}")
put("gsPoolGoals", int(gs["n_goals"].iloc[0] + gs["n_test_goals"].iloc[0]), "{:d}")
hs = pd.read_csv(O / f"hospital_scenario{sfx}.csv")
for _, r in hs.iterrows():
    t = "hs" + GRW[r["graph"]]
    if r["eps"] == 0.01 and r["head"] == "nn":
        put(f"{t}HospAll", r["n_hospitals_all"], "{:d}"); put(f"{t}Hosp", r["n_hospitals"], "{:d}"); put(f"{t}Goals", r["n_goal_nodes"], "{:d}"); put(f"{t}MaxDist", r["max_dist_to_node_m"], "{:.0f}")
        put(f"{t}LbExp", r["lb_exp_mean"])
    t += HEADW[r["head"]] + EPSW[round(r["eps"], 2)]
    put(f"{t}GuarMean", 100 * r["guaranteed_mean"], "{:.2f}"); put(f"{t}GuarPfive", 100 * r["guaranteed_p5"], "{:.2f}")
    put(f"{t}RealMean", 100 * r["realized_mean"], "{:.2f}"); put(f"{t}RealPfive", 100 * r["realized_p5"], "{:.2f}")
    put(f"{t}Const", r["constant_mean"], "{:.4f}"); put(f"{t}Exp", r["exp_mean"])
ta = pd.read_csv(O / f"timing_arms{sfx}.csv")
# An arm whose search saves less than 1 % of the baseline's search time never pays off in practice: its
# break-even is the quotient of the overhead by a near-zero saving, so it is written "never".
SEARCH = {ref: ta[ta.arm == ref].set_index("graph")["search_ms"] for ref in ("astar_lb", "dijkstra")}


def pays_off(r, ref):
    return r["search_ms"] < 0.99 * SEARCH[ref][r["graph"]]


for _, r in ta.iterrows():
    t = "tm" + GRW[r["graph"]] + tok(r["arm"])
    put(f"{t}Over", r["overhead_ms"], "{:.2f}"); put(f"{t}Search", r["search_ms"], "{:.2f}")
    for N, nm in ((1, "NOne"), (20, "NTwenty"), (100, "NHundred")):
        put(f"{t}{nm}", r[f"per_query_ms_N{N}"], "{:.2f}")
    for c, nm, ref in (("breakeven_vs_astar_lb", "BeLb", "astar_lb"), ("breakeven_vs_dijkstra", "BeDijk", "dijkstra")):
        v = r[c]
        if v == v:
            put(f"{t}{nm}", v if v != float("inf") and pays_off(r, ref) else "never", "{:.0f}")

# ----------------------------------------------------------------------------- ranges quoted in the text
# Coverage: share of partitions below target (realized and guaranteed), every rule at n_cal = 500
for _, r in cv[cv.n_cal == 500].iterrows():
    t = {"iid": "Iid", "goal-disjoint": "Gd"}[r["scheme"]] + tok(r["rule"]) + EPSW[round(r["eps"], 2)] + "FiveHundred"
    put(f"cov{t}RealBelow", r["realized_below_target_pct"]); put(f"cov{t}GuarBelow", r["guaranteed_below_target_pct"])
# The eleven settings (6 graphs of 04, 5 wind speeds of 03), eps = 0.01
QARMS = ["nn_query_e01", "gauss_conf_e01"]
rec = list(bm[bm.arm.isin(QARMS)]["opt_pct"]) + list(bw[bw.arm.isin(QARMS)]["opt_pct"])
put("recalOptMin", min(rec), "{:.0f}"); put("recalOptMax", max(rec), "{:.0f}")
zsq = bm[bm.arm == "nn_query_zs_e01"]["opt_pct"]
put("zsPointQueryCityMin", zsq.min(), "{:.0f}"); put("zsPointQueryCityMax", zsq.max(), "{:.0f}")
zsg = bm[bm.arm == "gauss_zs_e01"]["opt_pct"]
put("zsGaussCityMin", zsg.min(), "{:.0f}"); put("zsGaussCityMax", zsg.max(), "{:.0f}")
ZARMS = ["nn_node_zs", "nn_query_zs_e01", "gauss_zs_e01", "gauss_node_zs_e01"]
put("zsAnyMin", min(list(bm[bm.arm.isin(ZARMS)]["opt_pct"]) + list(bw[bw.arm.isin(ZARMS)]["opt_pct"])), "{:.0f}")
secs = list(tr["recal_q_seconds"]) + list(w["recal_q_seconds"])
put("recalQSecMin", min(secs), "{:.1f}"); put("recalQSecMax", max(secs), "{:.1f}")
gains = []
for df, key in ((bm, "graph"), (bw, "v_w")):
    for _, d in df.groupby(key):
        lb = float(d[d.arm == "astar_lb"]["exp_mean"].iloc[0])
        gains += [lb / float(d[d.arm == arm]["exp_mean"].iloc[0]) for arm in QARMS]
put("gainQMax", max(gains), "{:.1f}")
# Wall-clock: per-goal overhead of the learned arms and break-even ranges over the arms that pay off
learned = ta[ta.arm.isin(QARMS)]
put("overMin", learned["overhead_ms"].min(), "{:.1f}"); put("overMax", learned["overhead_ms"].max(), "{:.0f}")
for c, nm, ref in (("breakeven_vs_astar_lb", "beLb", "astar_lb"), ("breakeven_vs_dijkstra", "beDijk", "dijkstra")):
    ok = learned[learned.apply(lambda r: pays_off(r, ref), axis=1)][c]
    put(f"{nm}Min", ok.min(), "{:.0f}"); put(f"{nm}Max", ok.max(), "{:.0f}")
# Hospital scenario and goal-level sweep
put("hsCases", len(hs), "{:d}")
put("hsCasesAtTarget", int((hs["guaranteed_mean"] >= hs["target"] - 1e-12).sum()), "{:d}")
put("hsRealMinOne", 100 * hs[hs.eps.round(2) == 0.01]["realized_mean"].min(), "{:.2f}")
put("gsRealMin", 100 * gs["realized_mean"].min(), "{:.2f}")
# Graph table: stations, nodes and edges
CITYW = {"ghent": "Gh", "amsterdam": "Am", "barcelona": "Ba", "berlin": "Be", "lisbon": "Li", "ghent_merged_1.0km": "Gm"}
inf = pd.read_csv(O / f"infrastructure{sfx}.csv")
for _, r in inf.iterrows():
    put(f"{CITYW[r['city']]}Stations", int(r["stations_raw"]), "{:,}")
for _, r in tr.iterrows():
    put(f"{CITYW[r['graph']]}Nodes", int(r["nodes"]), "{:,}"); put(f"{CITYW[r['graph']]}Edges", int(r["edges"]), "{:,}")
# Network sizes and Gaussian-head training
gm = json.load(open(O / f"gauss_meta{sfx}.json"))
put("nParams", tm["n_params"], "{:,}"); put("nParamsGauss", gm["n_params"], "{:,}")
put("gaussEpochs", gm["epochs_run"], "{:d}"); put("gaussTrainMin", gm["train_seconds"] / 60, "{:.0f}")

with open(O / f"numbers{sfx}.tex", "w") as f:
    for k, v in sorted(M.items()):
        f.write(f"\\newcommand{{\\V{k}}}{{{v}}}\n")
for k, v in sorted(M.items()):
    print(f"{k:28s} {v}")
