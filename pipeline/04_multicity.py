"""Transfer of the Ghent heuristic to other graphs, and per-graph recalibration of alpha_k.

Graphs: the five cities at 1.5 km (Ghent included, so the training city is compared at the same
radius), plus Ghent at 1.0 km over 50 m-merged sites. For each graph: 100 queries; 20 calibration
goals disjoint from the benchmark goals; the same pairs for the zero-shot and recalibrated arms.
Per arm: inadmissible-node rate (mean over the benchmark goals), exact optimality with and without
node reopening, expansions, and the expansions of A* with the admissible h_lb on the same
queries (the admissible baseline each learned arm has to beat). Also the time to recalibrate (20 backward Dijkstra solves plus 20
forward passes). The quantile is the split-conformal order statistic (common.conformal_lower).
Per graph, alpha_q is also recalibrated at the query level on 200 i.i.d. queries whose goals are
not benchmark goals, timed from the construction of the graph, and every comparison arm of
arms.py runs on the same queries, with the constants calibrated on Ghent at 1.0 km also used unchanged
(transferred arms; columns gauss_zs_* and nn_query_zs_* at eps = 0.01). Writes transfer.csv, baselines_multicity.csv and
calibration_multicity.json (the constants calibrated on each graph).
"""
import argparse
import json
import random
import time

import networkx as nx
import numpy as np
import pandas as pd

import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import common as C
import arms as A
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="")
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--cities", default="ghent,barcelona,lisbon,amsterdam,berlin")
args = ap.parse_args()
sfx = f"_{args.tag}" if args.tag else ""
EPS = 0.01


graphs, build_s = {}, {}
for c in args.cities.split(","):
    t0 = time.perf_counter(); graphs[c] = C.build_graph(c, C.MAX_EDGE_CITY_M); build_s[c] = time.perf_counter() - t0
t0 = time.perf_counter(); graphs["ghent_merged_1.0km"] = C.merged_ghent(); build_s["ghent_merged_1.0km"] = time.perf_counter() - t0
GH = C.make_model(out_dim=2)
GH.load_state_dict(torch.load(C.OUT / f"gat_gauss{sfx}.pt", map_location="cpu", weights_only=True))
GH.eval()
N_CAL_Q = 200
cq = json.load(open(C.OUT / f"conformal_query_meta{sfx}.json"))
TR = A.transfer_constants(cq["calibration"], json.load(open(C.OUT / f"train_meta{sfx}.json"))["alpha_k"])   # Ghent 1.0 km
rows, long = [], []
cal_all = {}
for name, G in graphs.items():
    NH, alpha0 = C.load_trained(G, C.OUT / f"gat_heuristic{sfx}.pt", C.OUT / f"train_meta{sfx}.json")
    nodes = list(G.nodes)
    rng = random.Random(f"{C.SEED}-{name}")
    pairs = []
    while len(pairs) < args.n:
        s, g = rng.choice(nodes), rng.choice(nodes)
        if s != g and nx.has_path(G, s, g):
            pairs.append((s, g))
    bench_goals = {g for _, g in pairs}
    cal_goals = rng.sample(sorted(set(nodes) - bench_goals), 20)
    t0 = time.perf_counter()
    ratios = np.concatenate([C.kstar_ratios(G, g, NH.k_pred(g)) for g in cal_goals])
    alpha_loc = float(min(C.conformal_lower(ratios, EPS)[0], 1.0))
    t_recal = time.perf_counter() - t0
    # query-level recalibration, timed from the graph construction (build time measured above)
    t0 = time.perf_counter()
    NHq, _ = C.load_trained(G, C.OUT / f"gat_heuristic{sfx}.pt", C.OUT / f"train_meta{sfx}.json")
    cal_q = A.iid_queries(G, sorted(set(nodes) - bench_goals), N_CAL_Q, random.Random(f"{C.SEED}-{name}-calq"))
    alpha_q, k_q, n_q = A.recal_query_alpha(G, NHq, cal_q, EPS)
    t_q = time.perf_counter() - t0 + build_s[name]
    assert not {g for _, g in cal_q} & bench_goals
    hs_cache = {g: C.hstar(G, g) for g in bench_goals}
    kp_cache = {g: NH.k_pred(g) for g in bench_goals}
    hl_cache = {g: C.h_lb(G, g) for g in bench_goals}
    rec = {"graph": name, "nodes": G.number_of_nodes(), "edges": G.number_of_edges(), "alpha_ghent": alpha0, "alpha_local": alpha_loc,
           "recal_seconds": t_recal, "alpha_q_local": alpha_q, "alpha_q_k": k_q, "alpha_q_n": n_q, "recal_q_seconds": t_q}
    ctx = A.Ctx(G, NH, GH)
    cal = A.calibrate(ctx, cal_q)
    cal_all[name] = {"alpha_node_local": alpha_loc, "calibration": cal}
    qa = {"exp": [], "opt": [], "guar": []}
    for s, g in pairs:
        hq = {n: max(alpha_q * float(kp_cache[g][i]) * hl_cache[g][n], hl_cache[g][n]) for i, n in enumerate(nodes)}
        c, e, _, _ = C.astar(G, s, g, hq)
        qa["exp"].append(e); qa["opt"].append(C.exact(c / hs_cache[g][s])); qa["guar"].append(alpha_q <= ctx.goal(g)["S"][s])
        for arm, r in A.run_arms(ctx, s, g, cal, alpha_loc, transfer=TR).items():
            long.append({"graph": name, "s": s, "g": g, "arm": arm, **r})
    rec.update(q_exp_reopen=np.mean(qa["exp"]), q_opt_reopen_pct=100 * np.mean(qa["opt"]), q_guaranteed_pct=100 * np.mean(qa["guar"]))
    for arm, a in (("zs", alpha0), ("recal", alpha_loc)):
        inad, opt_r, opt_n, exp_r, exp_n, dexp, lbexp = [], [], [], [], [], [], []
        for s, g in pairs:
            hs, kp, hl = hs_cache[g], kp_cache[g], hl_cache[g]
            h = {n: max(a * float(kp[i]) * hl[n], hl[n]) for i, n in enumerate(nodes)}
            opt = hs[s]
            c, e, _, _ = C.astar(G, s, g, h); opt_r.append(C.exact(c / opt)); exp_r.append(e)
            c, e, _, _ = C.astar(G, s, g, h, reopen=False); opt_n.append(C.exact(c / opt)); exp_n.append(e)
            inad.append(100 * np.mean([h[n] > hs[n] * (1 + 1e-9) + 1e-12 for n in hs]))
            if arm == "zs":
                _, e, _, _ = C.astar(G, s, g, C.h_zero(G, g)); dexp.append(e)
                _, e, _, _ = C.astar(G, s, g, hl); lbexp.append(e)
        if arm == "zs":
            rec["dijk_exp"] = np.mean(dexp)
            rec["lb_exp"] = np.mean(lbexp)
            rec["lb_speedup"] = rec["dijk_exp"] / rec["lb_exp"]
        rec.update({f"{arm}_inad_node_pct": np.mean(inad), f"{arm}_opt_reopen_pct": 100 * np.mean(opt_r),
                    f"{arm}_opt_noreopen_pct": 100 * np.mean(opt_n), f"{arm}_exp_reopen": np.mean(exp_r),
                    f"{arm}_exp_noreopen": np.mean(exp_n), f"{arm}_speedup_reopen": rec["dijk_exp"] / np.mean(exp_r),
                    f"{arm}_gain_over_lb": rec["lb_exp"] / np.mean(exp_r)})
    rec["q_speedup_reopen"] = rec["dijk_exp"] / rec["q_exp_reopen"]
    rec["q_gain_over_lb"] = rec["lb_exp"] / rec["q_exp_reopen"]
    rec.update(A.transfer_columns(long, "graph", name))
    rows.append(rec)
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items()}, flush=True)
pd.DataFrame(rows).to_csv(C.OUT / f"transfer{sfx}.csv", index=False)
C.save_json(cal_all, f"calibration_multicity{sfx}.json")
pd.DataFrame(long).to_csv(C.OUT / f"baselines_multicity_queries{sfx}.csv", index=False)
A.summarise(long, by=("graph", "arm")).to_csv(C.OUT / f"baselines_multicity{sfx}.csv", index=False)
