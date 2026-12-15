"""Wind sweep on Ghent: the same 100 queries at v_w = 0, 2.5, 5, 7.5, 10 m/s (all below v_c).

The heuristic is the one trained and calibrated at 5 m/s; its feature v_w/v_c tells it the wind
speed. Reports expansions and exact optimality for every method (with node reopening), and the
inadmissible-node rate of the learned heuristic at each speed, both with the alpha_k calibrated at
5 m/s and with alpha_k recalibrated at each speed on the calibration goals of the training split
(disjoint from the benchmark goals). The quantile is the split-conformal order statistic
(common.conformal_lower). At each speed alpha_q is also recalibrated at the query level on 200 i.i.d.
queries to the calibration goals (arms.py), timed from the re-weighting of the graph, and every
comparison arm of arms.py runs on the same queries, with the constants calibrated at 5 m/s also used
unchanged (transferred arms; columns gauss_zs_* and nn_query_zs_* at eps = 0.01). Writes wind_sweep.csv and baselines_wind.csv.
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
args = ap.parse_args()
sfx = f"_{args.tag}" if args.tag else ""

G5 = C.build_graph("ghent", C.MAX_EDGE_TRAIN_M)
meta = json.load(open(C.OUT / f"train_meta{sfx}.json"))
goal_pool = sorted(set(meta["split"]["test"]) | set(meta["split"]["never"]))
nodes = list(G5.nodes)
G0 = C.reweight(G5, 0.0)
rng = random.Random(C.SEED + 7)
pairs = []
while len(pairs) < args.n:
    s, g = rng.choice(nodes), rng.choice(goal_pool)
    if s != g and nx.has_path(G0, s, g):
        pairs.append((s, g))

EPS = meta["epsilon"]
cal_goals = meta["split"]["cal"]
GH = C.make_model(out_dim=2)
GH.load_state_dict(torch.load(C.OUT / f"gat_gauss{sfx}.pt", map_location="cpu", weights_only=True))
GH.eval()
N_CAL_Q = 200
cq = json.load(open(C.OUT / f"conformal_query_meta{sfx}.json"))
TR = A.transfer_constants(cq["calibration"], meta["alpha_k"])      # Ghent, 5 m/s, used unchanged
rows, long = [], []
for vw in (0.0, 2.5, 5.0, 7.5, 10.0):
    t_q = time.perf_counter()
    G = C.reweight(G5, vw)
    NH, alpha = C.load_trained(G, C.OUT / f"gat_heuristic{sfx}.pt", C.OUT / f"train_meta{sfx}.json", v_w=vw)
    cal_q = A.iid_queries(G, sorted(g for g in cal_goals if g in G), N_CAL_Q, random.Random(f"{C.SEED}-wind-{vw}"))
    alpha_q, k_q, n_q = A.recal_query_alpha(G, NH, cal_q, EPS, vw)
    t_q = time.perf_counter() - t_q
    ratios = np.concatenate([C.kstar_ratios(G, g, NH.k_pred(g), v_w=vw) for g in cal_goals if g in G])
    alpha_w = float(min(C.conformal_lower(ratios, EPS)[0], 1.0))
    ctx = A.Ctx(G, NH, GH, v_w=vw)
    cal = A.calibrate(ctx, cal_q, node_goals=[g for g in cal_goals if g in G])
    acc = {k: [] for k in ("dijk", "lb", "nw", "nn", "nn_opt", "nw_opt", "inad", "nw_gap", "rc", "rc_opt", "rc_inad",
                           "q", "q_opt", "q_guar")}
    used = 0
    for s, g in pairs:
        if not nx.has_path(G, s, g):
            continue
        used += 1
        hs = C.hstar(G, g)
        opt = hs[s]
        _, e, _, _ = C.astar(G, s, g, C.h_zero(G, g)); acc["dijk"].append(e)
        _, e, _, _ = C.astar(G, s, g, C.h_lb(G, g, vw)); acc["lb"].append(e)
        c, e, _, _ = C.astar(G, s, g, C.h_nowind(G, g)); acc["nw"].append(e); acc["nw_opt"].append(C.exact(c / opt)); acc["nw_gap"].append(100 * (c / opt - 1))
        kp, hl = NH.k_pred(g), C.h_lb(G, g, vw)
        h = {n: max(alpha * float(kp[i]) * hl[n], hl[n]) for i, n in enumerate(G.nodes)}
        c, e, _, _ = C.astar(G, s, g, h); acc["nn"].append(e); acc["nn_opt"].append(C.exact(c / opt))
        acc["inad"].append(100 * np.mean([h[n] > hs[n] * (1 + 1e-9) + 1e-12 for n in hs]))
        hr = {n: max(alpha_w * float(kp[i]) * hl[n], hl[n]) for i, n in enumerate(G.nodes)}
        c, e, _, _ = C.astar(G, s, g, hr); acc["rc"].append(e); acc["rc_opt"].append(C.exact(c / opt))
        acc["rc_inad"].append(100 * np.mean([hr[n] > hs[n] * (1 + 1e-9) + 1e-12 for n in hs]))
        hq = {n: max(alpha_q * float(kp[i]) * hl[n], hl[n]) for i, n in enumerate(G.nodes)}
        c, e, _, _ = C.astar(G, s, g, hq); acc["q"].append(e); acc["q_opt"].append(C.exact(c / opt))
        acc["q_guar"].append(alpha_q <= ctx.goal(g)["S"][s])
        for arm, r in A.run_arms(ctx, s, g, cal, alpha_w, transfer=TR).items():
            long.append({"v_w": vw, "s": s, "g": g, "arm": arm, **r})
    rows.append({"v_w": vw, "n": used, "edges": G.number_of_edges(), "dijk_exp": np.mean(acc["dijk"]), "lb_exp": np.mean(acc["lb"]),
                 "nw_exp": np.mean(acc["nw"]), "nn_exp": np.mean(acc["nn"]), "nn_opt_pct": 100 * np.mean(acc["nn_opt"]),
                 "nw_subopt_pct": 100 * (1 - np.mean(acc["nw_opt"])), "nw_gap_max_pct": max(acc["nw_gap"]),
                 "nn_inad_node_pct": np.mean(acc["inad"]), "alpha_recal": alpha_w, "nn_recal_exp": np.mean(acc["rc"]),
                 "nn_recal_opt_pct": 100 * np.mean(acc["rc_opt"]), "nn_recal_inad_node_pct": np.mean(acc["rc_inad"]),
                 "alpha_q_recal": alpha_q, "alpha_q_k": k_q, "alpha_q_n": n_q, "recal_q_seconds": t_q,
                 "nn_q_exp": np.mean(acc["q"]), "nn_q_opt_pct": 100 * np.mean(acc["q_opt"]),
                 "nn_q_guaranteed_pct": 100 * np.mean(acc["q_guar"])})
    rows[-1].update(A.transfer_columns(long, "v_w", vw))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(C.OUT / f"wind_sweep{sfx}.csv", index=False)
pd.DataFrame(long).to_csv(C.OUT / f"baselines_wind_queries{sfx}.csv", index=False)
A.summarise(long, by=("v_w", "arm")).to_csv(C.OUT / f"baselines_wind{sfx}.csv", index=False)
