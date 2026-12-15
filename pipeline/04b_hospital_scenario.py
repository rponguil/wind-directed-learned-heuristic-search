"""Hospital scenario: query-level calibration when the goals are a city's fixed set of hospitals.

Goals: the OpenStreetMap hospitals tagged emergency=yes (data/raw/hospitals), each mapped to the
nearest station of the graph (distinct stations only). A hospital farther from every station than
the graph's maximum leg (1.0 or 1.5 km) cannot be reached in one leg from the network and is excluded
(listed in hospital_goals.csv with in_scope = False). Graphs: Ghent at 1.0 km (the training graph)
and the five cities at 1.5 km (as in 04_multicity.py). Per graph, a pool of 2000 i.i.d. queries
(goal uniform over the hospital goals, start uniform over the nodes that reach it). 200 random
partitions: 200 calibration queries and 200 test queries drawn without replacement from the pool.
Both heads, calibrated at the query level on each partition (arms.py): the point head
(alpha_q, capped at 1) and the Gaussian head (z). eps in {0.01, 0.05, 0.10}.
Per partition: guaranteed = share of test queries whose score meets the constant; realized = share
solved optimally by A* with reopening; mean expansions of the test queries (first 20 partitions),
with A* and h_lb on the same queries for reference.
Writes hospital_scenario.csv (summary), hospital_scenario_reps.csv and hospital_goals.csv.
"""
import argparse
import json
import math
import random

import numpy as np
import pandas as pd
import torch

import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import common as C
import arms as A

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="")
ap.add_argument("--pool", type=int, default=2000)
ap.add_argument("--reps", type=int, default=200)
ap.add_argument("--reps-expanded", type=int, default=20)
ap.add_argument("--ncal", type=int, default=200)
ap.add_argument("--ntest", type=int, default=200)
args = ap.parse_args()
sfx = f"_{args.tag}" if args.tag else ""
HOSP = C.ROOT / "data" / "raw" / "hospitals"


def hospital_goals(G, city, max_leg_m):
    """Emergency hospitals of the city projected as the stations are (common.load_city), and the
    nearest graph node of each."""
    _, _, d = C.load_city(city)
    els = json.load(open(HOSP / f"{city}_hospitals_raw.json"))["elements"]
    R = 6_371_000.0
    nodes = list(G.nodes)
    nx_ = np.array([G.nodes[n]["x"] for n in nodes]); ny_ = np.array([G.nodes[n]["y"] for n in nodes])
    out = []
    for e in els:
        tags = e.get("tags", {})
        c = e.get("center", e)
        if tags.get("emergency") != "yes" or "lat" not in c:
            continue
        x = R * math.radians(c["lon"] - d["center_lon"]) * math.cos(math.radians(d["center_lat"]))
        y = R * math.radians(c["lat"] - d["center_lat"])
        dist = np.hypot(nx_ - x, ny_ - y)
        i = int(np.argmin(dist))
        out.append({"city": city, "osm_id": e.get("id"), "name": tags.get("name", ""), "node": nodes[i],
                    "dist_to_node_m": float(dist[i]), "in_scope": bool(dist[i] <= max_leg_m)})
    return out


graphs = {"ghent_1.0km": ("ghent", C.build_graph("ghent", C.MAX_EDGE_TRAIN_M), C.MAX_EDGE_TRAIN_M)}
for c in ("ghent", "barcelona", "lisbon", "amsterdam", "berlin"):
    graphs[f"{c}_1.5km"] = (c, C.build_graph(c, C.MAX_EDGE_CITY_M), C.MAX_EDGE_CITY_M)
GH = C.make_model(out_dim=2)
GH.load_state_dict(torch.load(C.OUT / f"gat_gauss{sfx}.pt", map_location="cpu", weights_only=True))
GH.eval()

rows, hosp_rows = [], []
for name, (city, G, max_leg) in graphs.items():
    NH, _ = C.load_trained(G, C.OUT / f"gat_heuristic{sfx}.pt", C.OUT / f"train_meta{sfx}.json")
    ctx = A.Ctx(G, NH, GH)
    nodes = ctx.nodes
    H = hospital_goals(G, city, max_leg)
    for h in H:
        hosp_rows.append({"graph": name, **h})
    H = [h for h in H if h["in_scope"]]
    goals = sorted({h["node"] for h in H})
    Q = A.iid_queries(G, goals, args.pool, random.Random(f"{C.SEED}-hosp-{name}"))
    score = {"nn": np.array([ctx.goal(g)["S"][s] for s, g in Q]), "gauss": np.array([ctx.goal(g)["SnegT"][s] for s, g in Q])}
    cache = {}

    def solve(head, q, a):
        key = (head, q, a)
        if key not in cache:
            s, g = Q[q]
            d = ctx.goal(g)
            if head == "lb":
                h = d["hl"]
            elif head == "nn":
                h = A.hdict(nodes, d["hl"], a * d["kp"])
            else:
                h = A.hdict(nodes, d["hl"], np.exp(d["mu"] + a * d["sig"]))
            c, e, _, _ = C.astar(G, s, g, h)
            cache[key] = (C.exact(c / d["hs"][s]), e)
        return cache[key]

    for rep in range(args.reps):
        rng = np.random.default_rng([C.SEED, 8, rep])
        perm = rng.permutation(len(Q))
        cal_idx, test_idx = perm[:args.ncal], perm[args.ncal:args.ncal + args.ntest]
        want = rep < args.reps_expanded
        lb_exp = float(np.mean([solve("lb", int(q), None)[1] for q in test_idx])) if want else math.nan
        for eps in A.EPS_LIST:
            for head in ("nn", "gauss"):
                a, k, n = C.conformal_lower(score[head][cal_idx], eps)
                if a is None:
                    continue
                if head == "nn":
                    a = min(a, 1.0)
                guar = a <= score[head][test_idx]
                real, exp = np.ones(len(test_idx), dtype=bool), []
                for j, q in enumerate(test_idx):
                    if want or not guar[j]:
                        o, e = solve(head, int(q), a)
                        real[j] = o
                        if want:
                            exp.append(e)
                assert real[guar].all(), f"guarantee violated: {name} {eps} {head}"
                rows.append({"graph": name, "eps": eps, "head": head, "rep": rep, "k": k, "constant": (-a if head == "gauss" else a),
                             "guaranteed": float(guar.mean()), "realized": float(real.mean()),
                             "exp_mean": (float(np.mean(exp)) if want else math.nan), "lb_exp_mean": lb_exp})
    print(f"{name}: {len(H)} emergency hospitals in scope -> {len(goals)} goal stations, pool {len(Q)}", flush=True)

R = pd.DataFrame(rows)
R.to_csv(C.OUT / f"hospital_scenario_reps{sfx}.csv", index=False)
pd.DataFrame(hosp_rows).to_csv(C.OUT / f"hospital_goals{sfx}.csv", index=False)
summ = []
for key, d in R.groupby(["graph", "eps", "head"], sort=False):
    rec = dict(zip(["graph", "eps", "head"], key))
    hall = [h for h in hosp_rows if h["graph"] == key[0]]
    hg = [h for h in hall if h["in_scope"]]
    rec.update(n_hospitals_all=len(hall), n_hospitals=len(hg), n_goal_nodes=len({h["node"] for h in hg}),
               max_dist_to_node_m=max(h["dist_to_node_m"] for h in hg),
               reps=len(d), k=int(d["k"].iloc[0]), target=1 - key[1], constant_mean=d["constant"].mean(),
               exp_mean=d["exp_mean"].mean(), lb_exp_mean=d["lb_exp_mean"].mean())
    for m in ("guaranteed", "realized"):
        rec.update({f"{m}_mean": d[m].mean(), f"{m}_p5": d[m].quantile(0.05),
                    f"{m}_below_target_pct": 100 * float((d[m] < 1 - key[1]).mean())})
    summ.append(rec)
S = pd.DataFrame(summ)
S.to_csv(C.OUT / f"hospital_scenario{sfx}.csv", index=False)
pd.set_option("display.width", 250)
print(S.to_string(), flush=True)
