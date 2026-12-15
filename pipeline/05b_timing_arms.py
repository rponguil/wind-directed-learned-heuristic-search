"""Wall-clock cost per query of the calibrated arms against A* with h_lb and Dijkstra, on every graph.

One CPU thread for PyTorch (torch.set_num_threads(1)), so the times do not depend on the core count.
Per graph, 20 random queries; every time is the median over repetitions on this machine.
A heuristic depends only on the goal, so its cost is split in two:
  per-goal overhead   h_lb; for the learned arms also the node features, the forward pass and the
                      construction of the heuristic table (calibrated constant applied)
  per-query search    A* with reopening from the query's start
Arms: dijkstra, astar_lb, nn_query_e01 (point head, alpha_q) and gauss_conf_e01 (Gaussian head, z),
with the constants calibrated on each graph (conformal_query_meta.json for Ghent at 1.0 km,
calibration_multicity.json for the graphs of 04_multicity.py).
Amortised time per query when N queries share a goal: overhead / N + search. Break-even N against a
baseline: (overhead - overhead_base) / (search_base - search), when the arm searches faster.
Writes timing_arms.csv.
"""
import argparse
import json
import math
import platform
import random
import statistics
import time

import networkx as nx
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
ap.add_argument("--reps", type=int, default=15)
ap.add_argument("--n", type=int, default=20)
args = ap.parse_args()
sfx = f"_{args.tag}" if args.tag else ""
torch.set_num_threads(1)


def med_ms(fn, reps=args.reps):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); ts.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(ts)


cq = json.load(open(C.OUT / f"conformal_query_meta{sfx}.json"))
cm = json.load(open(C.OUT / f"calibration_multicity{sfx}.json"))
graphs = {"ghent_1.0km": (C.build_graph("ghent", C.MAX_EDGE_TRAIN_M), cq["calibration"])}
for c in ("ghent", "barcelona", "lisbon", "amsterdam", "berlin"):
    graphs[c] = (C.build_graph(c, C.MAX_EDGE_CITY_M), cm[c]["calibration"])
graphs["ghent_merged_1.0km"] = (C.merged_ghent(), cm["ghent_merged_1.0km"]["calibration"])
GH = C.make_model(out_dim=2)
GH.load_state_dict(torch.load(C.OUT / f"gat_gauss{sfx}.pt", map_location="cpu", weights_only=True))
GH.eval()

rows = []
for name, (G, cal) in graphs.items():
    NH, _ = C.load_trained(G, C.OUT / f"gat_heuristic{sfx}.pt", C.OUT / f"train_meta{sfx}.json")
    ei, ea = NH.ei, NH.ea
    nodes = list(G.nodes)
    e = cal["eps"]["e01"]
    a_q = min(e["query"]["value"], 1.0)
    z = e["gauss_z"]["value"]
    rng = random.Random(C.SEED + 9)
    pairs = []
    while len(pairs) < args.n:
        s, g = rng.choice(nodes), rng.choice(nodes)
        if s != g and nx.has_path(G, s, g):
            pairs.append((s, g))
    acc = {k: [] for k in ("hlb", "feat", "fwd_nn", "fwd_ga", "tab_nn", "tab_ga", "s_dijk", "s_lb", "s_nn", "s_ga",
                           "x_dijk", "x_lb", "x_nn", "x_ga")}
    for s, g in pairs:
        hl = C.h_lb(G, g)
        x = torch.tensor(C.node_features(G, g))
        with torch.no_grad():
            kp = NH.model(x, ei, ea).numpy()
            o = GH(x, ei, ea).numpy()
        mu, sig = o[:, 0].astype(float), np.exp(0.5 * np.clip(o[:, 1], -12.0, 5.0)).astype(float)
        acc["hlb"].append(med_ms(lambda: C.h_lb(G, g)))
        acc["feat"].append(med_ms(lambda: torch.tensor(C.node_features(G, g))))

        def fwd(model):
            with torch.no_grad():
                model(x, ei, ea)
        acc["fwd_nn"].append(med_ms(lambda: fwd(NH.model)))
        acc["fwd_ga"].append(med_ms(lambda: fwd(GH)))
        acc["tab_nn"].append(med_ms(lambda: A.hdict(nodes, hl, a_q * kp)))
        acc["tab_ga"].append(med_ms(lambda: A.hdict(nodes, hl, np.exp(mu - z * sig))))
        h0, hnn, hga = C.h_zero(G, g), A.hdict(nodes, hl, a_q * kp), A.hdict(nodes, hl, np.exp(mu - z * sig))
        for key, h in (("dijk", h0), ("lb", hl), ("nn", hnn), ("ga", hga)):
            acc[f"s_{key}"].append(med_ms(lambda h=h: C.astar(G, s, g, h)))
            acc[f"x_{key}"].append(C.astar(G, s, g, h)[1])
    m = {k: float(np.mean(v)) for k, v in acc.items()}
    over = {"dijkstra": 0.0, "astar_lb": m["hlb"],
            "nn_query_e01": m["hlb"] + m["feat"] + m["fwd_nn"] + m["tab_nn"],
            "gauss_conf_e01": m["hlb"] + m["feat"] + m["fwd_ga"] + m["tab_ga"]}
    search = {"dijkstra": m["s_dijk"], "astar_lb": m["s_lb"], "nn_query_e01": m["s_nn"], "gauss_conf_e01": m["s_ga"]}
    expn = {"dijkstra": m["x_dijk"], "astar_lb": m["x_lb"], "nn_query_e01": m["x_nn"], "gauss_conf_e01": m["x_ga"]}

    def breakeven(arm, base):
        ds = search[base] - search[arm]
        if ds <= 0:
            return math.inf
        return max((over[arm] - over[base]) / ds, 1.0)

    for arm in over:
        rec = {"graph": name, "nodes": G.number_of_nodes(), "edges": G.number_of_edges(), "arm": arm, "n_queries": len(pairs),
               "torch_threads": torch.get_num_threads(), "exp_mean": expn[arm], "overhead_ms": over[arm], "search_ms": search[arm],
               "hlb_ms": m["hlb"], "feature_ms": (m["feat"] if arm.startswith(("nn", "gauss")) else 0.0),
               "forward_ms": (m["fwd_nn"] if arm.startswith("nn") else m["fwd_ga"] if arm.startswith("gauss") else 0.0),
               "table_ms": (m["tab_nn"] if arm.startswith("nn") else m["tab_ga"] if arm.startswith("gauss") else 0.0)}
        for N in (1, 20, 100):
            rec[f"per_query_ms_N{N}"] = over[arm] / N + search[arm]
        rec["breakeven_vs_astar_lb"] = breakeven(arm, "astar_lb") if arm not in ("astar_lb", "dijkstra") else math.nan
        rec["breakeven_vs_dijkstra"] = breakeven(arm, "dijkstra") if arm != "dijkstra" else math.nan
        rows.append(rec)
    print(name, {a: (round(over[a], 2), round(search[a], 3)) for a in over}, flush=True)

T = pd.DataFrame(rows)
T["cpu"] = platform.processor() or platform.machine()
T.to_csv(C.OUT / f"timing_arms{sfx}.csv", index=False)
pd.set_option("display.width", 250)
print(T[["graph", "arm", "exp_mean", "overhead_ms", "search_ms", "per_query_ms_N1", "per_query_ms_N20", "per_query_ms_N100",
         "breakeven_vs_astar_lb", "breakeven_vs_dijkstra"]].round(3).to_string(), flush=True)
