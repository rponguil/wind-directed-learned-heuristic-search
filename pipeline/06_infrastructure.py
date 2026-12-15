"""Graph statistics per city, station-hopping route versus direct flight, and what drives k*.

* Table of the 1.5 km graphs: raw stations, nodes in the component, directed edges, mean out-degree,
  mean nearest-neighbour distance, stations per km^2 of the extraction disc (pi r^2, r from the
  station file), mean edge flight time and SOC.
* For 300 random pairs per city: SOC of the time-optimal station route and of a straight flight
  (wind triangle), the share within the usable 75 % of charge for each, and route/direct.
* Ghent 1.0 km: k* = h*/h_lb split into a wind part (straight flight / h_lb, at most
  (v_c+v_w)/(v_c-v_w)) and a graph part (h* / straight flight).
Writes infrastructure.csv, routes_vs_direct.csv and kstar_decomposition.json.
"""
import json
import math
import random

import networkx as nx
import numpy as np
import pandas as pd

import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import argparse
import common as C

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="")             # non-empty for a smoke test; writes *_<tag> files
args = ap.parse_args()
sfx = f"_{args.tag}" if args.tag else ""

rows, rv = [], []
for city in ("ghent", "amsterdam", "barcelona", "berlin", "lisbon"):
    x, y, d = C.load_city(city)
    G = C.build_graph(city, C.MAX_EDGE_CITY_M)
    disc_km2 = math.pi * (d["radius_m"] / 1000.0) ** 2
    nn = [min(G[n][v]["dist_m"] for v in G.successors(n)) for n in G.nodes if G.out_degree(n)]
    t = [e["time_s"] for _, _, e in G.edges(data=True)]
    rows.append({"city": city, "stations_raw": len(x), "nodes_lcc": G.number_of_nodes(), "lcc_pct": 100 * G.number_of_nodes() / len(x),
                 "edges": G.number_of_edges(), "mean_out_degree": G.number_of_edges() / G.number_of_nodes(),
                 "extraction_radius_km": d["radius_m"] / 1000.0, "stations_per_km2_disc": len(x) / disc_km2,
                 "mean_nn_m": float(np.mean(nn)), "mean_edge_time_s": float(np.mean(t)), "mean_edge_soc_pct": 100 * C.to_soc(float(np.mean(t)))})
    rng = random.Random(f"routes-{city}")
    nodes = list(G.nodes)
    k = 0
    while k < 300:
        s, g = rng.choice(nodes), rng.choice(nodes)
        if s == g or not nx.has_path(G, s, g):
            continue
        k += 1
        route = nx.dijkstra_path_length(G, s, g, weight="time_s")
        dx, dy = G.nodes[g]["x"] - G.nodes[s]["x"], G.nodes[g]["y"] - G.nodes[s]["y"]
        vg = C.ground_speed(math.atan2(dy, dx))
        direct = math.hypot(dx, dy) / vg if vg else math.inf
        rv.append({"city": city, "route_soc": C.to_soc(route), "direct_soc": C.to_soc(direct), "route_over_direct": route / direct})
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(C.OUT / f"infrastructure{sfx}.csv", index=False)
R = pd.DataFrame(rv)
R.to_csv(C.OUT / f"routes_vs_direct{sfx}.csv", index=False)
print(R.groupby("city").agg(route_soc_mean=("route_soc", "mean"), route_feasible=("route_soc", lambda s: 100 * (s <= C.SOC_USABLE).mean()),
                            direct_feasible=("direct_soc", lambda s: 100 * (s <= C.SOC_USABLE).mean()),
                            ratio_median=("route_over_direct", "median")).round(3))

G = C.build_graph("ghent", C.MAX_EDGE_TRAIN_M)
Gr = G.reverse(copy=False)
k_all, wind, detour = [], [], []
for g in G.nodes:
    hs = nx.single_source_dijkstra_path_length(Gr, g, weight="time_s")
    for n, h in hs.items():
        if n == g:
            continue
        dist = C.straight_dist(G, n, g)
        hl = dist / (C.V_C + C.V_W)
        dx, dy = G.nodes[g]["x"] - G.nodes[n]["x"], G.nodes[g]["y"] - G.nodes[n]["y"]
        direct = dist / C.ground_speed(math.atan2(dy, dx))
        k_all.append(h / hl); wind.append(direct / hl); detour.append(h / direct)
k_all, wind, detour = map(np.array, (k_all, wind, detour))
wmax = (C.V_C + C.V_W) / (C.V_C - C.V_W)
i = int(k_all.argmax())
C.save_json({"k_min": k_all.min(), "k_max": k_all.max(), "k_mean": k_all.mean(), "wind_part_bound": wmax,
             "share_k_above_wind_bound_pct": 100 * float((k_all > wmax).mean()),
             "at_max": {"wind_part": wind[i], "graph_part": detour[i]},
             "graph_part": {"median": float(np.median(detour)), "p99": float(np.percentile(detour, 99)), "max": detour.max()},
             "wind_part_mean": wind.mean(), "graph_part_mean": detour.mean()}, f"kstar_decomposition{sfx}.json")
print(json.load(open(C.OUT / f"kstar_decomposition{sfx}.json")))
