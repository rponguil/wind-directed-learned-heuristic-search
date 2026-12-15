"""Where the per-query time goes, amortisation over queries to one goal, and city-scale timing.

Times (ms) are medians over repetitions on this machine; record the CPU in the output. The
break-even N is computed, not read off a grid: N* = (feature + forward) / (Dijkstra - search).
Writes timing.json.
"""
import argparse
import json
import platform
import random
import statistics
import time

import networkx as nx
import numpy as np

import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import common as C

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="")
ap.add_argument("--reps", type=int, default=30)
args = ap.parse_args()
sfx = f"_{args.tag}" if args.tag else ""


def med_ms(fn, reps):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); ts.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(ts)


out = {"machine": {"cpu": platform.processor() or platform.machine(), "python": platform.python_version()}}
for name, G in (("ghent_1.0km", C.build_graph("ghent", C.MAX_EDGE_TRAIN_M)),
                ("amsterdam_1.5km", C.build_graph("amsterdam", C.MAX_EDGE_CITY_M)),
                ("berlin_1.5km", C.build_graph("berlin", C.MAX_EDGE_CITY_M))):
    NH, _ = C.load_trained(G, C.OUT / f"gat_heuristic{sfx}.pt", C.OUT / f"train_meta{sfx}.json")
    nodes = list(G.nodes)
    rng = random.Random(C.SEED + 5)
    pairs = []
    while len(pairs) < 20:
        s, g = rng.choice(nodes), rng.choice(nodes)
        if s != g and nx.has_path(G, s, g):
            pairs.append((s, g))
    feat, fwd, search, dijk, tensors = [], [], [], [], []
    for s, g in pairs:
        tm = {}
        reps = max(3, args.reps // 3)
        ff = []; fw = []
        for _ in range(reps):
            NH(g, tm); ff.append(tm["feat_ms"]); fw.append(tm["fwd_ms"])
        feat.append(statistics.median(ff)); fwd.append(statistics.median(fw))
        h = NH(g)
        search.append(med_ms(lambda: C.astar(G, s, g, h), reps))
        dijk.append(med_ms(lambda: C.astar(G, s, g, C.h_zero(G, g)), reps))
    tensors_ms = med_ms(lambda: C.edge_tensors(G), 5)
    f, w, se, d = map(float, (np.mean(feat), np.mean(fwd), np.mean(search), np.mean(dijk)))
    rec = {"nodes": G.number_of_nodes(), "edges": G.number_of_edges(), "feature_ms": f, "forward_ms": w, "search_ms": se,
           "dijkstra_ms": d, "edge_tensor_build_ms_cached_once": tensors_ms,
           "break_even_N": ((f + w) / (d - se)) if d > se else None,
           "amortised": {N: (f + w) / N + se for N in (1, 2, 5, 10, 20, 50, 100, 200, 500)}}
    out[name] = rec
    print(name, {k: v for k, v in rec.items() if k != "amortised"}, flush=True)
C.save_json(out, f"timing{sfx}.json")
