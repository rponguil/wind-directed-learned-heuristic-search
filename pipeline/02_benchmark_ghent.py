"""Ghent benchmark (1.0 km graph, 5 m/s): six algorithms on 200 queries.

Goals are drawn only from the test and never-used goal sets of train_meta.json, starts from any
node. Neural A* is run twice on the same heuristic: with node reopening (textbook A*) and without
(the variant of the first version), and every suboptimal query is attributed to its cause.
Writes bench_ghent.csv and bench_ghent_summary.json.
Then every comparison arm of arms.py on the same 200 queries, with the constants calibrated by
01c_calibrate.py; writes baselines_ghent.csv (one row per arm) and baselines_ghent_queries.csv.
"""
import argparse
import json
import math
import random
import time

import networkx as nx
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import common as C

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="")
ap.add_argument("--n", type=int, default=200)
args = ap.parse_args()
sfx = f"_{args.tag}" if args.tag else ""

G = C.build_graph("ghent", C.MAX_EDGE_TRAIN_M)
Grev = G.reverse(copy=True)
meta = json.load(open(C.OUT / f"train_meta{sfx}.json"))
NH, alpha = C.load_trained(G, C.OUT / f"gat_heuristic{sfx}.pt", C.OUT / f"train_meta{sfx}.json")
nodes = list(G.nodes)
goal_pool = sorted(set(meta["split"]["test"]) | set(meta["split"]["never"]))

rng = random.Random(C.SEED + 99)
pairs = []
while len(pairs) < args.n:
    s, g = rng.choice(nodes), rng.choice(goal_pool)
    if s != g and nx.has_path(G, s, g):
        pairs.append((s, g))

# ----------------------------------------------------------------------------- DRL-BC baseline
xs = np.array([G.nodes[n]["x"] for n in nodes]); ys = np.array([G.nodes[n]["y"] for n in nodes])
SCALE = float(max(np.ptp(xs), np.ptp(ys)))
TMAX = max(d["time_s"] for _, _, d in G.edges(data=True))
DMAX = max(d["dist_m"] for _, _, d in G.edges(data=True))


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(5, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, state, ef):
        return self.net(torch.cat([state.unsqueeze(0).expand(ef.shape[0], -1), ef], -1)).squeeze(-1)


def state_of(cur, g):
    return torch.tensor([(G.nodes[g]["x"] - G.nodes[cur]["x"]) / SCALE, (G.nodes[g]["y"] - G.nodes[cur]["y"]) / SCALE],
                        dtype=torch.float32)


def efeat(cur, nb):
    return torch.tensor([[G[cur][v]["time_s"] / TMAX, G[cur][v]["dist_m"] / DMAX, math.cos(G[cur][v]["theta"] - C.THETA_W)]
                         for v in nb], dtype=torch.float32)


torch.manual_seed(C.SEED)
pol = Policy()
optim = torch.optim.Adam(pol.parameters(), lr=1e-3, weight_decay=1e-5)
r2 = random.Random(C.SEED + 1)
samples = []
train_goals = meta["split"]["train"]
for _ in range(300):
    s, g = r2.choice(nodes), r2.choice(train_goals)
    if s == g:
        continue
    p = nx.dijkstra_path(G, s, g, weight="time_s")
    for i, cur in enumerate(p[:-1]):
        nb = list(G[cur].keys())
        if len(nb) < 2:
            continue
        samples.append((state_of(cur, g), efeat(cur, nb), nb.index(p[i + 1])))
for ep in range(80):
    r2.shuffle(samples)
    for st, ef, t in samples:
        l = F.cross_entropy(pol(st, ef).unsqueeze(0), torch.tensor([t]))
        optim.zero_grad(); l.backward(); optim.step()
pol.eval()


def rollout(s, g, max_steps=600):
    cur, seen, cost = s, {s}, 0.0
    for step in range(max_steps):
        if cur == g:
            return cost, step, True
        nb = [v for v in G[cur] if v not in seen] or list(G[cur].keys())
        if not nb:
            return math.inf, step, False
        with torch.no_grad():
            nxt = nb[int(pol(state_of(cur, g), efeat(cur, nb)).argmax())]
        cost += G[cur][nxt]["time_s"]; seen.add(nxt); cur = nxt
    return math.inf, max_steps, False


# ----------------------------------------------------------------------------- benchmark
rows = []
for s, g in pairs:
    hs = C.hstar(G, g)
    opt = hs[s]
    r = {"s": s, "g": g, "goal_set": "test" if g in meta["split"]["test"] else "never", "opt_s": opt,
         "opt_soc": C.to_soc(opt), "straight_m": C.straight_dist(G, s, g)}
    t0 = time.perf_counter(); _, e, _, _ = C.astar(G, s, g, C.h_zero(G, g)); r["dijk_ms"] = (time.perf_counter() - t0) * 1e3; r["dijk_exp"] = e
    t0 = time.perf_counter(); c, e = C.bidir_dijkstra(G, Grev, s, g); r["bidir_ms"] = (time.perf_counter() - t0) * 1e3; r["bidir_exp"] = e; r["bidir_ratio"] = c / opt
    for name, hf in (("lb", lambda: C.h_lb(G, g)), ("nw", lambda: C.h_nowind(G, g))):
        t0 = time.perf_counter(); h = hf(); c, e, _, _ = C.astar(G, s, g, h)
        r[f"{name}_ms"] = (time.perf_counter() - t0) * 1e3; r[f"{name}_exp"] = e; r[f"{name}_ratio"] = c / opt
    tm = {}
    h = NH(g, tm)
    r["nn_feat_ms"], r["nn_fwd_ms"] = tm["feat_ms"], tm["fwd_ms"]
    for mode, ro in (("nn", True), ("nn_noreopen", False)):
        t0 = time.perf_counter(); c, e, reo, path = C.astar(G, s, g, h, reopen=ro)
        r[f"{mode}_search_ms"] = (time.perf_counter() - t0) * 1e3; r[f"{mode}_exp"] = e; r[f"{mode}_ratio"] = c / opt
        r[f"{mode}_reopened"] = reo
    r["nn_ms"] = r["nn_feat_ms"] + r["nn_fwd_ms"] + r["nn_search_ms"]
    inad = {n for n in hs if h[n] > hs[n] * (1 + 1e-9) + 1e-12}
    r["inad_nodes_pct"] = 100 * len(inad) / len(hs)
    opt_path = nx.dijkstra_path(G, s, g, weight="time_s")
    r["inad_on_opt_path"] = any(n in inad for n in opt_path)
    t0 = time.perf_counter(); c, steps, ok = rollout(s, g); r["drl_ms"] = (time.perf_counter() - t0) * 1e3
    r["drl_steps"], r["drl_ok"], r["drl_ratio"] = steps, ok, (c / opt if ok else math.nan)
    rows.append(r)
B = pd.DataFrame(rows)
B.to_csv(C.OUT / f"bench_ghent{sfx}.csv", index=False)


def summ(col_exp, col_ratio=None, col_ms=None, mask=None):
    d = B if mask is None else B[mask]
    o = {"exp_mean": d[col_exp].mean(), "exp_std": d[col_exp].std(), "speedup_vs_dijkstra": B["dijk_exp"].mean() / d[col_exp].mean()}
    if col_ms:
        o.update(ms_mean=d[col_ms].mean(), ms_std=d[col_ms].std())
    if col_ratio:
        gap = (d[col_ratio] - 1) * 100
        o.update(opt_pct=100 * d[col_ratio].apply(C.exact).mean(), gap_p95=float(np.percentile(gap, 95)), gap_max=gap.max(),
                 n_gap_over_1pct=int((gap > 1).sum()), n_gap_over_5pct=int((gap > 5).sum()))
    return o


sub = ~B["nn_noreopen_ratio"].apply(C.exact)
gap_wh = (B["nn_ratio"] - 1) * B["opt_soc"] * C.E_PACK_WH
out = {
    "n": len(B), "alpha_k": alpha, "graph": {"nodes": G.number_of_nodes(), "edges": G.number_of_edges()},
    "dijkstra": summ("dijk_exp", None, "dijk_ms"), "bidir": summ("bidir_exp", "bidir_ratio", "bidir_ms"),
    "h_lb": summ("lb_exp", "lb_ratio", "lb_ms"), "h_nowind": summ("nw_exp", "nw_ratio", "nw_ms"),
    "neural_reopen": summ("nn_exp", "nn_ratio", "nn_ms"), "neural_noreopen": summ("nn_noreopen_exp", "nn_noreopen_ratio"),
    "neural_time_ms": {"feat": B["nn_feat_ms"].mean(), "fwd": B["nn_fwd_ms"].mean(), "search": B["nn_search_ms"].mean()},
    "drl_bc": {**summ("drl_steps", "drl_ratio", "drl_ms", B["drl_ok"]), "success_pct": 100 * B["drl_ok"].mean()},
    "failure_causes_noreopen": {"suboptimal": int(sub.sum()), "with_inadmissible_node_on_opt_path": int((sub & B["inad_on_opt_path"]).sum()),
                                "inconsistency_only": int((sub & ~B["inad_on_opt_path"]).sum())},
    "inadmissible_node_pct_mean": B["inad_nodes_pct"].mean(),
    "gap_abs": {"max_Wh": gap_wh.max(), "p95_Wh": float(np.percentile(gap_wh, 95)), "max_soc_points": 100 * ((B["nn_ratio"] - 1) * B["opt_soc"]).max()},
    "route_soc": {"median_pct": 100 * B["opt_soc"].median(), "max_pct": 100 * B["opt_soc"].max()},
    "goal_sets": B["goal_set"].value_counts().to_dict(),
}
C.save_json(out, f"bench_ghent_summary{sfx}.json")
print(json.dumps(out, indent=1, default=float)[:3000])

# ----------------------------------------------------------------------------- comparison arms (arms.py)
import arms as A

cq = json.load(open(C.OUT / f"conformal_query_meta{sfx}.json"))
GH = C.make_model(out_dim=2)
GH.load_state_dict(torch.load(C.OUT / f"gat_gauss{sfx}.pt", map_location="cpu", weights_only=True))
GH.eval()
ctx = A.Ctx(G, NH, GH)
long = []
for i, (s, g) in enumerate(pairs):
    for arm, r in A.run_arms(ctx, s, g, cq["calibration"], alpha).items():
        long.append({"q": i, "s": s, "g": g, "arm": arm, **r})
    ok = bool(B.loc[i, "drl_ok"]); rr = B.loc[i, "drl_ratio"] if ok else math.nan     # failed rollouts: gaps undefined
    long.append({"q": i, "s": s, "g": g, "arm": "drl_bc", "cost": rr * B.loc[i, "opt_s"], "exp": B.loc[i, "drl_steps"], "reopen": 0,
                 "ms": B.loc[i, "drl_ms"], "guarantee": "none", "level": None, "ratio": rr, "optimal": ok and C.exact(rr),
                 "gap_pct": 100 * (rr - 1), "gap_Wh": (rr - 1) * B.loc[i, "opt_s"] * C.P_CRUISE_W / 3600})
L = pd.DataFrame(long)
L.to_csv(C.OUT / f"baselines_ghent_queries{sfx}.csv", index=False)
SB = A.summarise(long)
SB.to_csv(C.OUT / f"baselines_ghent{sfx}.csv", index=False)
pd.set_option("display.width", 250)
print(SB[["arm", "opt_pct", "gap_max_pct", "gap_max_Wh", "exp_mean", "exp_median", "reopen_mean", "ms_mean", "guarantee", "guarantee_met"]].to_string())
