"""Goal-level calibration for new goals, with both heads, against the number of calibration goals (Ghent, 1.0 km, 5 m/s).

A goal is covered when the heuristic is admissible at every node that reaches it; then every query
to that goal is solved optimally. Goal scores:
  point head     S_g = min over the nodes of k*/k_pred              (heuristic max(a k_pred h_lb, h_lb))
  Gaussian head  S_g = min over the nodes of -(mu - log k*) / sig   (heuristic max(exp(mu - z sig) h_lb, h_lb), z = -a)
The constant is the split-conformal order statistic of the calibration goals' scores
(common.conformal_lower), so a new goal exchangeable with them is covered with probability >= 1 - eps.

Goal pool: every goal of the Ghent graph not used to fit the network weights (validation,
calibration, test and never-used goals of the split). Per partition (200): n_goals calibration goals
drawn at random, all the other pool goals are test goals (disjoint by construction).
n_goals in {20, 40, 60, 100, 200}; eps in {0.05, 0.10}, and 0.01 where n_goals >= 99.
Per partition: guaranteed = share of test goals covered; realized = share of test queries (10 fixed
starts per goal) that A* with reopening solves optimally. Mean expansions on the first 20 partitions.
Writes conformal_goal_sweep.csv (summary) and conformal_goal_sweep_reps.csv.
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
ap.add_argument("--reps", type=int, default=200)
ap.add_argument("--reps-expanded", type=int, default=20)
ap.add_argument("--starts", type=int, default=10)
ap.add_argument("--ngoals", default="20,40,60,100,200")
args = ap.parse_args()
sfx = f"_{args.tag}" if args.tag else ""
NGOALS = [int(x) for x in args.ngoals.split(",")]

G = C.build_graph("ghent", C.MAX_EDGE_TRAIN_M)
meta = json.load(open(C.OUT / f"train_meta{sfx}.json"))
split = meta["split"]
NH, _ = C.load_trained(G, C.OUT / f"gat_heuristic{sfx}.pt", C.OUT / f"train_meta{sfx}.json")
GH = C.make_model(out_dim=2)
GH.load_state_dict(torch.load(C.OUT / f"gat_gauss{sfx}.pt", map_location="cpu", weights_only=True))
GH.eval()
ctx = A.Ctx(G, NH, GH)
nodes = ctx.nodes

pool = sorted(set(split["val"]) | set(split["cal"]) | set(split["test"]) | set(split["never"]))
assert not set(pool) & set(split["train"])
rs = random.Random(C.SEED + 700)
starts, Sg = {}, {"nn": {}, "gauss": {}}
for g in pool:
    d = ctx.goal(g)
    cand = sorted(n for n in d["hs"] if n != g)
    starts[g] = rs.sample(cand, min(args.starts, len(cand)))
    Sg["nn"][g] = float(min(d["r"].values()))
    Sg["gauss"][g] = float(min(d["negT"].values()))
print(f"goal pool: {len(pool)} goals, {sum(len(v) for v in starts.values())} test queries", flush=True)

cache = {}


def solve(head, g, a):
    """(optimal share, mean expansions) of the fixed starts of goal g at constant a."""
    key = (head, g, a)
    if key not in cache:
        d = ctx.goal(g)
        h = A.hdict(nodes, d["hl"], a * d["kp"]) if head == "nn" else A.hdict(nodes, d["hl"], np.exp(d["mu"] + a * d["sig"]))
        opt, exp = [], []
        for s in starts[g]:
            c, e, _, _ = C.astar(G, s, g, h)
            opt.append(C.exact(c / d["hs"][s])); exp.append(e)
        cache[key] = (float(np.mean(opt)), float(np.mean(exp)))
    return cache[key]


rows = []
for ng in NGOALS:
    if ng >= len(pool):
        raise SystemExit(f"n_goals = {ng} leaves no test goal in a pool of {len(pool)}")
    eps_list = [e for e in A.EPS_LIST if math.floor((ng + 1) * e + 1e-12) >= 1]
    for rep in range(args.reps):
        rng = np.random.default_rng([C.SEED, 7, ng, rep])
        perm = rng.permutation(pool)
        cal, test = perm[:ng].tolist(), perm[ng:].tolist()
        for eps in eps_list:
            for head in ("nn", "gauss"):
                a, k, n = C.conformal_lower([Sg[head][g] for g in cal], eps)
                if head == "nn":
                    a = min(a, 1.0)                     # neural alpha capped at 1, as in 01
                cov = np.array([a <= Sg[head][g] for g in test])
                want = rep < args.reps_expanded
                real, exp = [], []
                for j, g in enumerate(test):
                    if cov[j] and not want:
                        real.append(1.0)
                        continue
                    o, e = solve(head, g, a)
                    assert o == 1.0 or not cov[j], "covered goal with a non-optimal query"
                    real.append(o); exp.append(e)
                rows.append({"n_goals": ng, "eps": eps, "head": head, "rep": rep, "k": k, "n_test_goals": len(test),
                             "constant": (-a if head == "gauss" else a), "guaranteed": float(cov.mean()),
                             "realized": float(np.mean(real)), "exp_mean": (float(np.mean(exp)) if want else math.nan)})
        if len(cache) > 2_000_000:
            cache.clear()
    print(f"n_goals={ng} done, cache {len(cache)}", flush=True)

R = pd.DataFrame(rows)
R.to_csv(C.OUT / f"conformal_goal_sweep_reps{sfx}.csv", index=False)
summ = []
for key, d in R.groupby(["n_goals", "eps", "head"], sort=False):
    rec = dict(zip(["n_goals", "eps", "head"], key))
    rec.update(reps=len(d), n_test_goals=int(d["n_test_goals"].iloc[0]), k=int(d["k"].iloc[0]), target=1 - key[1],
               constant_mean=d["constant"].mean(), constant_p5=d["constant"].quantile(0.05), constant_p95=d["constant"].quantile(0.95),
               exp_mean=d["exp_mean"].mean())
    for m in ("guaranteed", "realized"):
        rec.update({f"{m}_mean": d[m].mean(), f"{m}_p5": d[m].quantile(0.05),
                    f"{m}_below_target_pct": 100 * float((d[m] < 1 - key[1]).mean())})
    summ.append(rec)
S = pd.DataFrame(summ)
S.to_csv(C.OUT / f"conformal_goal_sweep{sfx}.csv", index=False)
pd.set_option("display.width", 250)
print(S.to_string(), flush=True)
