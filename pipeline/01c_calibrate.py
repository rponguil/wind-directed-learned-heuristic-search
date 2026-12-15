"""Split-conformal calibration on Ghent, from the trained models of 01_train.py and 01b_train_gauss.py.

1. Node level (the rule of the first version): k*/k_pred over every node of the 60 calibration
   goals, pooled; alpha_k = min(r_(k), 1), k = floor((n+1) eps), eps = 0.01. The value obtained with
   the earlier interpolated percentile is kept as alpha_k_percentile. Updates train_meta.json.
2. Query level: 500 i.i.d. calibration queries (goal uniform over the calibration goals, with
   replacement; start uniform over the nodes that reach it). alpha_q = order statistic of
   S_q = min over the optimal path (start and goal excluded) of k*/k_pred, for eps = 0.01, 0.05, 0.10.
   Also the goal-level, no-learning, Gaussian-head and additive-shift (Sahay) constants (arms.py).
Writes conformal_query_meta.json.
"""
import argparse
import json
import random

import numpy as np
import torch

import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import common as C
import arms as A

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="")
ap.add_argument("--n-cal", type=int, default=500)
args = ap.parse_args()
sfx = f"_{args.tag}" if args.tag else ""
EPS = 0.01
CAL_SEED = C.SEED + 500

G = C.build_graph("ghent", C.MAX_EDGE_TRAIN_M)
meta_path = C.OUT / f"train_meta{sfx}.json"
meta = json.load(open(meta_path))
split = meta["split"]
held_out = set(split["cal"]) | set(split["test"]) | set(split["never"])
assert not held_out & (set(split["train"]) | set(split["val"])), "a held-out goal was used in training"
assert not set(split["cal"]) & (set(split["test"]) | set(split["never"])), "calibration and test goals overlap"

NH, _ = C.load_trained(G, C.OUT / f"gat_heuristic{sfx}.pt", meta_path)
GH = C.make_model(out_dim=2)
GH.load_state_dict(torch.load(C.OUT / f"gat_gauss{sfx}.pt", map_location="cpu", weights_only=True))
GH.eval()

# ---- 1. node level, corrected quantile
r_cal = np.concatenate([C.kstar_ratios(G, g, NH.k_pred(g)) for g in split["cal"]])
a_conf, k, n = C.conformal_lower(r_cal, EPS)
alpha = float(min(a_conf, 1.0))
alpha_pct = float(min(np.percentile(r_cal, EPS * 100), 1.0))
if "alpha_k_percentile" not in meta:                     # keep the first-version values once
    meta["alpha_k_percentile"] = meta["alpha_k"]
    meta["test_inadmissible_node_pct_percentile"] = meta["test_inadmissible_node_pct"]
assert abs(meta["alpha_k_percentile"] - alpha_pct) < 1e-12, "the stored model no longer reproduces the first calibration"
rates = []
for g in split["test"]:
    r = C.kstar_ratios(G, g, NH.k_pred(g))
    rates.append(float((r < alpha - 1e-12).mean()))
meta.update({"alpha_k": alpha, "alpha_k_uncapped": a_conf, "alpha_k_rule": "order statistic k = floor((n+1) eps)",
             "alpha_k_order_k": k, "n_cal_ratios": n, "epsilon": EPS,
             "test_inadmissible_node_pct": 100 * float(np.mean(rates)),
             "test_inadmissible_node_pct_per_goal": [100 * x for x in rates]})
C.save_json(meta, f"train_meta{sfx}.json")
print(f"node level: alpha_k {alpha:.6f} (k = {k} of n = {n}); percentile rule {alpha_pct:.6f}", flush=True)

# ---- 2. query level and the other calibrated arms
ctx = A.Ctx(G, NH, GH)
queries = A.iid_queries(G, sorted(split["cal"]), args.n_cal, random.Random(CAL_SEED))
cal = A.calibrate(ctx, queries, node_goals=split["cal"])
S = np.array([ctx.goal(g)["S"][s] for s, g in queries])
out = {"graph": "ghent_1.0km", "v_w": C.V_W, "cal_seed": CAL_SEED, "goal_pool": "split.cal", "queries": queries,
       "S_q_inf_share": float(np.mean(~np.isfinite(S))), "S_q_quantiles": {q: float(np.quantile(S[np.isfinite(S)], q)) for q in (0.01, 0.05, 0.1, 0.5)},
       "alpha_node_eps01": alpha, "calibration": cal}
C.save_json(out, f"conformal_query_meta{sfx}.json")
for t, e in cal["eps"].items():
    print(t, {k2: (v["value"] if isinstance(v, dict) else v) for k2, v in e.items()}, flush=True)
print("sahay delta (s):", cal["sahay_delta_s"], flush=True)
