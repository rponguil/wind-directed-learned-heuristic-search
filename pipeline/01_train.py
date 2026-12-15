"""Train the goal-conditioned GAT heuristic on Ghent and calibrate alpha_k.

Splits are over goal nodes of the Ghent 1.0 km graph: 400 sampled goals -> 240 train, 40 val,
60 calibration, 60 test; the remaining goals are never used in training or calibration.
The split is written to train_meta.json so every later benchmark can draw its goals from the
test and never-used sets only.

Usage: python3 01_train.py [--epochs N]   (checkpointed every 5 epochs; resumable)
"""
import argparse
import json
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import common as C

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=200)
ap.add_argument("--patience", type=int, default=25)
ap.add_argument("--tag", default="")            # non-empty for a smoke test; writes *_<tag> files
args = ap.parse_args()
sfx = f"_{args.tag}" if args.tag else ""

random.seed(C.SEED); np.random.seed(C.SEED); torch.manual_seed(C.SEED)
G = C.build_graph("ghent", C.MAX_EDGE_TRAIN_M)
nodes = list(G.nodes)
print(f"Ghent 1.0 km: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges", flush=True)

goals = random.sample(nodes, 400)
random.shuffle(goals)
split = {"train": goals[:240], "val": goals[240:280], "cal": goals[280:340], "test": goals[340:400]}
split["never"] = sorted(set(nodes) - set(goals))

ei, ea = C.edge_tensors(G)


def instance(g):
    hs = C.hstar(G, g)
    hl = C.h_lb(G, g)
    y = [max(hs[n] / hl[n], 1.0) if (n != g and hl[n] > 0) else 1.0 for n in nodes]
    return g, torch.tensor(C.node_features(G, g)), torch.tensor(y, dtype=torch.float32)


t0 = time.time()
data = {k: [instance(g) for g in split[k]] for k in ("train", "val", "cal", "test")}
print(f"labels in {time.time() - t0:.1f}s", flush=True)
allk = torch.cat([d[2] for d in data["train"]])
print(f"k* (train): min {allk.min():.3f} max {allk.max():.3f} mean {allk.mean():.3f}", flush=True)

model = C.make_model()
opt = Adam(model.parameters(), lr=3e-4, weight_decay=1e-5)
sch = CosineAnnealingLR(opt, T_max=args.epochs, eta_min=3e-4 / 20)
LAM = 20.0


def loss_fn(kp, kt):
    return F.mse_loss(kp, kt) + LAM * (torch.clamp(kp - kt, min=0) ** 2).mean()


def evaluate(split_data):
    model.eval()
    with torch.no_grad():
        return float(np.mean([loss_fn(model(x, ei, ea), y).item() for _, x, y in split_data]))


ck = C.OUT / f"train_checkpoint{sfx}.pt"
start, best, best_state, bad, hist = 1, np.inf, None, 0, []
if ck.exists():
    s = torch.load(ck, weights_only=False)
    model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); sch.load_state_dict(s["sch"])
    start, best, best_state, bad, hist = s["epoch"] + 1, s["best"], s["best_state"], s["bad"], s["hist"]
    print(f"resumed at epoch {start}", flush=True)

t_train = time.time()
stopped_at = None
for ep in range(start, args.epochs + 1):
    model.train()
    random.shuffle(data["train"])
    tl = 0.0
    for _, x, y in data["train"]:
        opt.zero_grad()
        l = loss_fn(model(x, ei, ea), y)
        l.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        tl += l.item()
    sch.step()
    if ep % 5 == 0 or ep == 1:
        vl = evaluate(data["val"])
        hist.append({"epoch": ep, "train": tl / len(data["train"]), "val": vl})
        print(f"ep {ep:3d} train {tl / len(data['train']):.5f} val {vl:.5f} [{time.time() - t_train:.0f}s]", flush=True)
        if vl < best:
            best, bad = vl, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                stopped_at = ep
    if ep % 5 == 0 or stopped_at:
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sch": sch.state_dict(), "epoch": ep,
                    "best": best, "best_state": best_state, "bad": bad, "hist": hist}, ck)
    if stopped_at:
        print(f"early stop at epoch {ep}", flush=True)
        break

model.load_state_dict(best_state)
model.eval()
torch.save(best_state, C.OUT / f"gat_heuristic{sfx}.pt")

# ---- split-conformal calibration of alpha_k on the calibration goals only (01c_calibrate.py repeats it
#      on the saved model and adds the query-level calibration)
EPS = 0.01
with torch.no_grad():
    r_cal = np.concatenate([C.kstar_ratios(G, g, model(x, ei, ea).numpy()) for g, x, _ in data["cal"]])
alpha = float(min(C.conformal_lower(r_cal, EPS)[0], 1.0))      # order statistic k = floor((n+1) eps)

# ---- inadmissible-node rate on the held-out test goals (node level and per goal)
rates = []
with torch.no_grad():
    for g, x, _ in data["test"]:
        r = C.kstar_ratios(G, g, model(x, ei, ea).numpy())
        # inadmissible when alpha * k_pred * h_lb > h*, i.e. k*/k_pred < alpha (the max with h_lb
        # never makes a node inadmissible, because h_lb <= h*)
        rates.append(float((r < alpha - 1e-12).mean()))
meta = {
    "alpha_k": alpha, "epsilon": EPS, "n_cal_goals": len(data["cal"]), "n_cal_ratios": int(len(r_cal)),
    "test_inadmissible_node_pct": 100 * float(np.mean(rates)),
    "test_inadmissible_node_pct_per_goal": [100 * r for r in rates],
    "v_c": C.V_C, "v_w": C.V_W, "wind_from_deg": C.WIND_FROM_DEG, "P_cruise_W": C.P_CRUISE_W,
    "E_pack_Wh": C.E_PACK_WH, "graph": {"nodes": G.number_of_nodes(), "edges": G.number_of_edges()},
    "split": split, "epochs_run": hist[-1]["epoch"] if hist else 0, "stopped_early_at": stopped_at,
    "best_val_loss": best, "train_seconds": time.time() - t_train, "history": hist,
    "n_params": sum(p.numel() for p in model.parameters()),
    "kstar_train": {"min": float(allk.min()), "max": float(allk.max()), "mean": float(allk.mean())},
}
C.save_json(meta, f"train_meta{sfx}.json")
print(f"alpha_k = {alpha:.4f}; test inadmissible nodes = {meta['test_inadmissible_node_pct']:.3f} %", flush=True)
