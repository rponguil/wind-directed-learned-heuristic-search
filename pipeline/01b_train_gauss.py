"""Gaussian-head baseline (quantile of a Gaussian predictive distribution, Marom and Rosman 2020).

Same GAT layers as the main model, but the head outputs (mu, log sigma^2) of log k* and is trained
with the Gaussian negative log-likelihood. Same goal split (read from train_meta.json), seed,
optimiser, learning-rate schedule and early stopping as 01_train.py. The heuristic built from it
is h = max(h_lb, exp(mu - z * sigma) * h_lb), z = Phi^-1(1 - eps); see arms.py.

Usage: python3 01b_train_gauss.py [--epochs N]   (checkpointed every 5 epochs; resumable)
Writes gat_gauss.pt and gauss_meta.json.
"""
import argparse
import json
import random
import time

import numpy as np
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import common as C

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=200)
ap.add_argument("--patience", type=int, default=25)
ap.add_argument("--tag", default="")
args = ap.parse_args()
sfx = f"_{args.tag}" if args.tag else ""

random.seed(C.SEED); np.random.seed(C.SEED); torch.manual_seed(C.SEED)
G = C.build_graph("ghent", C.MAX_EDGE_TRAIN_M)
nodes = list(G.nodes)
split = json.load(open(C.OUT / f"train_meta{sfx}.json"))["split"]
held_out = set(split["cal"]) | set(split["test"]) | set(split["never"])
assert not held_out & set(split["train"]) and not held_out & set(split["val"]), "held-out goal in training"
ei, ea = C.edge_tensors(G)


def instance(g):
    hs = C.hstar(G, g)
    hl = C.h_lb(G, g)
    y = [max(hs[n] / hl[n], 1.0) if (n != g and hl[n] > 0) else 1.0 for n in nodes]
    return g, torch.tensor(C.node_features(G, g)), torch.log(torch.tensor(y, dtype=torch.float32))


t0 = time.time()
data = {k: [instance(g) for g in split[k]] for k in ("train", "val")}
print(f"labels in {time.time() - t0:.1f}s", flush=True)

model = C.make_model(out_dim=2)
opt = Adam(model.parameters(), lr=3e-4, weight_decay=1e-5)
sch = CosineAnnealingLR(opt, T_max=args.epochs, eta_min=3e-4 / 20)


def loss_fn(out, y):
    mu, lv = out[:, 0], out[:, 1].clamp(-12.0, 5.0)
    return (0.5 * (lv + (y - mu) ** 2 * torch.exp(-lv))).mean()


def evaluate(split_data):
    model.eval()
    with torch.no_grad():
        return float(np.mean([loss_fn(model(x, ei, ea), y).item() for _, x, y in split_data]))


ck = C.OUT / f"gauss_checkpoint{sfx}.pt"
start, best, best_state, bad, hist = 1, np.inf, None, 0, []
if ck.exists():
    s = torch.load(ck, weights_only=False)
    model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); sch.load_state_dict(s["sch"])
    start, best, best_state, bad, hist = s["epoch"] + 1, s["best"], s["best_state"], s["bad"], s["hist"]
    random.setstate(s["py_rng"])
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
                    "best": best, "best_state": best_state, "bad": bad, "hist": hist,
                    "py_rng": random.getstate()}, ck)
    if stopped_at:
        print(f"early stop at epoch {ep}", flush=True)
        break

torch.save(best_state, C.OUT / f"gat_gauss{sfx}.pt")
meta = {"epochs_run": hist[-1]["epoch"] if hist else 0, "stopped_early_at": stopped_at, "best_val_nll": best,
        "train_seconds": time.time() - t_train, "history": hist, "seed": C.SEED,
        "n_params": sum(p.numel() for p in model.parameters()), "target": "log k*", "loss": "Gaussian NLL",
        "log_var_clamp": [-12.0, 5.0]}
C.save_json(meta, f"gauss_meta{sfx}.json")
print("TRAINING_DONE", flush=True)
