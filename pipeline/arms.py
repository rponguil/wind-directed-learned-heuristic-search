"""Calibration rules and comparison arms shared by 01c, 02, 02b, 03 and 04.

Every arm is evaluated on the same queries and graph. Heuristics are built per goal from:
  hl   admissible lower bound h_lb (straight line at v_c + v_w; consistent)
  kp   k_pred of the main GAT (>= 1);   h_nn = k_pred * h_lb
  mu, sig   Gaussian head: log k* ~ N(mu, sig^2)

Calibration units
  node   k*/k_pred over every node of the calibration goals (pooled; the rule of 01_train.py)
  query  S_q = min of k*/k_pred over the optimal path of an i.i.d. query, start and goal excluded
         (common.path_min_scores); alpha <= S_q guarantees an optimal answer of A* with reopening
  goal   S_g = min of k*/k_pred over every node that reaches the goal
All three use common.conformal_lower.

Arms (name: heuristic / search; guarantee)
  dijkstra             h = 0                                        exact
  astar_lb             h_lb                                         exact
  nn_node              max(a_node * h_nn, h_lb), A* with reopening  node-level 1 - eps
  nn_query_eXX         max(a_q * h_nn, h_lb)                        query-level 1 - eps
  nn_goal_eXX          max(a_g * h_nn, h_lb)                        goal-level 1 - eps
  nolearn_eXX          max(c * h_lb, h_lb), c = conformal over min of k* on the path   query-level 1 - eps
  sahay                max(h_lb, h_nn - delta), delta = max over calibration nodes of (h_nn - h*)+
  gauss_uncal_eXX      max(h_lb, exp(mu - z sig) h_lb), z = Phi^-1(1 - eps)         none (as published)
  gauss_conf_eXX       same, z calibrated by split conformal at the query level      query-level 1 - eps
  gauss_node_eXX       same, z calibrated by split conformal over the pooled nodes of the calibration
                       goals (score -T(n), T(n) = (mu - log k*) / sig)                node-level 1 - eps
  wastar_wX            f = g + w h_lb, reopening                    cost <= w C*
  focal_wX             OPEN by g + h_lb; FOCAL = {f <= w f_min} ordered by h_nn      cost <= w C*
  lha_wX               expand by g + h_nn; stop when U <= w min_OPEN(g + h_lb); reopening   cost <= w C*
Transferred arms (run_arms(transfer=...)): the constants calibrated on another graph or wind, used
unchanged: nn_node_zs, nn_query_zs_eXX, gauss_zs_eXX (query-level z), gauss_node_zs_eXX; no guarantee.
"""
import bisect
import heapq
import math
import time

import numpy as np
import networkx as nx
from scipy.stats import norm

import common as C

EPS_LIST = (0.01, 0.05, 0.10)
W_WASTAR = (1.01, 1.05, 1.10)
W_FOCAL = (1.01, 1.05)
W_LHA = (1.01, 1.05)


def etag(eps):
    return f"e{int(round(eps * 100)):02d}"


# ----------------------------------------------------------------------------- bounded-suboptimal searches
def focal_search(G, s, g, hl, hF, w):
    """Focal search (Pearl and Kim 1982): OPEN ordered by f = g + h_lb; among OPEN nodes with
    f <= w * f_min, expand the one with the smallest hF. Node reopening on a better g.
    Returns (cost, expansions, reopenings)."""
    gs = {s: 0.0}
    fval = {s: hl[s]}
    olist = [(hl[s], s)]                      # OPEN sorted by (f, node)
    closed = set()
    exp = reopened = 0
    while olist:
        bound = w * olist[0][0]
        j = bisect.bisect_right(olist, (bound, math.inf))
        f, u = min(olist[:j], key=lambda t: (hF[t[1]], t[0], t[1]))
        del olist[bisect.bisect_left(olist, (f, u))]
        del fval[u]
        closed.add(u)
        exp += 1
        if u == g:
            return gs[u], exp, reopened
        gu = gs[u]
        for v, ed in G[u].items():
            tg = gu + ed["time_s"]
            if tg < gs.get(v, math.inf) - 1e-12:
                gs[v] = tg
                if v in fval:
                    del olist[bisect.bisect_left(olist, (fval[v], v))]
                elif v in closed:
                    closed.discard(v)
                    reopened += 1
                fval[v] = tg + hl[v]
                bisect.insort(olist, (fval[v], v))
    return math.inf, exp, reopened


def lha_star(G, s, g, hl, hnn, w):
    """LHA*-style search (Kim and An 2020): expand by g + h_nn with node reopening; the goal is an
    incumbent U, and the search stops when U <= w * min over OPEN of (g + h_lb), a lower bound on
    the optimal cost with a consistent h_lb and reopening. Returns (cost, expansions, reopenings)."""
    gs = {s: 0.0}
    open_ = {s}
    q_nn = [(hnn[s], 0.0, s)]
    q_lb = [(hl[s], 0.0, s)]
    closed = set()
    U = math.inf
    exp = reopened = 0
    while True:
        while q_lb and (q_lb[0][2] not in open_ or q_lb[0][1] != gs[q_lb[0][2]]):
            heapq.heappop(q_lb)
        lb = min(U, q_lb[0][0]) if q_lb else U
        if U <= w * lb + 1e-12 or not open_:
            return U, exp, reopened
        while q_nn[0][2] not in open_ or q_nn[0][1] != gs[q_nn[0][2]]:
            heapq.heappop(q_nn)
        _, gu, u = heapq.heappop(q_nn)
        open_.discard(u)
        closed.add(u)
        exp += 1
        for v, ed in G[u].items():
            tg = gu + ed["time_s"]
            if v == g:
                if tg < U:
                    U = tg
                    gs[g] = tg
                continue
            if tg < gs.get(v, math.inf) - 1e-12:
                gs[v] = tg
                if v in closed:
                    closed.discard(v)
                    reopened += 1
                open_.add(v)
                heapq.heappush(q_nn, (tg + hnn[v], tg, v))
                heapq.heappush(q_lb, (tg + hl[v], tg, v))


# ----------------------------------------------------------------------------- per-graph context
class Ctx:
    """Per-goal caches (h*, next hop, h_lb, model outputs, node ratios and query scores) on one graph."""

    def __init__(self, G, NH, GH=None, v_w=C.V_W):
        import torch
        self.G, self.NH, self.GH, self.v_w, self.torch = G, NH, GH, v_w, torch
        self.Grev = G.reverse(copy=True)
        self.nodes = list(G.nodes)
        self.cache = {}

    def gauss(self, g):
        x = self.torch.tensor(C.node_features(self.G, g, self.v_w))
        with self.torch.no_grad():
            o = self.GH(x, self.NH.ei, self.NH.ea).numpy()
        return o[:, 0].astype(float), np.exp(0.5 * np.clip(o[:, 1], -12.0, 5.0)).astype(float)

    def goal(self, g):
        if g in self.cache:
            return self.cache[g]
        hs, nxt = C.next_hop(self.G, g, self.Grev)
        hl = C.h_lb(self.G, g, self.v_w)
        kp = self.NH.k_pred(g)
        r = C.node_ratios(self.G, g, kp, hs, self.v_w)
        kstar = {n: (math.inf if (n == g or hl[n] <= 0) else max(hs[n] / hl[n], 1.0)) for n in hs}
        d = {"hs": hs, "nxt": nxt, "hl": hl, "kp": kp, "r": r, "kstar": kstar,
             "S": C.path_min_scores(hs, nxt, r, g), "S1": C.path_min_scores(hs, nxt, kstar, g)}
        if self.GH is not None:
            mu, sig = self.gauss(g)
            # node n is admissible under z iff mu - z sig <= log k*, i.e. z >= T(n) = (mu - log k*) / sig
            negT = {n: (math.inf if not math.isfinite(kstar[n]) else -(mu[i] - math.log(kstar[n])) / sig[i])
                    for i, n in enumerate(self.nodes) if n in hs}
            d.update(mu=mu, sig=sig, negT=negT, SnegT=C.path_min_scores(hs, nxt, negT, g))
        self.cache[g] = d
        return d


def iid_queries(G, goal_pool, n, rng):
    """n i.i.d. queries: goal uniform over goal_pool (with replacement), start uniform over the
    other nodes that reach the goal."""
    Grev = G.reverse(copy=False)
    reach = {}
    out = []
    for _ in range(n):
        g = rng.choice(goal_pool)
        if g not in reach:
            reach[g] = sorted(set(nx.single_source_shortest_path_length(Grev, g)) - {g})
        if not reach[g]:
            continue
        out.append((rng.choice(reach[g]), g))
    return out


def calibrate(ctx, queries, node_goals=None, eps_list=EPS_LIST):
    """All calibrated constants from one set of calibration queries. node_goals: goals for the
    pooled node-level rule (default: the distinct goals of the queries)."""
    goals = sorted({g for _, g in queries})
    node_goals = goals if node_goals is None else node_goals
    S = [ctx.goal(g)["S"][s] for s, g in queries]
    S1 = [ctx.goal(g)["S1"][s] for s, g in queries]
    pooled = np.concatenate([[v for v in ctx.goal(g)["r"].values() if math.isfinite(v)] for g in node_goals])
    Sg = [min(ctx.goal(g)["r"].values()) for g in goals]
    out = {"n_queries": len(queries), "n_goals": len(goals), "n_node_goals": len(node_goals),
           "n_node_ratios": int(len(pooled)), "eps": {}}
    delta = 0.0
    for g in goals:
        d = ctx.goal(g)
        for i, n in enumerate(ctx.nodes):
            if n in d["hs"] and n != g:
                delta = max(delta, float(d["kp"][i]) * d["hl"][n] - d["hs"][n])
    out["sahay_delta_s"] = delta
    if ctx.GH is not None:
        pooled_negT = np.concatenate([[v for v in ctx.goal(g)["negT"].values() if math.isfinite(v)] for g in node_goals])
    for eps in eps_list:
        e = {}
        for key, sc in (("node", pooled), ("query", S), ("goal", Sg), ("nolearn", S1)):
            a, k, n = C.conformal_lower(sc, eps)
            e[key] = {"value": a, "k": k, "n": n}
        if ctx.GH is not None:
            a, k, n = C.conformal_lower([ctx.goal(g)["SnegT"][s] for s, g in queries], eps)
            e["gauss_z"] = {"value": (-a if a is not None else None), "k": k, "n": n}
            a, k, n = C.conformal_lower(pooled_negT, eps)
            e["gauss_node_z"] = {"value": (-a if a is not None else None), "k": k, "n": n}
        e["gauss_z_uncal"] = float(norm.ppf(1 - eps))
        e["node_percentile_rule"] = float(np.percentile(pooled, eps * 100))
        out["eps"][etag(eps)] = e
    return out


def recal_query_alpha(G, NH, queries, eps, v_w=C.V_W):
    """alpha_q on a graph from i.i.d. calibration queries: one reverse Dijkstra and one forward pass
    per distinct goal. Returns (alpha capped at 1 or None, k, n)."""
    Grev = G.reverse(copy=False)
    per_goal = {}
    S = []
    for s, g in queries:
        if g not in per_goal:
            hs, nxt = C.next_hop(G, g, Grev)
            per_goal[g] = C.path_min_scores(hs, nxt, C.node_ratios(G, g, NH.k_pred(g), hs, v_w), g)
        S.append(per_goal[g][s])
    a, k, n = C.conformal_lower(S, eps)
    return (min(a, 1.0) if a is not None else None), k, n


def hdict(nodes, hl, factor):
    """max(factor_i * h_lb, h_lb) for a per-node factor array (or scalar)."""
    f = np.broadcast_to(np.asarray(factor, dtype=float), (len(nodes),))
    return {n: max(float(f[i]) * hl[n], hl[n]) for i, n in enumerate(nodes)}


def transfer_constants(cal, alpha_node, cap=1.0):
    """The constants of one calibration (calibrate() output and the node-level alpha), in the form
    run_arms(transfer=...) uses them on another graph or wind."""
    out = {"alpha_node": alpha_node, "eps": {}}
    for tag, e in cal["eps"].items():
        a = e["query"]["value"]
        out["eps"][tag] = {"query": (min(a, cap) if (a is not None and cap) else a),
                           "gauss_z": e.get("gauss_z", {}).get("value"), "gauss_node_z": e.get("gauss_node_z", {}).get("value")}
    return out


def run_arms(ctx, s, g, cal, alpha_node, cap=1.0, eps_list=EPS_LIST, with_gauss=True, transfer=None):
    """Every arm on query (s, g). cal: output of calibrate(). alpha_node: the node-level alpha
    (capped as in 01_train.py). transfer: output of transfer_constants() for another graph or wind;
    adds the transferred arms. Returns {arm: dict(cost, exp, reopen, ms, guarantee, level)}."""
    G, nodes = ctx.G, ctx.nodes
    t0 = time.perf_counter()
    kp = ctx.NH.k_pred(g)                                   # inference, timed per query
    t_inf = (time.perf_counter() - t0) * 1e3
    d = ctx.goal(g)
    hl = d["hl"]
    res = {}

    def run(name, build, search=None, extra_ms=0.0, guarantee="", level=None):
        t = time.perf_counter()
        h = build()
        if search is None:
            c, e, ro, _ = C.astar(G, s, g, h)
        else:
            c, e, ro = search(h)
        res[name] = {"cost": c, "exp": e, "reopen": ro, "ms": (time.perf_counter() - t) * 1e3 + extra_ms,
                     "guarantee": guarantee, "level": level}

    run("dijkstra", lambda: C.h_zero(G, g), guarantee="exact")
    run("astar_lb", lambda: hl, guarantee="exact")
    if alpha_node is not None:
        run("nn_node", lambda: hdict(nodes, hl, alpha_node * kp), extra_ms=t_inf, guarantee="node-level", level=1 - 0.01)
    for eps in eps_list:
        e = cal["eps"][etag(eps)]
        for key, arm in (("query", "nn_query"), ("goal", "nn_goal")):
            a = e[key]["value"]
            if a is not None:
                a = min(a, cap) if cap else a
                run(f"{arm}_{etag(eps)}", lambda a=a: hdict(nodes, hl, a * kp), extra_ms=t_inf,
                    guarantee=f"{key}-level", level=1 - eps)
        c = e["nolearn"]["value"]
        if c is not None:
            run(f"nolearn_{etag(eps)}", lambda c=c: hdict(nodes, hl, c), guarantee="query-level", level=1 - eps)
    if transfer is not None:
        if transfer["alpha_node"] is not None:
            run("nn_node_zs", lambda: hdict(nodes, hl, transfer["alpha_node"] * kp), extra_ms=t_inf,
                guarantee="none (transferred)")
        for eps in eps_list:
            a = transfer["eps"][etag(eps)]["query"]
            if a is not None:
                run(f"nn_query_zs_{etag(eps)}", lambda a=a: hdict(nodes, hl, a * kp), extra_ms=t_inf,
                    guarantee="none (transferred)")
    delta = cal["sahay_delta_s"]
    run("sahay", lambda: {n: max(hl[n], float(kp[i]) * hl[n] - delta) for i, n in enumerate(nodes)}, extra_ms=t_inf,
        guarantee="calibration max")
    if with_gauss and ctx.GH is not None:
        t0 = time.perf_counter()
        mu, sig = ctx.gauss(g)
        t_g = (time.perf_counter() - t0) * 1e3
        for eps in eps_list:
            e = cal["eps"][etag(eps)]
            for tag, z, gl in (("gauss_uncal", e["gauss_z_uncal"], "none"), ("gauss_conf", e["gauss_z"]["value"], "query-level"),
                               ("gauss_node", e["gauss_node_z"]["value"], "node-level")):
                if z is not None:
                    run(f"{tag}_{etag(eps)}", lambda z=z: hdict(nodes, hl, np.exp(mu - z * sig)), extra_ms=t_g,
                        guarantee=gl, level=(1 - eps if gl != "none" else None))
            if transfer is not None:
                tr = transfer["eps"][etag(eps)]
                for tag, z in (("gauss_zs", tr["gauss_z"]), ("gauss_node_zs", tr["gauss_node_z"])):
                    if z is not None:
                        run(f"{tag}_{etag(eps)}", lambda z=z: hdict(nodes, hl, np.exp(mu - z * sig)), extra_ms=t_g,
                            guarantee="none (transferred)")
    for w in W_WASTAR:
        run(f"wastar_w{w:.2f}", lambda w=w: {n: w * hl[n] for n in nodes}, guarantee="bounded", level=w)
    hnn = {n: float(kp[i]) * hl[n] for i, n in enumerate(nodes)}
    for w in W_FOCAL:
        run(f"focal_w{w:.2f}", lambda: hnn, search=lambda h, w=w: focal_search(G, s, g, hl, h, w), extra_ms=t_inf,
            guarantee="bounded", level=w)
    for w in W_LHA:
        run(f"lha_w{w:.2f}", lambda: hnn, search=lambda h, w=w: lha_star(G, s, g, hl, h, w), extra_ms=t_inf,
            guarantee="bounded", level=w)
    opt = d["hs"][s]
    for r in res.values():
        r["ratio"] = r["cost"] / opt
        r["optimal"] = C.exact(r["ratio"])
        r["gap_pct"] = 100 * (r["ratio"] - 1)
        r["gap_Wh"] = (r["cost"] - opt) * C.P_CRUISE_W / 3600.0
    return res


def transfer_columns(rows, key, value, eps=0.01):
    """Optimal share and mean expansions of the transferred arms (and of their recalibrated
    counterparts) on the queries of one graph or wind, from the long table."""
    out = {}
    for arm, col in ((f"gauss_zs_{etag(eps)}", "gauss_zs"), (f"nn_query_zs_{etag(eps)}", "nn_query_zs"),
                     (f"gauss_node_zs_{etag(eps)}", "gauss_node_zs"), (f"gauss_conf_{etag(eps)}", "gauss_q")):
        d = [r for r in rows if r[key] == value and r["arm"] == arm]
        if d:
            out[f"{col}_opt_pct"] = 100 * float(np.mean([r["optimal"] for r in d]))
            out[f"{col}_exp"] = float(np.mean([r["exp"] for r in d]))
    return out


def summarise(rows, by=("arm",)):
    """Per-arm metrics from a long table (one row per query and arm)."""
    import pandas as pd
    D = pd.DataFrame(rows)
    out = []
    for key, d in D.groupby(list(by), sort=False):
        key = key if isinstance(key, tuple) else (key,)
        rec = dict(zip(by, key))
        lvl = d["level"].iloc[0]
        gtype = d["guarantee"].iloc[0]
        rec.update(n=len(d), opt_pct=100 * d["optimal"].mean(), gap_mean_pct=d["gap_pct"].mean(), gap_max_pct=d["gap_pct"].max(),
                   gap_mean_Wh=d["gap_Wh"].mean(), gap_max_Wh=d["gap_Wh"].max(), exp_mean=d["exp"].mean(),
                   exp_median=d["exp"].median(), reopen_mean=d["reopen"].mean(), ms_mean=d["ms"].mean(),
                   guarantee=gtype, level=lvl)
        if gtype == "bounded":
            rec["guarantee_met"] = bool((d["ratio"] <= lvl + 1e-9).all())
        elif gtype in ("exact",):
            rec["guarantee_met"] = bool(d["optimal"].all())
        elif gtype in ("query-level", "goal-level"):
            rec["guarantee_met"] = bool(d["optimal"].mean() >= lvl)     # observed share; the guarantee is marginal
        else:
            rec["guarantee_met"] = None
        out.append(rec)
    return pd.DataFrame(out)
