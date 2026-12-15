"""Shared model of the wind-directed routing graph, heuristics, search and the GAT heuristic.

Conventions
-----------
* Planar coordinates: equirectangular projection around each city's centre, metres; x east, y north.
* Bearings inside the code are mathematical angles (radians, from east, counter-clockwise).
* Wind is given meteorologically (the compass direction it blows FROM, degrees) and converted
  once, in WIND_TO_MATH, to the mathematical angle it blows TOWARDS.
* Edge weight is flight time in seconds.  With constant cruise power P, the state-of-charge cost
  of a leg is time * P / (3600 * E_pack), a constant factor, so every search result (paths,
  expansions, optimality, k*, alpha_k) is independent of P and of the battery energy; only the
  conversion to SOC uses them (to_soc()).
"""
import heapq
import json
import math
import os
from pathlib import Path

import numpy as np
import networkx as nx

ROOT = Path(__file__).resolve().parent.parent          # repository root
RAW = ROOT / "data" / "raw" / "charging_stations"
OUT = ROOT / "data" / "processed" / "routing"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42

# ----------------------------------------------------------------------------- platform
# Cruise airspeed and power of the DJI M300 RTK as used across the companion studies:
# 11 m/s (same as the T-ITS companion) and the median electrical power of the 10-12 m/s
# telemetry bin identified in the battery study; pack energy from the same study's parameter file.
V_C = 11.0                                              # m/s, cruise airspeed
_ESC_PATH = ROOT / "data" / "processed" / "battery" / "esc_params.json"
ESC_SHA256_EXPECTED = "8942841dad4ff86047be86ed6213f2bf1d2de3d4384fdc2acd712928266e97f6"   # companion battery study
import hashlib as _hashlib
ESC_SHA256 = _hashlib.sha256(_ESC_PATH.read_bytes()).hexdigest()
if ESC_SHA256 != ESC_SHA256_EXPECTED and not os.environ.get("ALLOW_OTHER_ESC"):
    raise SystemExit(f"esc_params.json is not the companion battery study's file (sha256 {ESC_SHA256[:8]}, expected "
                     f"{ESC_SHA256_EXPECTED[:8]}). Copy it from the ECM repository, or set ALLOW_OTHER_ESC=1.")
_ESC = json.load(open(_ESC_PATH))
P_CRUISE_W = float(_ESC["multirotor"]["P_cruise_used_W"])
E_PACK_WH = float(_ESC["pack_12S_2packs"]["Q_Ah"] * _ESC["pack_12S_2packs"]["V_nom_V"])
SOC_USABLE = 0.75                                       # 90 % start, 15 % reserve

# ----------------------------------------------------------------------------- wind
V_W = 5.0                                               # m/s, training wind speed
WIND_FROM_DEG = 210.0                                   # meteorological: wind from SSW


def wind_to_math(from_deg):
    """Mathematical angle (rad) of the direction the wind blows towards."""
    to_compass = (from_deg + 180.0) % 360.0
    return math.radians(90.0 - to_compass)


THETA_W = wind_to_math(WIND_FROM_DEG)                   # = 60 deg mathematical

MAX_EDGE_TRAIN_M = 1000.0
MAX_EDGE_CITY_M = 1500.0
T_REF = MAX_EDGE_TRAIN_M / V_C                          # feature scale (s)


def ground_speed(theta, v_w=V_W, theta_w=THETA_W, v_c=V_C):
    """Wind triangle: speed over ground along a track of bearing theta.

    The aircraft holds the track by crabbing into the cross-wind, which costs part of its
    airspeed: v_g = sqrt(v_c^2 - (v_w sin phi)^2) + v_w cos phi, phi = theta - theta_w.
    Returns None when the track cannot be held or flown forward (|v_w sin phi| >= v_c or v_g <= 0).
    """
    phi = theta - theta_w
    cross = v_w * math.sin(phi)
    if abs(cross) >= v_c:
        return None
    vg = math.sqrt(v_c * v_c - cross * cross) + v_w * math.cos(phi)
    return vg if vg > 1e-9 else None


def to_soc(time_s):
    return time_s * P_CRUISE_W / (3600.0 * E_PACK_WH)


# ----------------------------------------------------------------------------- graphs
def load_city(city):
    d = json.load(open(RAW / f"{city}_stations.json"))
    lats = np.array([s["lat"] for s in d["stations"]])
    lons = np.array([s["lon"] for s in d["stations"]])
    R = 6_371_000.0
    x = R * np.radians(lons - d["center_lon"]) * math.cos(math.radians(d["center_lat"]))
    y = R * np.radians(lats - d["center_lat"])
    return x, y, d


def build_graph(city, max_edge_m, v_w=V_W, theta_w=THETA_W, xy=None):
    """Directed proximity graph over stations, largest weakly connected component.

    Edge attributes: dist_m, theta (rad), time_s (wind-triangle flight time).
    A leg the drone cannot fly against the wind gets no edge.
    """
    if xy is None:
        x, y, _ = load_city(city)
    else:
        x, y = xy
    G = nx.DiGraph()
    n = len(x)
    for i in range(n):
        G.add_node(i, x=float(x[i]), y=float(y[i]))
    for i in range(n):
        dx = x - x[i]
        dy = y - y[i]
        dd = np.hypot(dx, dy)
        for j in np.where((dd <= max_edge_m) & (np.arange(n) != i))[0]:
            th = math.atan2(dy[j], dx[j])
            vg = ground_speed(th, v_w, theta_w)
            if vg is None:
                continue
            G.add_edge(i, int(j), dist_m=float(dd[j]), theta=th, time_s=float(dd[j]) / vg)
    lcc = max(nx.weakly_connected_components(G), key=len)
    return nx.convert_node_labels_to_integers(G.subgraph(lcc).copy(), label_attribute="orig_id")


def merged_ghent():
    """Ghent at 1.0 km over sites merged within 50 m (single-linkage clusters, centroid positions)."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import pdist
    x, y, _ = load_city("ghent")
    lab = fcluster(linkage(pdist(np.c_[x, y]), method="single"), t=50.0, criterion="distance")
    mx = np.array([x[lab == c].mean() for c in sorted(set(lab))]); my = np.array([y[lab == c].mean() for c in sorted(set(lab))])
    return build_graph(None, MAX_EDGE_TRAIN_M, xy=(mx, my))


def reweight(G, v_w, theta_w=THETA_W):
    """Copy of G with flight times for another wind; legs that become unflyable are dropped."""
    H = nx.DiGraph()
    H.add_nodes_from(G.nodes(data=True))
    for u, v, d in G.edges(data=True):
        vg = ground_speed(d["theta"], v_w, theta_w)
        if vg is not None:
            H.add_edge(u, v, dist_m=d["dist_m"], theta=d["theta"], time_s=d["dist_m"] / vg)
    return H


def straight_dist(G, u, g):
    return math.hypot(G.nodes[u]["x"] - G.nodes[g]["x"], G.nodes[u]["y"] - G.nodes[g]["y"])


def h_lb(G, g, v_w=V_W):
    """Admissible lower bound: straight line at the best possible ground speed v_c + v_w."""
    return {n: straight_dist(G, n, g) / (V_C + v_w) for n in G.nodes}


def h_nowind(G, g):
    return {n: straight_dist(G, n, g) / V_C for n in G.nodes}


def h_zero(G, g):
    return {n: 0.0 for n in G.nodes}


def hstar(G, g):
    """Exact cost-to-go of every node to g (Dijkstra on the reversed graph)."""
    return nx.single_source_dijkstra_path_length(G.reverse(copy=False), g, weight="time_s")


# ----------------------------------------------------------------------------- search
def astar(G, s, g, h, reopen=True, expanded=None):
    """A* on a directed graph.

    reopen=True is the textbook algorithm for heuristics that may be inconsistent: a node whose
    g-value improves after it was closed is reopened. With an admissible heuristic it returns an
    optimal path. reopen=False skips closed successors (the variant used in the first version).
    If a list is passed as `expanded`, every expanded node is appended to it.
    Returns (cost, expansions, reopenings, path).
    """
    open_ = [(h.get(s, 0.0), 0.0, s)]
    gs = {s: 0.0}
    parent = {s: None}
    closed = set()
    exp = reopened = 0
    while open_:
        f, gu, u = heapq.heappop(open_)
        if gu > gs.get(u, math.inf):
            continue
        if u in closed:
            continue
        closed.add(u)
        exp += 1
        if expanded is not None:
            expanded.append(u)
        if u == g:
            path = [u]
            while parent[path[-1]] is not None:
                path.append(parent[path[-1]])
            return gu, exp, reopened, path[::-1]
        for v, ed in G[u].items():
            if v in closed and not reopen:
                continue
            tg = gu + ed["time_s"]
            if tg < gs.get(v, math.inf) - 1e-12:
                gs[v] = tg
                parent[v] = u
                if v in closed:
                    closed.discard(v)
                    reopened += 1
                heapq.heappush(open_, (tg + h.get(v, 0.0), tg, v))
    return math.inf, exp, reopened, None


def bidir_dijkstra(G, Grev, s, g):
    open_f, open_b = [(0.0, s)], [(0.0, g)]
    gf, gb = {s: 0.0}, {g: 0.0}
    cf, cb = {}, {}
    mu = math.inf
    exp = 0
    while open_f or open_b:
        tf = open_f[0][0] if open_f else math.inf
        tb = open_b[0][0] if open_b else math.inf
        if tf + tb >= mu:
            break
        if tf <= tb and open_f:
            d, u = heapq.heappop(open_f)
            if u in cf:
                continue
            cf[u] = d
            exp += 1
            for v, ed in G[u].items():
                t = d + ed["time_s"]
                if t < gf.get(v, math.inf):
                    gf[v] = t
                    heapq.heappush(open_f, (t, v))
                if v in cb:
                    mu = min(mu, t + cb[v])
        elif open_b:
            d, u = heapq.heappop(open_b)
            if u in cb:
                continue
            cb[u] = d
            exp += 1
            for v, ed in Grev[u].items():
                t = d + ed["time_s"]
                if t < gb.get(v, math.inf):
                    gb[v] = t
                    heapq.heappush(open_b, (t, v))
                if v in cf:
                    mu = min(mu, cf[v] + t)
    return mu, exp


def exact(r):
    return round(r, 6) <= 1.0


# ----------------------------------------------------------------------------- GAT heuristic
def node_features(G, g, v_w=V_W):
    """9 features per node, conditioned on goal g.

    [0,1] position (min-max over the graph); [2,3] offset to goal / graph extent;
    [4] h_lb / T_REF; [5] cos(bearing to goal - wind direction); [6,7] in/out degree / max;
    [8] v_w / v_c.
    """
    nodes = list(G.nodes)
    xs = np.array([G.nodes[n]["x"] for n in nodes], dtype=np.float32)
    ys = np.array([G.nodes[n]["y"] for n in nodes], dtype=np.float32)
    sc = max(xs.max() - xs.min(), ys.max() - ys.min(), 1.0)
    gx, gy = G.nodes[g]["x"], G.nodes[g]["y"]
    d = np.hypot(gx - xs, gy - ys)
    hl = (d / (V_C + v_w)) / T_REF
    tg = np.arctan2(gy - ys, gx - xs)
    ind = np.array([G.in_degree(n) for n in nodes], dtype=np.float32)
    outd = np.array([G.out_degree(n) for n in nodes], dtype=np.float32)
    return np.stack([(xs - xs.min()) / sc, (ys - ys.min()) / sc, (gx - xs) / sc, (gy - ys) / sc,
                     hl, np.cos(tg - THETA_W), ind / max(ind.max(), 1.0), outd / max(outd.max(), 1.0),
                     np.full(len(nodes), v_w / V_C)], axis=1).astype(np.float32)


def edge_tensors(G):
    import torch
    nodes = list(G.nodes)
    idx = {n: i for i, n in enumerate(nodes)}
    dmax = max(d["dist_m"] for _, _, d in G.edges(data=True))
    src, dst, ea = [], [], []
    for u, v, d in G.edges(data=True):
        src.append(idx[u])
        dst.append(idx[v])
        ea.append([d["time_s"] / T_REF, d["dist_m"] / dmax, math.cos(d["theta"] - THETA_W)])
    return torch.tensor([src, dst], dtype=torch.long), torch.tensor(ea, dtype=torch.float32)


def make_model(out_dim=1):
    """GAT heuristic. out_dim=1: k_pred >= 1 (the main model). out_dim=2: raw (mu, log sigma^2) of
    log k* for the Gaussian-head baseline; same layers otherwise."""
    import torch.nn as nn
    import torch.nn.functional as F
    from torch_geometric.nn import GATConv

    class GATHeuristic(nn.Module):
        def __init__(self, in_ch=9, hidden=64, heads=4, n_layers=3, edge_dim=3):
            super().__init__()
            self.proj = nn.Linear(in_ch, hidden)
            self.convs = nn.ModuleList()
            for i in range(n_layers):
                last = i == n_layers - 1
                self.convs.append(GATConv(hidden if i == 0 else hidden * heads, hidden,
                                          heads=1 if last else heads, concat=not last,
                                          edge_dim=edge_dim, dropout=0.1, add_self_loops=False))
            self.head = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Linear(hidden // 2, out_dim))

        def forward(self, x, ei, ea):
            x = F.relu(self.proj(x))
            for i, c in enumerate(self.convs):
                x = c(x, ei, ea)
                if i < len(self.convs) - 1:
                    x = F.elu(x)
            if out_dim == 2:
                return self.head(x)                                 # (mu, log sigma^2) of log k*
            return F.softplus(self.head(x).squeeze(-1)) + 1.0      # k >= 1

    return GATHeuristic()


class NeuralHeuristic:
    """h_hybrid(u) = max(alpha * k_pred(u) * h_lb(u), h_lb(u)) for a fixed graph."""

    def __init__(self, G, model, alpha, v_w=V_W):
        import torch
        self.G, self.model, self.alpha, self.v_w = G, model, alpha, v_w
        self.torch = torch
        self.ei, self.ea = edge_tensors(G)            # cached per graph
        self.nodes = list(G.nodes)

    def k_pred(self, g):
        x = self.torch.tensor(node_features(self.G, g, self.v_w))
        with self.torch.no_grad():
            return self.model(x, self.ei, self.ea).numpy()

    def __call__(self, g, timing=None):
        import time
        t0 = time.perf_counter()
        x = self.torch.tensor(node_features(self.G, g, self.v_w))
        t1 = time.perf_counter()
        with self.torch.no_grad():
            k = self.model(x, self.ei, self.ea).numpy()
        t2 = time.perf_counter()
        hl = h_lb(self.G, g, self.v_w)
        h = {n: max(self.alpha * float(k[i]) * hl[n], hl[n]) for i, n in enumerate(self.nodes)}
        if timing is not None:
            timing["feat_ms"] = (t1 - t0) * 1e3
            timing["fwd_ms"] = (t2 - t1) * 1e3
        return h


def load_trained(G, path=OUT / "gat_heuristic.pt", meta=OUT / "train_meta.json", v_w=V_W):
    import torch
    m = make_model()
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    m.eval()
    alpha = json.load(open(meta))["alpha_k"]
    return NeuralHeuristic(G, m, alpha, v_w), alpha


def kstar_ratios(G, g, kp, hs=None, v_w=V_W):
    """k*/k_pred for every node except the goal (h_lb = 0 there)."""
    hs = hs if hs is not None else hstar(G, g)
    hl = h_lb(G, g, v_w)
    out = []
    for i, n in enumerate(G.nodes):
        if n == g or n not in hs or hl[n] <= 0:
            continue
        out.append(max(hs[n] / hl[n], 1.0) / kp[i])
    return np.array(out)


# ----------------------------------------------------------------------------- split-conformal calibration
def conformal_lower(scores, eps):
    """Split-conformal lower bound: the k-th smallest score, k = floor((n+1) * eps).

    For a new score S exchangeable with the n calibration scores, P(S >= alpha) >= 1 - k/(n+1)
    >= 1 - eps. Returns (alpha, k, n); alpha is None when k = 0 (too few scores for this eps).
    Infinite scores (queries with no node to protect) are valid and sort last.
    """
    sc = np.sort(np.asarray(scores, dtype=float))
    n = len(sc)
    k = int(math.floor((n + 1) * eps + 1e-12))
    return (float(sc[k - 1]) if k >= 1 else None), k, n


def next_hop(G, g, Grev=None):
    """Reverse Dijkstra from g: (h*, next) where next[n] is the successor of n on one optimal path
    to g (the first of the tied predecessors returned by networkx, so it is deterministic)."""
    Grev = Grev if Grev is not None else G.reverse(copy=False)
    pred, dist = nx.dijkstra_predecessor_and_distance(Grev, g, weight="time_s")
    return dist, {n: p[0] for n, p in pred.items() if p}


def node_ratios(G, g, kp, hs, v_w=V_W):
    """k*/k_pred per node that reaches g; +inf where the heuristic cannot be inadmissible
    (the goal, and nodes with h_lb = 0). Same convention as kstar_ratios."""
    hl = h_lb(G, g, v_w)
    r = {}
    for i, n in enumerate(G.nodes):
        if n not in hs:
            continue
        r[n] = math.inf if (n == g or hl[n] <= 0) else max(hs[n] / hl[n], 1.0) / float(kp[i])
    return r


def path_min_scores(hs, nxt, r, g):
    """Query scores for every start s that reaches g: S(s) = min of r over the optimal path from s
    to g, excluding s and g. A* with node reopening returns an optimal path whenever h is
    admissible on every node of one optimal path other than its start (the start is expanded first
    whatever its h), so with h = max(alpha*k_pred*h_lb, h_lb) the query is solved optimally if
    alpha <= S(s). S(s) = +inf when s is adjacent to g on the path."""
    m = {g: math.inf}                                   # min of r over the path from n, n included, g excluded
    for n0 in hs:
        chain, n = [], n0
        while n not in m:                               # follow the tree to a node already scored
            chain.append(n)
            n = nxt[n]
        for c in reversed(chain):
            m[c] = min(r[c], m[nxt[c]])
    return {s: m[nxt[s]] for s in hs if s != g}


def save_json(obj, name):
    with open(OUT / name, "w") as f:
        json.dump(obj, f, indent=1, default=float)
