"""Which way does blood flow in each vessel segment, and roughly how much?

A CT/MR angiogram is a still picture: it does NOT record flow.  This module
ESTIMATES flow from the anatomy, and every result says so:

  * You (or the automatic guess) mark where blood ENTERS the scanned vessels
    (for arteries: the big vessel coming from the heart, e.g. the aorta).
  * The vessel network is treated as a network of tubes (Poiseuille resistance
    ~ length / radius^4) with every other vessel end draining into a downstream
    bed whose resistance scales with 1 / radius^n (n = 2 by default; see the
    flow-splitting literature).  Solving it gives a direction and a share of
    the inflow for every segment.
  * Segments inside loops (Circle of Willis, collaterals...) get a direction
    from the same calculation but are marked "loop - uncertain", because in a
    loop the real direction depends on things a scan cannot see.
  * Measured flow (4D-flow MRI) would replace all of this.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from .graph import VesselGraph

MU_BLOOD = 3.5e-3      # Pa*s, typical whole-blood viscosity used in large-artery CFD
RHO_BLOOD = 1060.0     # kg/m^3


def segment_resistance(e) -> float:
    """Poiseuille resistance (Pa*s/m^3) of a tapered segment: 8*mu/pi * integral ds / r^4."""
    P = e.pts
    r = np.maximum(e.radius, 1e-3) * 1e-3  # m
    if len(P) < 2:
        return 1e-6
    ds = np.linalg.norm(np.diff(P, axis=0), axis=1) * 1e-3
    rm = 0.5 * (r[1:] + r[:-1])
    return float(8 * MU_BLOOD / np.pi * np.sum(ds / rm ** 4)) + 1e-6


def end_radius(g: VesselGraph, nid: int, eid: Optional[int] = None) -> float:
    e = g.edges[eid if eid is not None else g.incident(nid)[0]]
    r = e.radius if e.a == nid else e.radius[::-1]
    k = max(1, min(len(r) - 1, len(r) // 5))
    return float(np.median(r[:k + 1]))


def auto_inflow(g: VesselGraph, comp_nodes, kind: str = "artery", heart_hint=None,
                end_edges: Optional[Dict[int, int]] = None) -> List[int]:
    """Guess where blood ENTERS a connected piece (for veins: where it LEAVES toward the heart).

    heart_hint: a point (heart centre, LPS mm) or ('direction', unit vector pointing toward the heart).
    Arteries carry blood away from the heart, so the inflow is the big vessel end nearest the heart; when the
    heart is outside the scan, every big vessel end on the heart-side border of the scan is an inflow."""
    if end_edges is not None:
        ends = list(end_edges)
    else:
        ends = [n for n in comp_nodes if g.nodes[n].kind == "end"]
    if not ends:
        return []
    r = {n: end_radius(g, n, (end_edges or {}).get(n)) for n in ends}
    rmax = max(r.values())
    if heart_hint is not None and not (isinstance(heart_hint, tuple) and heart_hint[0] == "direction"):
        hp = np.asarray(heart_hint, float)
        big = [n for n in ends if r[n] >= 0.5 * rmax]
        return [min(big, key=lambda n: np.linalg.norm(g.nodes[n].pos - hp))]
    if heart_hint is not None:
        u = np.asarray(heart_hint[1], float)
        u = u / np.linalg.norm(u)
        proj = {n: float(g.nodes[n].pos @ u) for n in ends}
        allp = np.array([nd.pos @ u for nd in g.nodes.values()])
        span = float(allp.max() - allp.min()) or 1.0
        top = max(proj.values())
        border = [n for n in ends if g.nodes[n].at_scan_edge and r[n] >= 0.3 * rmax and proj[n] >= top - 0.1 * span]
        if border:
            return border
        big = [n for n in ends if r[n] >= 0.5 * rmax]
        return [max(big, key=lambda n: proj[n])]
    edge_ends = [n for n in ends if g.nodes[n].at_scan_edge]
    pool = edge_ends or ends
    return [max(pool, key=lambda n: r[n])]


def infer_flow(g: VesselGraph, inflow_nodes: Optional[List[int]] = None, kind: str = "artery",
               exponent: float = 2.0, total_inflow_ml_s: Optional[float] = None, heart_hint=None,
               heart_hint_source: str = "") -> Dict:
    """Fill edge.flow (+1 a->b, -1 b->a, 0 unknown), edge.flow_rate and *_source in place."""
    import networkx as nx
    from scipy.sparse import lil_matrix
    from scipy.sparse.linalg import spsolve

    user_given = bool(inflow_nodes)
    comps = g.components()
    report = {"pieces": [], "method": __doc__.strip().splitlines()[0], "exponent": exponent, "kind": kind}
    # bridges: segments NOT in any loop
    G = nx.MultiGraph()
    for e in g.edges.values():
        G.add_edge(e.a, e.b, key=e.id)
    simple = nx.Graph()
    multi_pairs = set()
    for e in g.edges.values():
        if simple.has_edge(e.a, e.b) or e.a == e.b:
            multi_pairs.add(frozenset((e.a, e.b)))
        simple.add_edge(e.a, e.b)
    bridges = set(frozenset(b) for b in nx.bridges(simple)) if simple.number_of_edges() else set()

    # Arteries and veins are solved separately: where the model shows them touching (segmentation contact), no
    # blood is assumed to pass between them.  Unknown segments go with the arteries (stated in the source text).
    vein_like = {"systemic vein", "pulmonary vein", "portal vein"}
    groups = []
    for cls in ("artery", "vein"):
        H = nx.Graph()
        for e in g.edges.values():
            is_v = e.system in vein_like
            if (cls == "vein") == is_v:
                H.add_edge(e.a, e.b)
        for c in nx.connected_components(H):
            groups.append((cls, set(c)))
    comps = [c for _, c in groups]
    for (cls_group, comp) in groups:
        comp = set(comp)
        comp_edges = [e for e in g.edges.values() if e.a in comp and e.b in comp
                      and ((e.system in vein_like) == (cls_group == "vein"))]
        sources = [n for n in (inflow_nodes or []) if n in comp]
        auto = False
        piece_kind = "vein" if cls_group == "vein" else ("artery" if kind == "artery" else kind)
        deg, end_edge = {}, {}
        for e in comp_edges:
            for n in (e.a, e.b):
                deg[n] = deg.get(n, 0) + 1
                end_edge[n] = e.id
        end_edges = {n: end_edge[n] for n in comp if deg.get(n, 0) == 1}
        if not sources:
            sources = auto_inflow(g, comp, piece_kind, heart_hint, end_edges)
            if not sources:
                for e in comp_edges:
                    e.flow, e.flow_source = 0, "no vessel end in this piece - direction unknown"
                continue
            auto = True
        kind_here = piece_kind
        # ends of this sub-network (a node where an artery meets a vein counts as an end of each)
        ends = [n for n in end_edges if n not in sources]
        idx = {n: i for i, n in enumerate(sorted(comp))}
        N = len(idx)
        edges = comp_edges
        Rseg = {e.id: segment_resistance(e) for e in edges}
        Rsum = sum(Rseg.values()) or 1.0
        rref = max([end_radius(g, n, end_edges[n]) for n in ends], default=1.0)
        Rt = {n: 50.0 * Rsum * (rref / max(end_radius(g, n, end_edges[n]), 1e-3)) ** exponent for n in ends}
        A = lil_matrix((N, N))
        b = np.zeros(N)
        for e in edges:
            i, j = idx[e.a], idx[e.b]
            if i == j:
                continue
            c = 1.0 / Rseg[e.id]
            A[i, i] += c
            A[j, j] += c
            A[i, j] -= c
            A[j, i] -= c
        for n, R in Rt.items():
            A[idx[n], idx[n]] += 1.0 / R
        if kind_here == "vein":
            pin, pout = 0.0, 1.0   # blood leaves through the chosen end(s) toward the heart
        else:
            pin, pout = 1.0, 0.0
        for s in sources:  # Dirichlet rows
            i = idx[s]
            A[i, :] = 0
            A[i, i] = 1.0
            b[i] = pin
        if kind_here == "vein":
            for n, R in Rt.items():
                b[idx[n]] += pout / R
        p = spsolve(A.tocsr(), b) if N > 1 else np.array([pin])
        qs = {e.id: (p[idx[e.a]] - p[idx[e.b]]) / Rseg[e.id] for e in edges}
        qtot = sum(abs((p[idx[n]] - (pout if kind_here == "vein" else 0.0)) / Rt[n]) for n in ends) or 1.0
        if not auto:
            where = "chosen by you"
        else:
            where = ("guessed automatically: the big vessel end(s) nearest the heart"
                     + (f" ({heart_hint_source})" if heart_hint_source else " (no heart position known: largest end)"))
        if kind_here == "vein":
            where = where.replace("blood enters", "blood leaves")
        for e in edges:
            q = qs[e.id]
            frac = abs(q) / qtot
            in_loop = frozenset((e.a, e.b)) not in bridges or frozenset((e.a, e.b)) in multi_pairs
            e.flow = int(np.sign(q)) if frac > 1e-9 else 0
            base = (f"estimated from vessel sizes (tube network, outlet resistance ~ 1/r^{exponent:g}); "
                    + ("blood leaves toward the heart at the end " if kind_here == "vein" else "blood enters at the end ")
                    + where)
            if in_loop:
                e.flow_source = "LOOP - direction uncertain; " + base
                if "loop" not in e.flags:
                    e.flags.append("loop")
            else:
                e.flow_source = base
            e.flow_rate = frac * total_inflow_ml_s if total_inflow_ml_s else None
            e.flow_rate_source = (f"{100 * frac:.2f}% of the inflow" + (f" of {total_inflow_ml_s:g} mL/s (value you entered)"
                                  if total_inflow_ml_s else "; enter the inflow rate to get mL/s"))
            e.flow_fraction = float(frac)
        report["pieces"].append({"nodes": len(comp), "inflow_nodes": sources, "auto": auto, "kind": kind_here})
    return report


def flow_ranges(g: VesselGraph, inflow_nodes: Optional[List[int]], kind: str = "artery", exponent: float = 2.0,
                total_inflow_ml_s: Optional[float] = None, heart_hint=None, heart_hint_source: str = "",
                samples: int = 24, seed: int = 0, fixed_inflow_nodes: Optional[List[int]] = None) -> Optional[Dict]:
    """How much each segment's estimated flow share can change when every radius varies within its measurement
    uncertainty (radius_uncertainty_mm, independent per segment, uniform).  Sets e.flow_fraction_range to the
    5th-95th percentile and leaves every other value as the normal estimate.  fixed_inflow_nodes: the inflow ends
    of the normal estimate, kept fixed while radii vary (an automatic guess could otherwise flip)."""
    unc = {e.id: (e.radius_uncertainty_mm or 0.0) for e in g.edges.values()}
    if not any(unc.values()):
        return None
    saved = {e.id: np.array(e.radius, float, copy=True) for e in g.edges.values()}
    rng = np.random.default_rng(seed)
    fr: Dict[int, list] = {e.id: [] for e in g.edges.values()}
    try:
        for _ in range(samples):
            for e in g.edges.values():
                e.radius = np.maximum(saved[e.id] + rng.uniform(-unc[e.id], unc[e.id]), 0.05)
            infer_flow(g, fixed_inflow_nodes or inflow_nodes, kind, exponent, total_inflow_ml_s, heart_hint,
                       heart_hint_source)
            for e in g.edges.values():
                fr[e.id].append(np.nan if e.flow_fraction is None else e.flow_fraction)
    finally:
        for e in g.edges.values():
            e.radius = saved[e.id]
        infer_flow(g, inflow_nodes, kind, exponent, total_inflow_ml_s, heart_hint, heart_hint_source)
    for e in g.edges.values():
        a = np.asarray(fr[e.id], float)
        a = a[np.isfinite(a)]
        e.flow_fraction_range = (float(np.percentile(a, 5)), float(np.percentile(a, 95))) if a.size else None
    return {"samples": samples, "rule": ("each segment's radius varied at random within its measurement uncertainty "
                                         "(see 'resolution'); range = 5th-95th percentile of the estimated share")}
