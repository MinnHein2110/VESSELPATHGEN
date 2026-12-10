"""The vessel network: nodes (branch points and vessel ends) and edges (vessel
segments with a centreline polyline and a radius at every point).

Also answers "is there a path between these two points, how many, which?".
Loops (e.g. Circle of Willis) are kept, so more than one route can exist.
"""
from __future__ import annotations

from . import heartbeat
import json
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


_ARRAYS = ("pts", "radius", "radius_mis", "wall_coverage", "outside")


@dataclass
class Node:
    id: int
    pos: np.ndarray                      # LPS mm
    kind: str = "junction"               # 'junction' | 'end' | 'loop'
    radius: float = 0.0                  # inscribed radius at the node (mm)
    at_scan_edge: bool = False           # vessel continues outside the scanned volume


@dataclass
class Edge:
    id: int
    a: int
    b: int
    pts: np.ndarray                      # (N,3) LPS mm, from node a to node b
    radius: np.ndarray                   # (N,) mm  area-equivalent radius of the cross-section
    radius_source: str = "voxel distance map"
    radius_mis: Optional[np.ndarray] = None   # (N,) mm  largest sphere that fits (always <= radius)
    wall_coverage: Optional[np.ndarray] = None  # (N,) 0..1 how much of the circumference is plain wall
                                                 # (low near branch openings)
    outside: Optional[np.ndarray] = None        # (N,) bool: centreline point lies outside the 3D surface
    name: str = ""
    name_source: str = ""                # 'AI label', 'anatomy rule', 'ID', 'user'
    name_reason: str = ""
    name_confirmed: bool = False
    system: str = "unknown"              # 'systemic artery', 'systemic vein', 'pulmonary artery', ...
    system_source: str = ""
    flow: int = 0                        # +1: blood flows a->b, -1: b->a, 0: unknown/uncertain
    flow_source: str = ""
    flow_rate: Optional[float] = None    # mL/s (estimate) or None
    flow_fraction: Optional[float] = None  # share of the inflow of its piece (estimate)
    flow_rate_source: str = ""
    labels: Dict[str, float] = field(default_factory=dict)  # AI label -> fraction of centreline inside
    flags: List[str] = field(default_factory=list)
    # how well the scan resolves this vessel (see centerline.RESOLUTION_RULE)
    voxels_across: Optional[float] = None        # diameter / largest voxel size across the vessel
    cross_voxel_mm: Optional[float] = None       # largest voxel size across the vessel (mm)
    resolved: Optional[bool] = None              # diameter spans >= 3 voxels across
    radius_uncertainty_mm: Optional[float] = None
    flow_fraction_range: Optional[Tuple[float, float]] = None  # 5th-95th percentile when radii vary

    @property
    def length(self) -> float:
        if len(self.pts) < 2:
            return 0.0
        return float(np.linalg.norm(np.diff(self.pts, axis=0), axis=1).sum())

    @property
    def arclength(self) -> np.ndarray:
        if len(self.pts) < 2:
            return np.zeros(len(self.pts))
        return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(self.pts, axis=0), axis=1))])

    def other(self, n: int) -> int:
        return self.b if n == self.a else self.a


@dataclass
class Route:
    edges: List[Tuple[int, int]]         # (edge id, +1 if traversed a->b else -1)
    length: float
    pts: np.ndarray
    radius: np.ndarray
    s: np.ndarray                         # arclength along the route
    node_ids: List[int]                   # interior node ids passed (branch points)
    min_radius: float
    names: List[str]
    flags: List[str] = field(default_factory=list)
    radius_mis: Optional[np.ndarray] = None
    wall_coverage: Optional[np.ndarray] = None
    point_edge: Optional[np.ndarray] = None   # edge id of every route point
    outside: Optional[np.ndarray] = None      # bool per route point: centreline outside the surface (radius unknown)


@dataclass
class RouteSearch:
    connected: bool
    routes: List[Route]
    total_routes: Optional[int]           # exact count if <= count_limit, else None
    count_limited: bool
    snap_distance: Tuple[float, float]    # mm from clicked points to the nearest vessel centreline
    gap: Optional[Dict] = None            # when not connected: closest approach between the two pieces
    message: str = ""
    variants_hidden: int = 0              # routes that only differ by a tiny loop inside the same vessel


def _same_path(a: "Route", b: "Route") -> bool:
    """True when every point of each route lies inside the lumen around the other (within its local radius)."""
    from scipy.spatial import cKDTree

    if abs(a.length - b.length) > 0.25 * max(a.length, b.length):
        return False
    for x, y in ((a, b), (b, a)):
        d, j = cKDTree(y.pts).query(x.pts)
        if np.any(d > np.maximum(y.radius[j], 1.0) + 0.5):
            return False
    return True


class VesselGraph:
    def __init__(self):
        self.nodes: Dict[int, Node] = {}
        self.edges: Dict[int, Edge] = {}
        self.meta: Dict = {}
        self._next_node = 0
        self._next_edge = 0
        self._tree = None
        self._adj: Dict[int, set] = {}

    # ---------------- construction ----------------
    def add_node(self, pos, kind="junction", radius=0.0, at_scan_edge=False) -> int:
        nid = self._next_node
        self._next_node += 1
        self.nodes[nid] = Node(nid, np.asarray(pos, float), kind, float(radius), bool(at_scan_edge))
        self._tree = None
        return nid

    def add_edge(self, a, b, pts, radius, **kw) -> int:
        eid = self._next_edge
        self._next_edge += 1
        self.edges[eid] = Edge(eid, a, b, np.asarray(pts, float), np.asarray(radius, float), **kw)
        self._adj.setdefault(a, set()).add(eid)
        self._adj.setdefault(b, set()).add(eid)
        self._tree = None
        return eid

    def remove_edge(self, eid):
        e = self.edges.pop(eid, None)
        if e is not None:
            self._adj.get(e.a, set()).discard(eid)
            self._adj.get(e.b, set()).discard(eid)
        self._tree = None

    def reattach(self, eid: int, old: int, new: int):
        """Move the end of edge `eid` that sits on node `old` to node `new` (geometry joined by a short line)."""
        e = self.edges[eid]
        P = self.nodes[new].pos
        extra = [k for k in ("radius_mis", "wall_coverage", "outside") if getattr(e, k) is not None]
        if e.a == old:
            e.a = new
            e.pts = np.vstack([P, e.pts])
            e.radius = np.concatenate([[e.radius[0]], e.radius])
            for k in extra:
                x = getattr(e, k)
                setattr(e, k, np.concatenate([x[:1], x]))
        if e.b == old:
            e.b = new
            e.pts = np.vstack([e.pts, P])
            e.radius = np.concatenate([e.radius, [e.radius[-1]]])
            for k in extra:
                x = getattr(e, k)
                setattr(e, k, np.concatenate([x, x[-1:]]))
        self._adj.get(old, set()).discard(eid)
        self._adj.setdefault(new, set()).add(eid)
        self._tree = None

    def rebuild_adjacency(self):
        self._adj = {}
        for e in self.edges.values():
            self._adj.setdefault(e.a, set()).add(e.id)
            self._adj.setdefault(e.b, set()).add(e.id)

    def incident(self, nid) -> List[int]:
        return sorted(self._adj.get(nid, ()))

    def degree(self, nid) -> int:
        return sum((self.edges[i].a == nid) + (self.edges[i].b == nid) for i in self._adj.get(nid, ()))

    def cleanup_nodes(self):
        used = set()
        for e in self.edges.values():
            used.add(e.a)
            used.add(e.b)
        for nid in list(self.nodes):
            if nid not in used:
                del self.nodes[nid]
                self._adj.pop(nid, None)
        for n in self.nodes.values():
            d = self.degree(n.id)
            n.kind = "end" if d == 1 else "junction"
        self._tree = None

    def merge_degree2(self):
        """Join the two edges at any node that has exactly two of them (not a real branch point)."""
        changed = True
        while changed:
            changed = False
            for nid in list(self.nodes):
                inc = self.incident(nid)
                if len(inc) != 2:
                    continue
                e1, e2 = self.edges[inc[0]], self.edges[inc[1]]
                if e1.id == e2.id or e1.other(nid) == nid or e2.other(nid) == nid:
                    continue
                p1, r1 = (e1.pts, e1.radius) if e1.b == nid else (e1.pts[::-1], e1.radius[::-1])
                p2, r2 = (e2.pts, e2.radius) if e2.a == nid else (e2.pts[::-1], e2.radius[::-1])
                a = e1.other(nid)
                b = e2.other(nid)
                if a == b:
                    continue  # would create a self-loop; keep the split for a simple graph
                pts = np.vstack([p1, p2[1:]])
                rad = np.concatenate([r1, r2[1:]])
                extra = {}
                for name in ("radius_mis", "wall_coverage", "outside"):
                    x1, x2 = getattr(e1, name), getattr(e2, name)
                    if x1 is not None and x2 is not None:
                        x1 = x1 if e1.b == nid else x1[::-1]
                        x2 = x2 if e2.a == nid else x2[::-1]
                        extra[name] = np.concatenate([x1, x2[1:]])
                self.remove_edge(e1.id)
                self.remove_edge(e2.id)
                fl = [f for f in e1.flags + e2.flags if not f.startswith("centreline outside the surface")]
                self.add_edge(a, b, pts, rad, radius_source=e1.radius_source, flags=list(dict.fromkeys(fl)), **extra)
                ne = self.edges[self._next_edge - 1]
                if ne.outside is not None and ne.outside.any():
                    ne.flags.append(f"centreline outside the surface at {int(ne.outside.sum())} of {len(ne.outside)} points")
                del self.nodes[nid]
                changed = True
        self.cleanup_nodes()

    # ---------------- queries ----------------
    def _kdtree(self):
        if self._tree is None:
            from scipy.spatial import cKDTree

            P, owner = [], []
            for e in self.edges.values():
                P.append(e.pts)
                owner.append(np.column_stack([np.full(len(e.pts), e.id), np.arange(len(e.pts))]))
            if not P:
                raise ValueError("The vessel network is empty.")
            self._P = np.vstack(P)
            self._owner = np.vstack(owner).astype(int)
            self._tree = cKDTree(self._P)
        return self._tree

    def nearest(self, p, exclude_flags: Sequence[str] = ()) -> Tuple[int, int, float]:
        """(edge id, point index on that edge, distance mm) of the centreline point nearest to p.
        Segments carrying any of ``exclude_flags`` are skipped."""
        t = self._kdtree()
        p = np.asarray(p, float)
        if not exclude_flags:
            d, i = t.query(p)
            eid, k = self._owner[i]
            return int(eid), int(k), float(d)
        bad = {e.id for e in self.edges.values() if any(f in e.flags for f in exclude_flags)}
        ok = ~np.isin(self._owner[:, 0], list(bad)) if bad else np.ones(len(self._owner), bool)
        if not ok.any():
            raise ValueError("Every vessel segment is excluded (e.g. all marked as heart).")
        for kq in (16, 256):
            d, i = t.query(p, k=min(kq, len(self._owner)))
            d, i = np.atleast_1d(d), np.atleast_1d(i)
            good = ok[i]
            if good.any():
                j = int(np.flatnonzero(good)[0])
                eid, k = self._owner[i[j]]
                return int(eid), int(k), float(d[j])
        idx = np.flatnonzero(ok)
        dd = np.linalg.norm(self._P[idx] - p, axis=1)
        j = int(np.argmin(dd))
        eid, k = self._owner[idx[j]]
        return int(eid), int(k), float(dd[j])

    def components(self) -> List[set]:
        import networkx as nx

        G = nx.Graph()
        G.add_nodes_from(self.nodes)
        for e in self.edges.values():
            G.add_edge(e.a, e.b)
        return [set(c) for c in nx.connected_components(G)]

    def total_length(self) -> float:
        return float(sum(e.length for e in self.edges.values()))

    def summary(self) -> Dict:
        comps = self.components()
        ends = sum(1 for n in self.nodes.values() if n.kind == "end")
        junc = sum(1 for n in self.nodes.values() if n.kind == "junction")
        import networkx as nx

        G = nx.MultiGraph()
        G.add_nodes_from(self.nodes)
        for e in self.edges.values():
            G.add_edge(e.a, e.b)
        loops = G.number_of_edges() - G.number_of_nodes() + nx.number_connected_components(G) if G.number_of_nodes() else 0
        r = np.concatenate([e.radius for e in self.edges.values()]) if self.edges else np.array([0.0])
        return {"segments": len(self.edges), "branch_points": junc, "vessel_ends": ends,
                "separate_pieces": len(comps), "independent_loops": int(loops),
                "total_centerline_length_mm": round(self.total_length(), 1),
                "smallest_radius_mm": round(float(r.min()), 3), "largest_radius_mm": round(float(r.max()), 3)}

    # ---------------- routes ----------------
    def _simple_graph(self, extra_split: Dict[int, List[Tuple[int, int]]]):
        """networkx Graph where parallel edges / self-loops are split by virtual nodes.

        extra_split: edge id -> list of (point index, virtual node id) where the edge must be split
        (used to insert the clicked start/end points).  Returns (G, pieces) where pieces maps each
        nx edge (u,v) -> (edge id, i0, i1) point-index range on the original edge.
        """
        import networkx as nx

        G = nx.Graph()
        pieces = {}
        vid = -1
        for e in self.edges.values():
            cuts = sorted(extra_split.get(e.id, []))
            idx = [0] + [c[0] for c in cuts] + [len(e.pts) - 1]
            nodes = [e.a] + [c[1] for c in cuts] + [e.b]
            s = e.arclength
            for k in range(len(nodes) - 1):
                u, v = nodes[k], nodes[k + 1]
                i0, i1 = idx[k], idx[k + 1]
                L = float(s[i1] - s[i0]) if i1 >= i0 else 0.0
                if u == v or G.has_edge(u, v):  # self-loop or parallel: insert a virtual mid node
                    mid = (i0 + i1) // 2
                    w = ("v", e.id, k, vid)
                    vid -= 1
                    G.add_edge(u, w, length=float(s[mid] - s[i0]))
                    G.add_edge(w, v, length=float(s[i1] - s[mid]))
                    pieces[(u, w)] = (e.id, i0, mid)
                    pieces[(w, v)] = (e.id, mid, i1)
                else:
                    G.add_edge(u, v, length=max(L, 1e-9))
                    pieces[(u, v)] = (e.id, i0, i1)
        return G, pieces

    @staticmethod
    def _piece(pieces, u, v):
        if (u, v) in pieces:
            eid, i0, i1 = pieces[(u, v)]
            return eid, i0, i1, +1
        eid, i0, i1 = pieces[(v, u)]
        return eid, i1, i0, -1

    def find_routes(self, p_start, p_end, max_routes: int = 20, count_limit: int = 1000,
                    time_limit_s: float = 5.0, exclude_flags: Sequence[str] = ()) -> RouteSearch:
        import networkx as nx

        ea, ka, da = self.nearest(p_start, exclude_flags)
        eb, kb, db = self.nearest(p_end, exclude_flags)
        ka = int(np.clip(ka, 1, len(self.edges[ea].pts) - 2)) if len(self.edges[ea].pts) > 2 else ka
        kb = int(np.clip(kb, 1, len(self.edges[eb].pts) - 2)) if len(self.edges[eb].pts) > 2 else kb
        S, T = ("S",), ("T",)
        split: Dict[int, List[Tuple[int, int]]] = {}
        if ea == eb and ka == kb:
            return RouteSearch(True, [], 0, False, (da, db), None, "Both points snap to the same spot on the vessel.")
        split.setdefault(ea, []).append((ka, S))
        split.setdefault(eb, []).append((kb, T))
        G, pieces = self._simple_graph(split)
        if exclude_flags:
            for e in self.edges.values():
                if any(f in e.flags for f in exclude_flags):
                    for (u, v), (eid, _, _) in list(pieces.items()):
                        if eid == e.id and G.has_edge(u, v):
                            G.remove_edge(u, v)
        if not nx.has_path(G, S, T):
            G_all, _ = self._simple_graph(split)
            if exclude_flags and nx.has_path(G_all, S, T):
                return RouteSearch(False, [], 0, False, (da, db), None,
                                   "The two points are connected ONLY through excluded segments ("
                                   + ", ".join(exclude_flags) + "). Allow them (untick 'Do not route through heart "
                                   "chambers') if you want that route.")
            gap = self._gap_between(S, T, G, pieces)
            return RouteSearch(False, [], 0, False, (da, db), gap,
                               "No connection: the two points are on separate pieces of the vessel model.")
        routes, hidden = [], 0
        t0 = time.time()
        for path in nx.shortest_simple_paths(G, S, T, weight="length"):
            heartbeat.tick()
            rt = self._route_from_nodes(path, pieces)
            # a route that stays inside the vessels of a route already found (only a tiny loop differs) is the same
            # path through the same vessels: hidden, but counted
            if any(_same_path(rt, r0) for r0 in routes):
                hidden += 1
            else:
                routes.append(rt)
            if len(routes) >= max_routes or hidden > 200 or time.time() - t0 > time_limit_s:
                break
        # exact count of all routes (can explode in networks with many loops)
        count, limited = 0, False
        t0 = time.time()
        for _ in nx.all_simple_paths(G, S, T):
            count += 1
            if count >= count_limit or time.time() - t0 > time_limit_s:
                limited = True
                break
        msg = (f"{len(routes)} distinct route(s) connect the two points"
               + (f" ({hidden} more differ only by a tiny loop inside the same vessel and are not listed)" if hidden else "")
               + (f"; {count}{'+' if limited else ''} paths in total through the network, tiny-loop variants included"
                  if count != len(routes) else ""))
        return RouteSearch(True, routes, None if limited else count, limited, (da, db), None, msg, hidden)

    def _route_from_nodes(self, path, pieces) -> Route:
        pts, rad, edges, names, nodes, mis, cov, own, outs = [], [], [], [], [], [], [], [], []
        for u, v in zip(path[:-1], path[1:]):
            eid, i0, i1, sgn = self._piece(pieces, u, v)
            e = self.edges[eid]
            rm = e.radius_mis if e.radius_mis is not None else e.radius
            wc = e.wall_coverage if e.wall_coverage is not None else np.ones(len(e.radius))
            ou = e.outside if e.outside is not None else np.zeros(len(e.radius), bool)
            if i1 >= i0:
                P, R, M, C, O, d = e.pts[i0:i1 + 1], e.radius[i0:i1 + 1], rm[i0:i1 + 1], wc[i0:i1 + 1], ou[i0:i1 + 1], +1
            else:
                sl = slice(i1, i0 + 1)
                P, R, M, C, O, d = e.pts[sl][::-1], e.radius[sl][::-1], rm[sl][::-1], wc[sl][::-1], ou[sl][::-1], -1
            if pts:
                P, R, M, C, O = P[1:], R[1:], M[1:], C[1:], O[1:]
            outs.append(O)
            pts.append(P)
            rad.append(R)
            mis.append(M)
            cov.append(C)
            own.append(np.full(len(P), eid))
            if not edges or edges[-1][0] != eid:
                edges.append((eid, d))
                if e.name and (not names or names[-1] != e.name):
                    names.append(e.name)
            if isinstance(v, int) and v in self.nodes and v != path[-1]:
                nodes.append(v)
        P = np.vstack(pts) if pts else np.zeros((0, 3))
        R = np.concatenate(rad) if rad else np.zeros(0)
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]) if len(P) > 1 else np.zeros(len(P))
        flags = []
        for eid, _ in edges:
            flags += [f for f in self.edges[eid].flags if f not in flags]
        return Route(edges, float(s[-1]) if len(s) else 0.0, P, R, s, nodes,
                     float(R.min()) if len(R) else 0.0, names, flags,
                     np.concatenate(mis) if mis else None, np.concatenate(cov) if cov else None,
                     np.concatenate(own).astype(int) if own else None,
                     np.concatenate(outs).astype(bool) if outs else None)


    def route_from_walk(self, segments) -> Route:
        """Route from explicit pieces [(edge id, start index, end index), ...] in walking order."""
        pieces = {}
        path = []
        for k, (eid, i0, i1) in enumerate(segments):
            u, v = ("w", k), ("w", k + 1)
            pieces[(u, v)] = (eid, i0, i1)
            if not path:
                path.append(u)
            path.append(v)
        return self._route_from_nodes(path, pieces)

    def _gap_between(self, S, T, G, pieces) -> Dict:
        import networkx as nx
        from scipy.spatial import cKDTree

        compS = nx.node_connected_component(G, S)
        compT = nx.node_connected_component(G, T)
        eS = {pieces[(u, v)][0] if (u, v) in pieces else pieces[(v, u)][0] for u, v in G.subgraph(compS).edges()}
        eT = {pieces[(u, v)][0] if (u, v) in pieces else pieces[(v, u)][0] for u, v in G.subgraph(compT).edges()}
        if not eS or not eT:
            return {"centerline_distance_mm": None, "wall_to_wall_gap_mm": None, "hint": "one point is on no usable segment"}
        PS = np.vstack([self.edges[e].pts for e in eS])
        RS = np.concatenate([self.edges[e].radius for e in eS])
        PT = np.vstack([self.edges[e].pts for e in eT])
        RT = np.concatenate([self.edges[e].radius for e in eT])
        d, j = cKDTree(PS).query(PT)
        i = int(np.argmin(d - RT - RS[j]))
        wall_gap = float(d[i] - RT[i] - RS[j[i]])
        return {"centerline_distance_mm": round(float(d[i]), 2), "wall_to_wall_gap_mm": round(max(wall_gap, 0.0), 2),
                "point_on_start_piece": PS[j[i]].round(2).tolist(), "point_on_end_piece": PT[i].round(2).tolist(),
                "hint": "If these vessels really connect, the scan or the segmentation lost the link here. "
                        "You can repair it with Slicer's Segment Editor (Paint) and rebuild - only if the scan shows a vessel there."}

    # ---------------- save / load ----------------
    def to_json(self) -> Dict:
        return {
            "meta": self.meta,
            "nodes": [{"id": n.id, "pos": n.pos.round(4).tolist(), "kind": n.kind, "radius": round(n.radius, 4),
                       "at_scan_edge": n.at_scan_edge} for n in self.nodes.values()],
            "edges": [{**{k: v for k, v in asdict(e).items() if k not in _ARRAYS},
                       **{k: (None if getattr(e, k) is None else np.round(np.asarray(getattr(e, k), float), 4).tolist())
                          for k in _ARRAYS}}
                      for e in self.edges.values()],
        }

    @classmethod
    def from_json(cls, d: Dict) -> "VesselGraph":
        g = cls()
        g.meta = d.get("meta", {})
        for n in d["nodes"]:
            g.nodes[n["id"]] = Node(n["id"], np.array(n["pos"]), n["kind"], n["radius"], n["at_scan_edge"])
        for e in d["edges"]:
            kw = {k: v for k, v in e.items() if k not in ("id", "a", "b") + _ARRAYS}
            arrs = {k: (None if e.get(k) is None else np.array(e[k], float)) for k in _ARRAYS if k not in ("pts", "radius")}
            if arrs.get("outside") is not None:
                arrs["outside"] = arrs["outside"] > 0.5
            g.edges[e["id"]] = Edge(e["id"], e["a"], e["b"], np.array(e["pts"]), np.array(e["radius"]), **arrs, **kw)
        g._next_node = max(g.nodes, default=-1) + 1
        g._next_edge = max(g.edges, default=-1) + 1
        g.rebuild_adjacency()
        return g

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_json(), f)

    @classmethod
    def load(cls, path) -> "VesselGraph":
        with open(path, encoding="utf-8") as f:
            return cls.from_json(json.load(f))
