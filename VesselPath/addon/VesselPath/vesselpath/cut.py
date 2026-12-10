"""Cut the chosen vessel path out of the full vessel model as a closed CFD domain.

  * Path ends: flat cuts square to the vessel centreline.
  * Every side branch along the path: kept as a short stub of the length you
    choose, measured along the branch from where it leaves the main vessel's
    WALL (not from the centreline junction, which lies deep inside a big
    vessel), and cut flat and square to the branch.
  * Every other vessel is removed.
  * Each cut is closed with a flat cap that becomes its own named boundary.
  * Nothing is added: no extension tubes, no smoothing over holes.

If a flat cut at the requested place would also slice the main vessel (branch
leaving at a shallow angle, or a cut too close to a branch point), the program
says so and moves the cut to the nearest place where a clean flat cut is
possible, reporting the requested and the actual value.
"""
from __future__ import annotations

from . import heartbeat
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .graph import Route, VesselGraph


@dataclass
class Cut:
    key: str                 # 'start', 'end', 'stub_<edge id>'
    kind: str                # 'path_end' | 'stub'
    origin: np.ndarray
    normal: np.ndarray       # points OUT of the domain
    radius: float            # area-equivalent radius of the vessel at the cut
    edge_id: int
    boundary: str = "opening"  # 'opening' (inlet/outlet later) or 'wall' (closed stub)
    requested_mm: Optional[float] = None
    actual_mm: Optional[float] = None
    notes: List[str] = field(default_factory=list)
    clip_radius: Optional[float] = None
    clean: bool = False
    fallback: bool = False               # closed with a non-flat wall cap (no clean flat cut existed)


@dataclass
class Domain:
    surface: "object"                         # closed vtkPolyData, cell array 'PatchId'
    patches: List[Dict]
    cuts: List[Cut]
    side_branches: List[Dict]
    route: Route
    checks: Dict
    warnings: List[str]
    trimmed_route: Optional[Dict] = None


def _unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def _tangent_at(P: np.ndarray, i: int, half_window_mm: float = 1.5) -> np.ndarray:
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    lo = np.searchsorted(s, s[i] - half_window_mm)
    hi = min(len(P) - 1, np.searchsorted(s, s[i] + half_window_mm))
    lo = min(lo, i)
    if hi == lo:
        hi = min(len(P) - 1, lo + 1)
        lo = max(0, hi - 1)
    return _unit(P[hi] - P[lo])


def _branch_polyline_from(g: VesselGraph, eid: int, junction: int):
    e = g.edges[eid]
    if e.a == junction:
        return e.pts, e.radius, (e.radius_mis if e.radius_mis is not None else e.radius)
    return e.pts[::-1], e.radius[::-1], (e.radius_mis[::-1] if e.radius_mis is not None else e.radius[::-1])


def _crop_surface(surface, centers: np.ndarray, reach: np.ndarray):
    """Keep only triangles whose vertices are near the domain centrelines (speed)."""
    import vtk
    from scipy.spatial import cKDTree
    from vtk.util import numpy_support as ns

    P = ns.vtk_to_numpy(surface.GetPoints().GetData())
    # a vertex is kept if it is within reach of ANY centreline point: next to a thin branch the nearest centreline
    # point can belong to that branch although the vertex is part of the big parent vessel's wall
    vt = cKDTree(P)
    centers = np.asarray(centers, float)
    reach = np.asarray(reach, float)
    keep_pt = np.zeros(len(P), bool)
    # thin out centreline points whose reach balls overlap a lot (speed), never dropping coverage
    sel, last = [], None
    for i in range(len(centers)):
        if last is None or np.linalg.norm(centers[i] - centers[last]) > 0.25 * min(reach[i], reach[last]):
            sel.append(i)
            last = i
    sel = np.array(sorted(set(sel) | {len(centers) - 1}))
    for lst in vt.query_ball_point(centers[sel], reach[sel]):
        if lst:
            keep_pt[lst] = True
    ids = vtk.vtkIdTypeArray()
    polys = ns.vtk_to_numpy(surface.GetPolys().GetData()).reshape(-1, 4)[:, 1:]
    keep_cell = np.all(keep_pt[polys], axis=1)
    sel = np.flatnonzero(keep_cell)
    for c in sel:
        ids.InsertNextValue(int(c))
    node = vtk.vtkSelectionNode()
    node.SetFieldType(vtk.vtkSelectionNode.CELL)
    node.SetContentType(vtk.vtkSelectionNode.INDICES)
    node.SetSelectionList(ids)
    selection = vtk.vtkSelection()
    selection.AddNode(node)
    ex = vtk.vtkExtractSelection()
    ex.SetInputData(0, surface)
    ex.SetInputData(1, selection)
    ex.Update()
    gf = vtk.vtkGeometryFilter()
    gf.SetInputData(ex.GetOutput())
    gf.Update()
    out = vtk.vtkPolyData()
    out.DeepCopy(gf.GetOutput())
    return out


def _local_clip(pd, cut: Cut, height: float, cyl_radius: float):
    """Remove the part of the surface just beyond the cut plane, inside a cylinder around the vessel."""
    import vtk

    n = _unit(cut.normal)
    plane_beyond = vtk.vtkPlane()  # negative when BEYOND the cut
    plane_beyond.SetOrigin(*cut.origin)
    plane_beyond.SetNormal(*(-n))
    far = vtk.vtkPlane()           # negative when closer than `height` beyond the cut
    far.SetOrigin(*(cut.origin + height * n))
    far.SetNormal(*n)
    cyl = vtk.vtkCylinder()
    cyl.SetCenter(*cut.origin)
    cyl.SetAxis(*n)
    cyl.SetRadius(cyl_radius)
    region = vtk.vtkImplicitBoolean()
    region.SetOperationTypeToIntersection()  # max(): inside all three
    region.AddFunction(plane_beyond)
    region.AddFunction(far)
    region.AddFunction(cyl)
    clip = vtk.vtkClipPolyData()
    clip.SetInputData(pd)
    clip.SetClipFunction(region)
    clip.SetValue(0.0)
    clip.GenerateClippedOutputOff()
    clip.Update()  # keeps region > 0 = outside the removal zone
    tri = vtk.vtkTriangleFilter()  # clipping can leave quads: keep everything triangles
    tri.SetInputConnection(clip.GetOutputPort())
    tri.Update()
    out = vtk.vtkPolyData()
    out.DeepCopy(tri.GetOutput())
    return out


def _snap_openings_to_planes(dom, cuts, tol: float = 0.5):
    """Where a clip ran close to the corner of its removal cylinder, linear interpolation leaves rim points up to a
    few tenths of a millimetre off the cut plane.  Put those rim points exactly onto the plane (they move at most
    ``tol`` mm, only on the rim of that opening), so every opening is truly flat."""
    from scipy.spatial import cKDTree
    from vtk.util import numpy_support as ns

    loops = boundary_loops(dom)
    if not loops or not cuts:
        return dom
    P = ns.vtk_to_numpy(dom.GetPoints().GetData()).astype(np.float64).copy()
    tree = cKDTree(P)
    moved = False
    for L in loops:
        cen = L.mean(0)
        for c in cuts:
            n = _unit(c.normal)
            dev = (L - c.origin) @ n
            if np.linalg.norm(cen - c.origin) < 2.5 * c.radius + 1.0 and 1e-6 < np.max(np.abs(dev)) <= tol:
                d, ids = tree.query(L)
                ids = ids[d < 1e-9]
                P[ids] -= np.outer((P[ids] - c.origin) @ n, n)
                moved = True
                break
    if moved:
        import vtk

        pts = vtk.vtkPoints()
        pts.SetDataTypeToDouble()
        pts.SetData(ns.numpy_to_vtk(P, deep=True))
        dom.SetPoints(pts)
    return dom


def _keep_region_near(pd, point):
    import vtk

    cf = vtk.vtkPolyDataConnectivityFilter()
    cf.SetInputData(pd)
    cf.SetExtractionModeToClosestPointRegion()
    cf.SetClosestPoint(*point)
    cf.Update()
    cl = vtk.vtkCleanPolyData()
    cl.SetInputData(cf.GetOutput())
    cl.Update()
    out = vtk.vtkPolyData()
    out.DeepCopy(cl.GetOutput())
    return out


def boundary_loops(pd) -> List[np.ndarray]:
    """Open boundary loops of a surface as ordered point arrays."""
    import vtk
    from vtk.util import numpy_support as ns

    fe = vtk.vtkFeatureEdges()
    fe.SetInputData(pd)
    fe.BoundaryEdgesOn()
    fe.NonManifoldEdgesOff()
    fe.FeatureEdgesOff()
    fe.ManifoldEdgesOff()
    fe.Update()
    st = vtk.vtkStripper()
    st.SetInputData(fe.GetOutput())
    st.JoinContiguousSegmentsOn()
    st.Update()
    lines = st.GetOutput()
    if lines.GetNumberOfPoints() == 0:
        return []
    P = ns.vtk_to_numpy(lines.GetPoints().GetData())
    loops = []
    ca = lines.GetLines()
    ca.InitTraversal()
    idl = vtk.vtkIdList()
    while ca.GetNextCell(idl):
        ids = [idl.GetId(k) for k in range(idl.GetNumberOfIds())]
        if len(ids) > 2 and ids[0] == ids[-1]:
            ids = ids[:-1]
        loops.append(P[ids])
    return loops


def _loop_metrics(L: np.ndarray, normal: np.ndarray, origin: np.ndarray) -> Dict:
    c = L.mean(axis=0)
    # polygon area via projection onto the plane
    n = _unit(normal)
    a = _unit(np.cross(n, [1, 0, 0]) if abs(n[0]) < 0.9 else np.cross(n, [0, 1, 0]))
    b = np.cross(n, a)
    X = L - c
    u, v = X @ a, X @ b
    area = 0.5 * abs(np.dot(u, np.roll(v, -1)) - np.dot(v, np.roll(u, -1)))
    dist = (L - origin) @ n
    rad = np.hypot(u, v)
    return {"centroid": c, "area": float(area), "planarity": float(np.max(np.abs(dist))),
            "d_eq": float(2 * np.sqrt(area / np.pi)), "d_min": float(2 * rad.min()), "d_max": float(2 * rad.max()),
            "dist_to_origin": float(np.linalg.norm(c - origin))}


def _cap_loop(L: np.ndarray):
    """Triangulate a planar boundary loop (returns vtkPolyData using exactly the loop points)."""
    import vtk

    pts = vtk.vtkPoints()
    pts.SetDataTypeToDouble()  # identical coordinates to the wall boundary -> exact merge, watertight
    for p in L:
        pts.InsertNextPoint(*p)
    poly = vtk.vtkCellArray()
    poly.InsertNextCell(len(L))
    for k in range(len(L)):
        poly.InsertCellPoint(k)
    pd = vtk.vtkPolyData()
    pd.SetPoints(pts)
    pd.SetPolys(poly)
    tri = vtk.vtkTriangleFilter()  # ear-clipping; fine for star-shaped vessel cross-sections
    tri.SetInputData(pd)
    tri.Update()
    out = vtk.vtkPolyData()
    out.DeepCopy(tri.GetOutput())
    return out


def _plane_basis(n):
    n = _unit(n)
    a = _unit(np.cross(n, [1.0, 0, 0]) if abs(n[0]) < 0.9 else np.cross(n, [0, 1.0, 0]))
    return a, np.cross(n, a)


def _section_loops(surface, origin, normal, search_r: float) -> List[np.ndarray]:
    """Closed curves where a plane cuts the surface, only near `origin`."""
    import vtk
    from vtk.util import numpy_support as ns

    sph = vtk.vtkSphere()
    sph.SetCenter(*origin)
    sph.SetRadius(search_r)
    ex = vtk.vtkExtractPolyDataGeometry()
    ex.SetInputData(surface)
    ex.SetImplicitFunction(sph)
    ex.ExtractInsideOn()
    ex.ExtractBoundaryCellsOn()
    pl = vtk.vtkPlane()
    pl.SetOrigin(*origin)
    pl.SetNormal(*_unit(normal))
    ct = vtk.vtkCutter()
    ct.SetInputConnection(ex.GetOutputPort())
    ct.SetCutFunction(pl)
    st = vtk.vtkStripper()
    st.SetInputConnection(ct.GetOutputPort())
    st.JoinContiguousSegmentsOn()
    st.Update()
    out = st.GetOutput()
    if out.GetNumberOfPoints() == 0:
        return []
    P = ns.vtk_to_numpy(out.GetPoints().GetData())
    loops = []
    ca = out.GetLines()
    ca.InitTraversal()
    idl = vtk.vtkIdList()
    while ca.GetNextCell(idl):
        ids = [idl.GetId(k) for k in range(idl.GetNumberOfIds())]
        if len(ids) >= 4:
            loops.append(P[ids])
    return loops


def _inside_2d(px, py, X, Y) -> bool:
    inside = False
    n = len(X)
    j = n - 1
    for i in range(n):
        if ((Y[i] > py) != (Y[j] > py)) and (px < (X[j] - X[i]) * (py - Y[i]) / ((Y[j] - Y[i]) or 1e-12) + X[i]):
            inside = not inside
        j = i
    return inside


def clean_section(surface, origin, normal, r_expected: float):
    """Is a flat cut here clean?  Returns (ok, info).  Clean = the centreline point lies inside one closed
    section curve, that curve is roughly the expected vessel size, and no other part of the surface comes
    within reach of it in this plane (so the cut cannot slice a neighbouring wall)."""
    search = max(4.0 * r_expected, r_expected + 6.0)
    loops = _section_loops(surface, origin, normal, search)
    a, b = _plane_basis(normal)
    mine, others = None, []
    for L in loops:
        X = (L - origin) @ a
        Y = (L - origin) @ b
        closed = np.linalg.norm(L[0] - L[-1]) < 1e-6 or len(L) > 6
        if mine is None and closed and _inside_2d(0.0, 0.0, X, Y):
            mine = L
        else:
            others.append(L)
    if mine is None:
        return False, {"why": "centreline point not inside a closed vessel section here"}
    rad = np.linalg.norm(mine - origin, axis=1)
    rmax = float(rad.max())
    dmin_other = min([float(np.linalg.norm(o - origin, axis=1).min()) for o in others], default=np.inf)
    m = _loop_metrics(mine, normal, origin)
    ratio = m["area"] / max(np.pi * r_expected ** 2, 1e-9)
    if np.linalg.norm(mine[0] - mine[-1]) > 1e-3 and len(mine) < 8:
        return False, {"why": "section curve is not closed"}
    if rmax + 0.2 >= dmin_other:
        return False, {"why": f"another wall is {dmin_other:.1f} mm away in this plane (section reaches {rmax:.1f} mm)"}
    if not (0.3 <= ratio <= 3.0):
        return False, {"why": f"section area is {ratio:.2f}x the expected vessel size"}
    if rmax > 3.0 * max(r_expected, 0.5) + 1.0:
        return False, {"why": "section is much wider than the vessel (still inside the main vessel)"}
    return True, {"rmax": rmax, "clip_radius": min(rmax + 0.6 * max(0.2, dmin_other - rmax), rmax + 2.0) if np.isfinite(dmin_other) else rmax + 1.0,
                  "area": m["area"], "d_eq": m["d_eq"]}


def _search_clean(surface, P, s, r, i_start, direction, max_mm, step_mm, normal_sign=+1):
    """Walk along a polyline from index i_start (direction +1/-1) until a flat cut there is clean."""
    s0 = s[i_start]
    last = None
    i = i_start
    while 0 < i < len(P) - 1 and abs(s[i] - s0) <= max_mm + 1e-9:
        t = _tangent_at(P, i, 1.0)
        n = normal_sign * t
        ok, info = clean_section(surface, P[i], n, float(r[i]))
        if ok:
            return i, n, info, last
        last = info.get("why")
        target = s[i] + direction * step_mm
        j = int(np.searchsorted(s, target)) if direction > 0 else int(np.searchsorted(s, target, side="right")) - 1
        if j == i:
            j = i + direction
        i = j
    return None, None, None, last


def _cap_nonplanar(L: np.ndarray):
    """Close a non-flat opening: triangulate its outline as seen from its best-fit plane (uses the loop points)."""
    import vtk

    c = L.mean(0)
    _, _, vt = np.linalg.svd(L - c)
    n = vt[2]
    a, b = _plane_basis(n)
    X, Y = (L - c) @ a, (L - c) @ b
    pts = vtk.vtkPoints()
    pts.SetDataTypeToDouble()
    for x, y in zip(X, Y):
        pts.InsertNextPoint(float(x), float(y), 0.0)
    poly = vtk.vtkCellArray()
    poly.InsertNextCell(len(L))
    for k in range(len(L)):
        poly.InsertCellPoint(k)
    pd = vtk.vtkPolyData()
    pd.SetPoints(pts)
    pd.SetPolys(poly)
    tri = vtk.vtkTriangleFilter()
    tri.SetInputData(pd)
    tri.Update()
    out = vtk.vtkPolyData()
    out.DeepCopy(tri.GetOutput())
    P3 = vtk.vtkPoints()
    P3.SetDataTypeToDouble()
    for p in L:
        P3.InsertNextPoint(*p)
    out.SetPoints(P3)  # same point order -> real 3D loop points
    return out


def _remove_branch_beyond(pd, branch_Q, branch_sq, branch_R, u_from, all_centers, all_owner, owner_id):
    """Remove the surface of one branch beyond arc length u_from (only the branch's own tube)."""
    import vtk
    from scipy.spatial import cKDTree
    from vtk.util import numpy_support as ns

    V = ns.vtk_to_numpy(pd.GetPoints().GetData()).astype(np.float64)
    d, j = cKDTree(all_centers).query(V)
    mine = all_owner[j] == owner_id
    tq = cKDTree(branch_Q)
    db, jb = tq.query(V)
    remove = mine & (branch_sq[jb] >= u_from) & (db <= 1.6 * branch_R[jb] + 0.5)
    sc = np.where(remove, 1.0, -1.0)
    arr = ns.numpy_to_vtk(sc, deep=True)
    arr.SetName("remove")
    q = vtk.vtkPolyData()
    q.DeepCopy(pd)
    q.GetPointData().SetScalars(arr)
    clip = vtk.vtkClipPolyData()
    clip.SetInputData(q)
    clip.SetValue(0.0)
    clip.InsideOutOn()   # keep scalar < 0
    clip.Update()
    tri = vtk.vtkTriangleFilter()
    tri.SetInputConnection(clip.GetOutputPort())
    tri.Update()
    out = vtk.vtkPolyData()
    out.DeepCopy(tri.GetOutput())
    out.GetPointData().RemoveArray("remove")
    return out


def plan_cuts(g: VesselGraph, route: Route, surface, stub_mm: float = 1.0, stub_boundary: str = "wall",
              per_branch: Optional[Dict[int, Dict]] = None, clearance_factor: float = 1.0):
    """Decide where every cut goes, checking each one geometrically on the surface before cutting."""
    per_branch = per_branch or {}
    warnings: List[str] = []
    P, s = route.pts, route.s
    R = route.radius
    cuts: List[Cut] = []
    # --- path ends: clean flat cut at the clicked place, or the nearest clean place further inside the path ---
    for key, i0, direction in (("start", 0, +1), ("end", len(P) - 1, -1)):
        sign = -1 if key == "start" else +1
        i_try = min(max(i0, 1), len(P) - 2)
        max_move = max(3.0 * float(R[i_try]), 5.0)
        i, n, info, why = _search_clean(surface, P, s, R, i_try, direction, max_move, max(0.25, 0.2 * float(R[i_try])), sign)
        c = Cut(key, "path_end", P[i_try].copy(), sign * _tangent_at(P, i_try), float(R[i_try]),
                int(route.point_edge[i_try]) if route.point_edge is not None else -1)
        if i is not None:
            c.origin, c.normal, c.radius, c.clip_radius, c.clean = P[i].copy(), n, float(R[i]), info["clip_radius"], True
            c.edge_id = int(route.point_edge[i]) if route.point_edge is not None else -1
            moved = abs(s[i] - s[i_try])
            if moved > 0.3:
                c.notes.append(f"moved {moved:.1f} mm into the path: a flat cut at the clicked point was not clean ({why})")
        else:
            c.notes.append(f"no clean flat cut within {max_move:.0f} mm of the clicked point ({why}) - choose a point further from branch points")
        cuts.append(c)
    # --- side branches ---
    branches: List[Dict] = []
    route_edge_ids = {eid for eid, _ in route.edges}
    from scipy.spatial import cKDTree

    rtree = cKDTree(P)
    rmis_route = route.radius_mis if route.radius_mis is not None else route.radius
    for nid in route.node_ids:
        k_j = int(np.argmin(np.linalg.norm(P - g.nodes[nid].pos, axis=1)))
        for eid in g.incident(nid):
            if eid in route_edge_ids:
                continue
            e = g.edges[eid]
            if e.a == e.b:
                continue
            Q, RQ, RM = _branch_polyline_from(g, eid, nid)
            sq = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))])
            # ostium = where the branch leaves the main vessel: outside the main vessel's inscribed sphere AND
            # the branch's own (small) radius reached
            d, j = rtree.query(Q)
            # parent radius just outside this branch's opening zone (both sides), robust against the flare
            r_b0 = float(np.median(RQ[:max(2, len(RQ) // 4)]))
            zone = np.abs(s - s[k_j])
            near_zone = (zone > r_b0 + float(R[k_j]) * 0.5) & (zone < 3.0 * float(R[k_j]) + r_b0)
            R_par = float(np.median(R[near_zone])) if near_zone.sum() >= 3 else float(R[k_j])
            # ostium = first point where the branch centreline is outside the parent's wall (geometric exit).
            # Parent radius: robust value next to the opening, or the local radius where the parent itself is much
            # wider there (aneurysm sac).  Distance to the parent's local AXIS when the parent runs straight (right at
            # the junction the centreline is pulled toward the branch), else to the parent centreline.
            R_loc = route.radius[j]
            R_ref = np.where(R_loc > 1.5 * R_par, R_loc, R_par)
            d_ax = None
            if near_zone.sum() >= 6 and float(R[k_j]) <= 1.5 * R_par:
                X = P[near_zone]
                c0 = X.mean(0)
                w_, v_ = np.linalg.eigh(np.cov((X - c0).T))
                ua = v_[:, -1]
                if w_[-1] > 4.0 * max(w_[-2], 1e-9):          # the points really form a line (parent runs straight)
                    Y = Q - c0
                    d_ax = np.linalg.norm(Y - np.outer(Y @ ua, ua), axis=1)
            leaves = (d_ax if d_ax is not None else d) > np.maximum(R_ref, rmis_route[j])
            if not leaves.any():
                # never leaves the parent's lumen: a strand of the centreline inside a wide lumen (aneurysm sac),
                # not a separate vessel - it stays part of the lumen, nothing to cut
                branches.append({"edge_id": eid, "junction_node": nid, "name": e.name or f"branch {eid}",
                                 "name_source": e.name_source or "ID", "system": e.system, "boundary": "none",
                                 "stub_requested_mm": float(per_branch.get(eid, {}).get("stub_mm", stub_mm)),
                                 "stub_actual_mm": None, "angle_to_path_deg": None,
                                 "distance_along_path_mm": round(float(s[k_j]), 2),
                                 "notes": ["lies entirely inside the main vessel's lumen (e.g. an aneurysm sac): not a "
                                           "separate vessel, left as part of the lumen - no cut"], "cut": None,
                                 "inside_parent": True})
                continue
            k0 = int(np.argmax(leaves))
            r_typ = float(np.median(RQ[k0:])) if len(RQ) - k0 >= 3 else float(np.median(RQ))
            u0 = float(sq[k0])
            opts = per_branch.get(eid, {})
            L_req = float(opts.get("stub_mm", stub_mm))
            boundary = opts.get("boundary", stub_boundary)
            far_node = e.other(nid)
            leaves_scan = bool(g.nodes[far_node].at_scan_edge) if far_node in g.nodes else False
            info = {"edge_id": eid, "junction_node": nid, "junction_pos": g.nodes[nid].pos.round(3).tolist(),
                    "distance_along_path_mm": round(float(s[k_j]), 2), "name": e.name or f"branch {eid}",
                    "name_source": e.name_source or "ID", "system": e.system,
                    "ostium_mm_from_junction": round(u0, 2), "ostium_rule": "where the branch centreline crosses "
                    f"the parent wall (parent radius {R_par:.2f} mm next to the opening)",
                    "stub_requested_mm": L_req, "boundary": boundary, "leaves_scan": leaves_scan,
                    "notes": [], "cut": None}
            k_far = int(np.searchsorted(sq, u0 + max(5.0, 4 * float(RQ[min(k0, len(RQ) - 1)]))))
            k_far = min(max(k_far, k0 + 1), len(Q) - 1)
            tb = _unit(Q[k_far] - Q[min(k0, len(Q) - 2)])
            tp = _tangent_at(P, k_j)
            info["angle_to_path_deg"] = round(float(np.degrees(np.arccos(np.clip(abs(tb @ tp), 0, 1)))), 1)
            info["diameter_mm"] = round(float(2 * r_typ), 3)
            # put a centreline point exactly at the requested stub length, so the first cut tried is exactly there
            t_req = u0 + L_req
            k_ins = int(np.searchsorted(sq, t_req))
            if 0 < k_ins < len(Q) and sq[k_ins] - t_req > 0.02 and t_req - sq[k_ins - 1] > 0.02:
                f_ = (t_req - sq[k_ins - 1]) / max(sq[k_ins] - sq[k_ins - 1], 1e-9)
                Q = np.insert(Q, k_ins, Q[k_ins - 1] + f_ * (Q[k_ins] - Q[k_ins - 1]), axis=0)
                RQ = np.insert(RQ, k_ins, RQ[k_ins - 1] + f_ * (RQ[k_ins] - RQ[k_ins - 1]))
                RM = np.insert(RM, k_ins, RM[k_ins - 1] + f_ * (RM[k_ins] - RM[k_ins - 1]))
                sq = np.insert(sq, k_ins, t_req)
            k_start = int(np.searchsorted(sq, t_req - 1e-9))
            if k_start >= len(Q) - 1 and leaves_scan:
                # the branch is cut by the scan border before the requested length: cut it flat before the border
                # (the flat face the scan border leaves must not become 'wall' in a CFD model)
                k_try = max(k0 + 1, len(Q) - 2)
                kc, n, cinfo, why = _search_clean(surface, Q, sq, RQ, k_try, -1, max(float(sq[-1] - u0), 0.5),
                                                  max(0.25, 0.2 * float(RQ[k_try])), +1)
                if kc is not None and sq[kc] > u0:
                    c = Cut(f"stub_{eid}_at_{nid}", "stub", Q[kc].copy(), n, float(RQ[kc]), eid, boundary, L_req,
                            float(sq[kc] - u0), clip_radius=cinfo["clip_radius"], clean=True)
                    info["notes"].append(f"branch leaves the scanned volume {sq[-1] - u0:.1f} mm after its opening: "
                                         f"stub shortened to {c.actual_mm:.2f} mm (cut before the scan border)")
                    info["cut"] = c.key
                    info["stub_actual_mm"] = round(c.actual_mm, 2)
                    info["diameter_at_cut_mm"] = round(2 * c.radius, 3)
                    cuts.append(c)
                else:
                    info["stub_actual_mm"] = round(float(sq[-1] - u0), 2)
                    info["notes"].append("BRANCH LEAVES THE SCAN right after its opening and no clean flat cut fits "
                                         "before the border: its scan-border face would be a wall here - choose another "
                                         "path or a scan that covers this branch")
                    info["unresolved"] = True
                branches.append(info)
                continue
            if k_start >= len(Q) - 1:
                info["stub_actual_mm"] = round(float(sq[-1] - u0), 2)
                info["notes"].append("branch ends before the requested stub length - kept whole (its natural end)")
                branches.append(info)
                continue
            k_start = max(k_start, 1)
            kc, n, cinfo, why = _search_clean(surface, Q, sq, RQ, k_start, +1, float(sq[-1]),
                                              max(0.25, 0.2 * float(RQ[k_start])), +1)
            if kc is None:
                info["notes"].append(f"NO CLEAN FLAT CUT anywhere on this branch ({why}). The domain will not be "
                                     "watertight here. Pick a path that avoids this branch point, or remove this "
                                     "branch / fix the vessel model here in the Segment Editor, then rebuild.")
                c = Cut(f"stub_{eid}_at_{nid}", "stub", Q[k_start].copy(), _tangent_at(Q, k_start, 1.0),
                        float(RQ[k_start]), eid, boundary, L_req, float(sq[k_start] - u0))
            else:
                c = Cut(f"stub_{eid}_at_{nid}", "stub", Q[kc].copy(), n, float(RQ[kc]), eid, boundary, L_req,
                        float(sq[kc] - u0), clip_radius=cinfo["clip_radius"], clean=True)
                if c.actual_mm > L_req + 0.3:
                    info["notes"].append(
                        f"stub lengthened from {L_req:g} to {c.actual_mm:.2f} mm: closer to the main vessel a flat cut "
                        f"is not clean ({why}); branch leaves at {info['angle_to_path_deg']} deg")
            info["cut"] = c.key
            info["stub_actual_mm"] = round(c.actual_mm, 2)
            info["diameter_at_cut_mm"] = round(2 * c.radius, 3)
            info["diameter_inscribed_at_cut_mm"] = round(float(2 * RM[min(int(np.argmin(np.linalg.norm(Q - c.origin, axis=1))), len(RM) - 1)]), 3)
            info["_Q"], info["_sq"], info["_u0"], info["_R"] = Q, sq, u0, RQ
            cuts.append(c)
            branches.append(info)
    return cuts, branches, warnings


def extract_domain(g: VesselGraph, surface, route: Route, stub_mm: float = 1.0, stub_boundary: str = "wall",
                   per_branch: Optional[Dict[int, Dict]] = None) -> Domain:
    """Build the closed CFD domain for ``route``."""
    import vtk

    # work only on the part of the surface around the path and the whole of each side branch
    centers = [route.pts]
    reach = [np.maximum(2.5 * route.radius, route.radius + 3.0)]
    route_edge_ids = {eid for eid, _ in route.edges}
    for nid in route.node_ids:
        heartbeat.tick()
        for eid in g.incident(nid):
            if eid not in route_edge_ids:
                e = g.edges[eid]
                centers.append(e.pts)
                reach.append(np.maximum(2.5 * e.radius, e.radius + 3.0))
    work = _crop_surface(surface, np.vstack(centers), np.concatenate(reach))
    cuts, branches, warnings = plan_cuts(g, route, work, stub_mm, stub_boundary, per_branch)
    mid = route.pts[len(route.pts) // 2]
    pd = work
    for c in cuts:
        heartbeat.tick()
        if c.fallback or not c.clean:
            # a cut that is not clean is NOT applied: cutting there would slice into the main vessel or a neighbour.
            # The branch stays attached and is reported (the domain is then marked not ready).
            continue
        h = 2.5 * c.radius + 2.0
        rc = c.clip_radius if c.clip_radius else 1.6 * c.radius + 1.0
        pd = _local_clip(pd, c, h, rc)
    fb = [c for c in cuts if c.fallback]
    if fb:
        allc, owner = [route.pts], [np.full(len(route.pts), -1)]
        geo = {}
        for k, b in enumerate(branches):
            if b.get("_Q") is None:
                continue
            allc.append(b["_Q"])
            owner.append(np.full(len(b["_Q"]), k))
            geo[b["cut"]] = (k, b)
        allc = np.vstack(allc)
        owner = np.concatenate(owner)
        for c in fb:
            k, b = geo[c.key]
            pd = _remove_branch_beyond(pd, b["_Q"], b["_sq"], b["_R"], b["_u0"] + c.requested_mm, allc, owner, k)
    dom = _keep_region_near(pd, mid)
    dom = _snap_openings_to_planes(dom, [c for c in cuts if c.clean and not c.fallback])
    loops = boundary_loops(dom)
    assigned: Dict[str, List[Dict]] = {c.key: [] for c in cuts}
    stray = []
    for L in loops:
        best, bd = None, np.inf
        for c in cuts:
            if c.fallback:
                continue
            d = float(np.max(np.abs((L - c.origin) @ _unit(c.normal))))
            dc = float(np.linalg.norm(L.mean(0) - c.origin))
            if d < 0.05 and dc < 2.5 * c.radius + 1.0 and d < bd:
                best, bd = c, d
        if best is None:
            # a non-flat opening left by a fallback branch removal?
            for c in fb:
                b = next(b for b in branches if b.get("cut") == c.key)
                dq = float(np.min(np.linalg.norm(b["_Q"] - L.mean(0), axis=1)))
                if dq < 2.0 * float(np.max(b["_R"])) + 3.0 and dq < bd:
                    best, bd = c, dq
            if best is None:
                stray.append(L)
                continue
            m = _loop_metrics(L, L.mean(0) - best.origin if False else best.normal, L.mean(0))
            m["points"] = L
            m["nonplanar"] = True
            assigned[best.key].append(m)
        else:
            m = _loop_metrics(L, best.normal, best.origin)
            m["points"] = L
            assigned[best.key].append(m)
    checks: Dict = {"cuts_planned_clean": int(sum(c.clean for c in cuts)), "cuts_total": len(cuts)}
    app = vtk.vtkAppendPolyData()
    wall = vtk.vtkPolyData()
    wall.DeepCopy(dom)
    pid = vtk.vtkIntArray()
    pid.SetName("PatchId")
    pid.SetNumberOfTuples(wall.GetNumberOfCells())
    pid.Fill(0)
    wall.GetCellData().AddArray(pid)
    app.AddInputData(wall)
    patches = [{"id": 0, "name": "wall", "type": "wall", "cut": None}]
    problems = []
    unapplied = [c for c in cuts if not c.clean and not c.fallback]
    for c in cuts:
        ms = assigned.get(c.key, [])
        if c in unapplied:
            continue                      # judged below, once we know whether the domain is still closed
        if len(ms) != 1:
            problems.append(f"cut '{c.key}' produced {len(ms)} openings instead of 1")
            continue
        m = ms[0]
        ratio = m["area"] / max(np.pi * c.radius ** 2, 1e-9)
        if not c.fallback and not (0.3 <= ratio <= 3.0):
            problems.append(f"cut '{c.key}': opening area is {ratio:.2f}x what the vessel size predicts (bad cut)")
        cap = _cap_nonplanar(m["points"]) if m.get("nonplanar") else _cap_loop(m["points"])
        k = len(patches)
        arr = vtk.vtkIntArray()
        arr.SetName("PatchId")
        arr.SetNumberOfTuples(cap.GetNumberOfCells())
        arr.Fill(k)
        cap.GetCellData().AddArray(arr)
        app.AddInputData(cap)
        exp_area = np.pi * c.radius ** 2
        patches.append({"id": k, "name": c.key, "type": "wall" if c.boundary == "wall" else "opening", "cut": c.key,
                        "edge_id": c.edge_id, "area_mm2": round(m["area"], 4), "diameter_equivalent_mm": round(m["d_eq"], 4),
                        "diameter_min_mm": round(m["d_min"], 4), "diameter_max_mm": round(m["d_max"], 4),
                        "centroid_lps_mm": m["centroid"].round(4).tolist(), "normal_out": _unit(c.normal).round(5).tolist(),
                        "planarity_mm": round(m["planarity"], 5), "flat": not m.get("nonplanar", False),
                        "area_vs_centerline_estimate": round(m["area"] / exp_area, 3) if exp_area > 0 else None,
                        "notes": list(c.notes)})
    if stray:
        problems.append(f"{len(stray)} unexpected opening(s) remained - the surface near a cut is not clean")
    app.Update()
    cl = vtk.vtkCleanPolyData()
    cl.SetInputConnection(app.GetOutputPort())
    cl.PointMergingOn()
    cl.SetTolerance(0.0)
    cl.Update()
    nm = vtk.vtkPolyDataNormals()
    nm.SetInputConnection(cl.GetOutputPort())
    nm.ConsistencyOn()
    nm.AutoOrientNormalsOn()
    nm.SplittingOff()
    nm.Update()
    closed = vtk.vtkPolyData()
    closed.DeepCopy(nm.GetOutput())
    from . import checks as chk

    checks.update(chk.closed_surface_checks(closed))
    checks["problems"] = problems
    if checks.get("self_intersecting_pairs") == -1:
        warnings.append("the self-intersection check was skipped (mesh too large for it); run your CFD mesher's "
                        "surface check on this STL")
    closed_ok = bool(checks.get("watertight")) and checks.get("pieces") == 1 and not stray
    for c in unapplied:
        b = next((x for x in branches if x.get("cut") == c.key), None)
        bname = b["name"] if b else c.key
        if closed_ok:
            msg = (f"branch '{bname}' kept WHOLE: no clean flat cut fits near the main vessel (typical where a branch "
                   "leaves an aneurysm sac or runs against a neighbour). It ends inside the domain, so the domain is "
                   "still closed; its end is wall")
            warnings.append(msg)
            if b is not None:
                b["notes"].append("kept whole (no clean flat cut possible); the domain stays closed")
                b["kept_whole"] = True
        else:
            problems.append(f"cut '{c.key}' could not be placed cleanly and the branch '{bname}' is still open: "
                            + "; ".join(c.notes))
    checks["non_flat_wall_closures"] = sum(1 for c in cuts if c.fallback and len(assigned.get(c.key, [])) == 1)
    for b in branches:
        if b.get("unresolved"):
            problems.append(f"branch '{b['name']}' leaves the scan right at its opening - its scan-border face would "
                            "be wall in the CFD model")
    checks["ok"] = bool(checks.get("ok") and not problems)
    for b in branches:
        for k in ("_Q", "_sq", "_u0", "_R"):
            b.pop(k, None)
    return Domain(closed, patches, cuts, branches, route, checks, warnings + problems)
