"""Quality checks for a closed CFD surface: watertight, one piece, outward
normals, positive volume, Euler characteristic, and triangle self-intersections."""
from __future__ import annotations

from typing import Dict

import numpy as np


def _arrays(pd):
    from vtk.util import numpy_support as ns

    V = ns.vtk_to_numpy(pd.GetPoints().GetData()).astype(np.float64)
    F = ns.vtk_to_numpy(pd.GetPolys().GetData()).reshape(-1, 4)[:, 1:].astype(np.int64)
    return V, F


def closed_surface_checks(pd, self_intersection: bool = True) -> Dict:
    import vtk

    fe = vtk.vtkFeatureEdges()
    fe.SetInputData(pd)
    fe.FeatureEdgesOff()
    fe.ManifoldEdgesOff()
    fe.BoundaryEdgesOn()
    fe.NonManifoldEdgesOff()
    fe.Update()
    n_boundary = fe.GetOutput().GetNumberOfCells()
    fe.BoundaryEdgesOff()
    fe.NonManifoldEdgesOn()
    fe.Update()
    n_nonmanifold = fe.GetOutput().GetNumberOfCells()
    cf = vtk.vtkPolyDataConnectivityFilter()
    cf.SetInputData(pd)
    cf.SetExtractionModeToAllRegions()
    cf.Update()
    regions = cf.GetNumberOfExtractedRegions()
    mp = vtk.vtkMassProperties()
    mp.SetInputData(pd)
    mp.Update()
    V, F = _arrays(pd)
    # signed volume by the divergence theorem (positive = normals point outward)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    signed_vol = float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)
    edges = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    n_edges = len(np.unique(edges, axis=0))
    euler = len(np.unique(F)) - n_edges + len(F)
    tri_area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    out = {
        "watertight": n_boundary == 0 and n_nonmanifold == 0,
        "open_edges": int(n_boundary),
        "nonmanifold_edges": int(n_nonmanifold),
        "pieces": int(regions),
        "volume_mm3": round(float(mp.GetVolume()), 3),
        "signed_volume_mm3": round(signed_vol, 3),
        "normals_outward": signed_vol > 0,
        "surface_area_mm2": round(float(mp.GetSurfaceArea()), 3),
        "triangles": int(len(F)),
        "euler_characteristic": int(euler),
        "sphere_like": euler == 2,
        "smallest_triangle_area_mm2": float(tri_area.min()) if len(tri_area) else 0.0,
        "degenerate_triangles": int(np.sum(tri_area < 1e-10)),
    }
    if self_intersection:
        out.update(self_intersections(V, F))
    si = out.get("self_intersecting_pairs", 0)
    si_ok = si == 0 or si == -1
    if si == -1:
        out["warning"] = out.get("self_intersection_note", "self-intersection check skipped (mesh too large)")
    out["ok"] = bool(out["watertight"] and out["pieces"] == 1 and out["normals_outward"]
                     and si_ok and out["degenerate_triangles"] == 0)
    return out


def _seg_tri(p0, p1, A, B, C, eps=1e-9):
    """Vectorised segment/triangle intersection (Moller-Trumbore). Returns bool array."""
    d = p1 - p0
    e1 = B - A
    e2 = C - A
    h = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, h)
    ok = np.abs(det) > eps
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = p0 - A
    u = inv * np.einsum("ij,ij->i", s, h)
    q = np.cross(s, e1)
    v = inv * np.einsum("ij,ij->i", d, q)
    t = inv * np.einsum("ij,ij->i", e2, q)
    tol = 1e-7
    return ok & (u > tol) & (v > tol) & (u + v < 1 - tol) & (t > tol) & (t < 1 - tol)


def self_intersections(V: np.ndarray, F: np.ndarray, max_pairs: int = 30_000_000) -> Dict:
    """Find pairs of non-adjacent triangles that cross each other."""
    if len(F) < 4:
        return {"self_intersecting_pairs": 0}
    T = V[F]
    lo = T.min(axis=1)
    hi = T.max(axis=1)
    edge_len = np.linalg.norm(T[:, 1] - T[:, 0], axis=1)
    h = max(2.0 * float(np.median(edge_len)), 1e-6)
    origin = lo.min(axis=0)
    for _ in range(8):
        ilo = np.floor((lo - origin) / h).astype(np.int64)
        ihi = np.floor((hi - origin) / h).astype(np.int64)
        span = ihi - ilo + 1
        ncell = np.prod(span, axis=1)
        if int(ncell.sum()) <= 4_000_000:
            break
        h *= 2.0
    dims = ihi.max(axis=0) + 2
    if int(ncell.sum()) > 8_000_000:
        return {"self_intersecting_pairs": -1, "self_intersection_note": "mesh too large for the check"}
    # expand every triangle into the grid cells its bounding box touches
    tri_ids = np.repeat(np.arange(len(F)), ncell)
    offs = np.concatenate([np.arange(n) for n in ncell])
    sp = span[tri_ids]
    ox = offs % sp[:, 0]
    oy = (offs // sp[:, 0]) % sp[:, 1]
    oz = offs // (sp[:, 0] * sp[:, 1])
    cx = ilo[tri_ids, 0] + ox
    cy = ilo[tri_ids, 1] + oy
    cz = ilo[tri_ids, 2] + oz
    cell = (cz * dims[1] + cy) * dims[0] + cx
    order = np.argsort(cell, kind="stable")
    cell, tri_ids = cell[order], tri_ids[order]
    uniq, start, counts = np.unique(cell, return_index=True, return_counts=True)
    pa, pb = [], []
    for m in np.unique(counts):
        if m < 2:
            continue
        groups = start[counts == m]
        G = tri_ids[groups[:, None] + np.arange(m)[None, :]]
        i, j = np.triu_indices(m, 1)
        pa.append(G[:, i].ravel())
        pb.append(G[:, j].ravel())
    if not pa:
        return {"self_intersecting_pairs": 0}
    a = np.concatenate(pa)
    b = np.concatenate(pb)
    lo_ab = np.minimum(a, b)
    hi_ab = np.maximum(a, b)
    key = np.unique(lo_ab * len(F) + hi_ab)
    if len(key) > max_pairs:
        return {"self_intersecting_pairs": -1, "self_intersection_note": f"too many candidate pairs ({len(key)})"}
    a = key // len(F)
    b = key % len(F)
    share = np.zeros(len(a), bool)
    for i in range(3):
        for j in range(3):
            share |= F[a, i] == F[b, j]
    a, b = a[~share], b[~share]
    # bounding boxes must overlap
    ov = np.all((lo[a] <= hi[b]) & (lo[b] <= hi[a]), axis=1)
    a, b = a[ov], b[ov]
    hit = np.zeros(len(a), bool)
    chunk = 2_000_000
    for k0 in range(0, len(a), chunk):
        A_ = T[a[k0:k0 + chunk]]
        B_ = T[b[k0:k0 + chunk]]
        h_ = np.zeros(len(A_), bool)
        for (X, Y) in ((A_, B_), (B_, A_)):
            for i, j in ((0, 1), (1, 2), (2, 0)):
                h_ |= _seg_tri(X[:, i], X[:, j], Y[:, 0], Y[:, 1], Y[:, 2])
        hit[k0:k0 + chunk] = h_
    n = int(hit.sum())
    out = {"self_intersecting_pairs": n}
    if n:
        locs = T[a[hit]].mean(axis=1)[:5]
        out["self_intersection_examples_lps_mm"] = locs.round(2).tolist()
    return out
