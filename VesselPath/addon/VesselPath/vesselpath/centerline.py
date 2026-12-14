"""Centrelines of every vessel in the mask, as a network with radius.

Method: thin the vessel mask to a one-voxel-wide skeleton (keeps loops and
every branch, small or large), convert it to a network, remove "spurs" (tiny
bumps of the surface that are not real branches), smooth the centrelines, and
measure the radius at every point against the 3D surface: the main radius is the
area-equivalent radius of the cross-section (24 directions); the largest sphere that
fits (maximum inscribed sphere, as in VMTK) is kept as radius_mis.  Then mark how well
the scan resolves each vessel (annotate_resolution).
"""
from __future__ import annotations
from . import heartbeat

from typing import Callable, Dict, List, Optional

import numpy as np

from .graph import VesselGraph

_OFFS = np.array([(dz, dy, dx) for dz in (-1, 0, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                  if (dz, dy, dx) != (0, 0, 0)])


def _rotation(axis, deg: float) -> np.ndarray:
    a = np.asarray(axis, float)
    a /= np.linalg.norm(a)
    t = np.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


_GRID_TURN = _rotation((1.0, 2.0, 3.0), 9.0)


_ISO_SLAB_VOXELS = 2e7   # voxels per slab in _isotropic_mask's filters (memory only; any value gives the same result)


def _isotropic_mask(mask_img, iso: Optional[float]):
    """Resample a binary mask to cube-shaped voxels on a grid turned by 9 degrees (linear interpolation of the 0/1
    mask, threshold 0.5), preserving diagonal 26-connected links within each original vessel component.

    Why turned: the 3-D thinning used for the centrelines (scikit-image, Lee's method) deletes straight pieces that
    run exactly along the grid with an EVEN thickness - completely.  Resampling 1.5 mm slices to 0.74 mm voxels makes
    the thickness of every vessel lying in the slice plane even, so such vessels lost their centrelines.  On a
    slightly turned grid no vessel runs exactly along the grid (checked in the self-test)."""
    import SimpleITK as sitk
    from scipy import ndimage as ndi

    sp = np.array(mask_img.GetSpacing())
    if iso is None:
        iso = float(sp.min())
    D0 = np.array(mask_img.GetDirection()).reshape(3, 3)
    O0 = np.array(mask_img.GetOrigin())
    n0 = np.array(mask_img.GetSize())
    D1 = D0 @ _GRID_TURN
    corners = np.array([[i, j, k] for i in (0, n0[0] - 1) for j in (0, n0[1] - 1) for k in (0, n0[2] - 1)], float)
    C = ((O0 + (D0 @ (corners * sp).T).T) - O0) @ D1
    lo, hi = C.min(0) - iso, C.max(0) + iso
    origin = O0 + D1 @ lo
    size = [int(v) for v in np.ceil((hi - lo) / iso).astype(int) + 1]
    origin_t = tuple(float(v) for v in origin)
    dir_t = tuple(float(v) for v in D1.flatten())

    m_in = sitk.GetArrayViewFromImage(mask_img) > 0
    orig_lab, n_orig = ndi.label(m_in, structure=np.ones((3, 3, 3), dtype=bool))
    f = sitk.Cast(mask_img > 0, sitk.sitkUInt8) * 100
    r = sitk.Resample(f, size, sitk.Transform(), sitk.sitkLinear, origin_t, (iso, iso, iso),
                      dir_t, 0, sitk.sitkUInt8)
    ra = sitk.GetArrayViewFromImage(r)
    m_hi = ra >= 50
    if n_orig > 0:
        # Memory: the cube-voxel grid can hold hundreds of millions of voxels, so the 3x3x3 max/min filters below are
        # worked out in slabs along the first axis (1 voxel of overlap, which is all a 3x3x3 filter needs) and only
        # their yes/no results are kept; component ids use the smallest integer type that holds them. The rule and
        # the result are exactly those of the whole-grid version.
        st26 = np.ones((3, 3, 3), dtype=bool)
        id_t = np.uint16 if n_orig + 1 < 65535 else np.uint32
        sitk_t = sitk.sitkUInt16 if id_t is np.uint16 else sitk.sitkUInt32
        lab_img = sitk.GetImageFromArray(orig_lab.astype(id_t))
        lab_img.CopyInformation(mask_img)
        del orig_lab
        iso_img = sitk.Resample(lab_img, size, sitk.Transform(), sitk.sitkNearestNeighbor, origin_t, (iso, iso, iso),
                                dir_t, 0, sitk_t)
        del lab_img
        iso_id = sitk.GetArrayFromImage(iso_img)
        del iso_img
        nzs = iso_id.shape[0]
        step = max(2, int(_ISO_SLAB_VOXELS // max(1, iso_id.shape[1] * iso_id.shape[2])))

        def slab_minmax(a, z0, z1, empty_as):
            """3x3x3 max and min of a[z0:z1] (zeros replaced by empty_as for the min), from a slab with overlap."""
            lo_, hi_ = max(z0 - 1, 0), min(z1 + 1, nzs)
            blk = a[lo_:hi_]
            mx = ndi.maximum_filter(blk, size=3)[z0 - lo_:z0 - lo_ + (z1 - z0)]
            b2 = blk.copy()
            b2[b2 == 0] = empty_as
            mn = ndi.minimum_filter(b2, size=3)[z0 - lo_:z0 - lo_ + (z1 - z0)]
            return mx, mn

        same_comp = np.zeros(iso_id.shape, bool)
        for z0 in range(0, nzs, step):
            z1 = min(z0 + step, nzs)
            imax, imin = slab_minmax(iso_id, z0, z1, n_orig + 1)
            ii = iso_id[z0:z1]
            same_comp[z0:z1] = (imax > 0) & (imax == imin)
            if n_orig > 1:
                sep_gap = (ii == 0) & (imax > 0) & (imin <= n_orig) & (imax != imin)
                cross = (ii > 0) & (imin < ii)
                m_hi[z0:z1] &= ~sep_gap & ~cross
            del imax, imin
        l_hi, nhi = ndi.label(m_hi, structure=st26)
        if nhi <= n_orig:
            del l_hi
        else:
            lab_t = np.uint16 if nhi + 1 < 65535 else np.uint32
            l_hi = l_hi.astype(lab_t)
            bridge_seed = np.zeros(m_hi.shape, bool)
            for z0 in range(0, nzs, step):
                z1 = min(z0 + step, nzs)
                dmax, dmin = slab_minmax(l_hi, z0, z1, nhi + 1)
                m_lo = (ra[z0:z1] >= 18) & (iso_id[z0:z1] > 0)
                bridge_seed[z0:z1] = m_lo & (dmax > 0) & (dmin <= nhi) & (dmax != dmin) & same_comp[z0:z1]
                del dmax, dmin, m_lo
            if bridge_seed.any():
                # the 2-step dilation only reaches 2 voxels: work in the box around the seeds (+3)
                zz_, yy_, xx_ = np.nonzero(bridge_seed)
                bx = tuple(slice(max(int(v.min()) - 3, 0), int(v.max()) + 4) for v in (zz_, yy_, xx_))
                m_lo_b = (ra[bx] >= 18) & (iso_id[bx] > 0)
                bridge_zone = ndi.binary_dilation(bridge_seed[bx], structure=st26, iterations=2) & m_lo_b & same_comp[bx]
                m_hi[bx] |= bridge_zone
            del l_hi, bridge_seed
        del iso_id, same_comp
    out_img = sitk.GetImageFromArray(m_hi.astype(np.uint8))
    out_img.CopyInformation(r)
    return out_img, iso


class _WallDistance:
    """Distance (mm) from vessel voxels to the nearest non-vessel voxel: exactly ndi.distance_transform_edt(m) * iso,
    but computed only at the points asked for (the centreline voxels).

    Why: a full distance map needs about 12 bytes per voxel of the cube-voxel grid (8 for the distances, more for the
    work arrays); on large scans that grid has hundreds of millions of voxels and ran out of memory.
    Why it is exact: the nearest non-vessel voxel of any vessel voxel always has a vessel voxel as a 6-neighbour (a
    non-vessel voxel without one could step one voxel towards the point and get closer), so the nearest of these
    'shell' voxels, found with a k-d tree, gives the same distance."""

    def __init__(self, m, iso):
        from scipy import ndimage as ndi
        from scipy.spatial import cKDTree
        shell = ndi.binary_dilation(m) & ~m               # 6-connected dilation
        self.tree = cKDTree(np.argwhere(shell))
        self.iso = float(iso)

    def __getitem__(self, idx):
        q = np.stack([np.asarray(i, np.float64) for i in idx], axis=-1)
        d, _ = self.tree.query(q.reshape(-1, 3), workers=-1)
        return (d * self.iso).reshape(q.shape[:-1])


def build_graph(mask_img, surface=None, iso_spacing: Optional[float] = None, min_protrusion_vox: float = 2.0,
                smooth_sigma_vox: float = 1.0, step_mm: Optional[float] = None,
                progress: Optional[Callable[[str], None]] = None) -> VesselGraph:
    import SimpleITK as sitk
    from scipy import ndimage as ndi
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from skimage.morphology import skeletonize

    say = progress or (lambda m: None)
    full_size = np.array(mask_img.GetSize())[::-1]  # z, y, x
    m0 = sitk.GetArrayViewFromImage(mask_img) > 0
    if not m0.any():
        raise ValueError("Empty vessel mask.")
    zz, yy, xx = np.nonzero(m0)
    lo = np.maximum(np.array([zz.min(), yy.min(), xx.min()]) - 2, 0)
    hi = np.minimum(np.array([zz.max(), yy.max(), xx.max()]) + 3, full_size)
    crop = mask_img[int(lo[2]):int(hi[2]), int(lo[1]):int(hi[1]), int(lo[0]):int(hi[0])]
    say("resampling to cube-shaped voxels")
    iso_img, iso = _isotropic_mask(crop, iso_spacing)
    m = sitk.GetArrayFromImage(iso_img).astype(bool)
    m = np.pad(m, 1)
    m = ndi.binary_fill_holes(m)
    say("thinning the vessels to centrelines")
    sk = skeletonize(m)
    sk = sk.astype(bool)
    say("measuring distances to the vessel wall")
    edt = _WallDistance(m, iso)

    D = np.array(iso_img.GetDirection()).reshape(3, 3)
    O = np.array(iso_img.GetOrigin())

    def to_phys(kji):  # padded (k, j, i) -> LPS
        kji = np.asarray(kji, float) - 1.0
        ijk = kji[..., ::-1]
        return (D @ (ijk * iso).T).T + O

    # scan-edge test in the ORIGINAL grid: within 1.5 voxels of the scanned volume's border
    sp0 = np.array(mask_img.GetSpacing())
    lpsM = np.array(mask_img.GetDirection()).reshape(3, 3) @ np.diag(sp0)
    invM = np.linalg.inv(lpsM)
    O0 = np.array(mask_img.GetOrigin())
    size0 = np.array(mask_img.GetSize())

    def at_edge(p):
        ijk = invM @ (np.asarray(p) - O0)
        return bool(np.any(ijk < 1.5) or np.any(ijk > size0 - 2.5))

    say("building the vessel network")
    pts = np.argwhere(sk)
    n = len(pts)
    g = VesselGraph()
    g.meta.update({"centerline_method": "skeleton of the vessel mask (keeps loops), radius = distance to surface",
                   "iso_spacing_mm": iso})
    if n == 0:
        return g
    shape = np.array(sk.shape)
    lin = np.ravel_multi_index(pts.T, shape)
    order = np.argsort(lin)
    lin_sorted = lin[order]
    rows, cols = [], []
    for off in _OFFS:
        q = pts + off
        ok = np.all((q >= 0) & (q < shape), axis=1)
        ql = np.full(n, -1, np.int64)
        ql[ok] = np.ravel_multi_index(q[ok].T, shape)
        pos = np.searchsorted(lin_sorted, ql)
        pos = np.clip(pos, 0, n - 1)
        hit = ok & (lin_sorted[pos] == ql)
        rows.append(np.flatnonzero(hit))
        cols.append(order[pos[hit]])
    rows = np.concatenate(rows)
    cols = np.concatenate(cols)
    A = coo_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=(n, n)).tocsr()
    deg = np.asarray(A.sum(axis=1)).ravel()
    is_j = deg >= 3
    # junction clusters
    Aj = A[is_j][:, is_j]
    nj, jl = connected_components(Aj, directed=False)
    j_index = np.flatnonzero(is_j)
    cluster_of = np.full(n, -1)
    cluster_of[j_index] = jl
    node_of_cluster = {}
    for c in range(nj):
        members = j_index[jl == c]
        p = to_phys(pts[members]).mean(axis=0)
        r = float(edt[tuple(pts[members].T)].max())
        node_of_cluster[c] = g.add_node(p, "junction", r, at_edge(p))
    # chains = connected components of non-junction voxels
    nonj = np.flatnonzero(~is_j)
    An = A[~is_j][:, ~is_j]
    nc, cl = connected_components(An, directed=False)
    Acsr = A.tocsr()
    for c in range(nc):
        members = nonj[cl == c]
        mset = set(members.tolist())
        # neighbours inside the chain
        def nbrs(v):
            return [u for u in Acsr.indices[Acsr.indptr[v]:Acsr.indptr[v + 1]] if u in mset]
        ends = [v for v in members if len(nbrs(v)) <= 1]
        if not ends:  # a closed ring without branch points
            start = members[0]
        else:
            start = ends[0]
        seq = [start]
        seen = {start}
        cur = start
        while True:
            nx_ = [u for u in nbrs(cur) if u not in seen]
            if not nx_:
                break
            cur = nx_[0]
            seq.append(cur)
            seen.add(cur)
        if len(seq) < len(members):  # odd voxel patterns: fall back to all members ordered greedily
            rest = [v for v in members if v not in seen]
            seq += rest
        # which junction clusters touch each end
        def touching_cluster(v):
            cs = {cluster_of[u] for u in Acsr.indices[Acsr.indptr[v]:Acsr.indptr[v + 1]] if cluster_of[u] >= 0}
            return sorted(cs)
        P = to_phys(pts[seq])
        R = edt[tuple(pts[seq].T)]
        ca = touching_cluster(seq[0])
        cb = touching_cluster(seq[-1])
        if not ends and not ca:  # isolated ring: split into two halves via two nodes
            h = len(seq) // 2
            na = g.add_node(P[0], "loop", R[0], at_edge(P[0]))
            nb = g.add_node(P[h], "loop", R[h], at_edge(P[h]))
            g.add_edge(na, nb, P[:h + 1], R[:h + 1])
            g.add_edge(nb, na, np.vstack([P[h:], P[:1]]), np.concatenate([R[h:], R[:1]]))
            continue
        if len(seq) == 1:
            touch = ca
            ca_, cb_ = (touch[:1], touch[1:2]) if len(touch) >= 2 else (touch, [])
        else:
            ca_, cb_ = ca[:1], cb[:1]
        if ca_:
            na = node_of_cluster[ca_[0]]
            P = np.vstack([g.nodes[na].pos, P])
            R = np.concatenate([[g.nodes[na].radius], R])
        else:
            na = g.add_node(P[0], "end", R[0], at_edge(P[0]))
        if cb_:
            nb = node_of_cluster[cb_[0]]
            P = np.vstack([P, g.nodes[nb].pos])
            R = np.concatenate([R, [g.nodes[nb].radius]])
        else:
            nb = g.add_node(P[-1], "end", R[-1], at_edge(P[-1]))
        g.add_edge(na, nb, P, R)
    g.cleanup_nodes()

    # ---- collapse branch points that lie inside each other's lumen (wide sacs, confluences) ----
    say("merging branch points that share one lumen")
    contract_inside_lumen(g)

    # ---- remove spurs (surface bumps), iteratively ----
    say("removing surface bumps (spurs)")
    half = 0.5 * iso
    changed = True
    while changed:
        changed = False
        for e in list(g.edges.values()):
            if e.id not in g.edges:
                continue
            da, db = g.degree(e.a), g.degree(e.b)
            if da == 1 and db == 1:
                # isolated short piece: keep only if longer than its own diameter
                if e.length < max(2 * iso, 2.0 * float(np.max(e.radius))):
                    g.remove_edge(e.id)
                    changed = True
                continue
            if (da == 1) == (db == 1):
                continue
            junction = e.b if da == 1 else e.a
            protrusion = e.length - (g.nodes[junction].radius - half)
            if protrusion < min_protrusion_vox * iso:
                g.remove_edge(e.id)
                changed = True
        if changed:
            g.cleanup_nodes()
            g.merge_degree2()

    # ---- smooth + resample centrelines ----
    say("smoothing centrelines")
    step = step_mm or max(0.25, 0.5 * iso)
    for e in list(g.edges.values()):
        P, R = e.pts, e.radius
        if len(P) >= 3 and smooth_sigma_vox > 0:
            Ps = ndi.gaussian_filter1d(P, sigma=smooth_sigma_vox, axis=0, mode="nearest")
            Ps[0], Ps[-1] = P[0], P[-1]
            # keep the junction-adjacent points continuous with the node positions
            P = Ps
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        if s[-1] > step:
            m_ = max(2, int(np.ceil(s[-1] / step)) + 1)
            snew = np.linspace(0, s[-1], m_)
            P = np.column_stack([np.interp(snew, s, P[:, k]) for k in range(3)])
            R = np.interp(snew, s, R)
        e.pts, e.radius = P, R

    # ---- radius from the surface (maximum inscribed sphere) ----
    if surface is not None:
        say("centring the centrelines and measuring radius against the 3D surface")
        set_radius_from_surface(g, surface, iso, step=step)
    else:
        for e in g.edges.values():
            e.radius = np.maximum(e.radius - half, half)
            e.radius_source = "voxel distance map (minus half a voxel)"
    if surface is not None:
        say("removing dead-end stubs that are not tube-shaped (bumps inside wide vessels)")
        prune_non_tubes(g, iso)
    for nd in g.nodes.values():
        inc = g.incident(nd.id)
        rs = []
        for eid in inc:
            e = g.edges[eid]
            rs.append(e.radius[0] if e.a == nd.id else e.radius[-1])
        if rs:
            nd.radius = float(max(rs))
    mark_scan_edge_ends(g, mask_img)
    g.meta["summary"] = g.summary()
    return g


def _tangents(P: np.ndarray) -> np.ndarray:
    T = np.gradient(P, axis=0) if len(P) > 1 else np.array([[0, 0, 1.0]])
    n = np.linalg.norm(T, axis=1, keepdims=True)
    n[n == 0] = 1
    return T / n


def _dense_surface_points(surface, max_edge: float, with_normals: bool = False):
    """Surface vertices plus triangle centroids/edge midpoints (with 1-to-4 subdivision on coarse triangles)
    so nearest-point distances are accurate.  With with_normals=True also returns an outward normal for every point."""
    from vtk.util import numpy_support as ns

    P = ns.vtk_to_numpy(surface.GetPoints().GetData()).astype(np.float64)
    polys = ns.vtk_to_numpy(surface.GetPolys().GetData()).reshape(-1, 4)[:, 1:]
    A, B, C = P[polys[:, 0]], P[polys[:, 1]], P[polys[:, 2]]
    if with_normals:
        Nc = np.cross(B - A, C - A)                      # outward for an outward-oriented surface
        Nc /= np.maximum(np.linalg.norm(Nc, axis=1, keepdims=True), 1e-12)
        Np = np.zeros_like(P)
        for k in range(3):
            np.add.at(Np, polys[:, k], Nc)
        Np /= np.maximum(np.linalg.norm(Np, axis=1, keepdims=True), 1e-12)
        Na, Nb, Nc_v = Np[polys[:, 0]], Np[polys[:, 1]], Np[polys[:, 2]]
    else:
        Nc = Np = Na = Nb = Nc_v = None

    def _norm(V):
        return V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)

    limit = 1.5 * max(float(max_edge), 0.25)
    extra_pts, extra_nrm = [], []
    kept_A, kept_B, kept_C = [], [], []
    kept_Na, kept_Nb, kept_Nc = [], [], []
    sA, sB, sC = A, B, C
    sNa, sNb, sNc = Na, Nb, Nc_v
    for _ in range(2):
        e_max = np.maximum(
            np.linalg.norm(sB - sA, axis=1),
            np.maximum(np.linalg.norm(sC - sB, axis=1), np.linalg.norm(sA - sC, axis=1)),
        )
        big = e_max > limit
        if not big.any():
            break
        if (~big).any():
            kept_A.append(sA[~big])
            kept_B.append(sB[~big])
            kept_C.append(sC[~big])
            if with_normals:
                kept_Na.append(sNa[~big])
                kept_Nb.append(sNb[~big])
                kept_Nc.append(sNc[~big])
        bA, bB, bC = sA[big], sB[big], sC[big]
        Mab, Mbc, Mca = 0.5 * (bA + bB), 0.5 * (bB + bC), 0.5 * (bC + bA)
        sA = np.vstack([bA, Mab, Mca, Mab])
        sB = np.vstack([Mab, bB, Mbc, Mbc])
        sC = np.vstack([Mca, Mbc, bC, Mca])
        extra_pts.extend([Mab, Mbc, Mca])
        if with_normals:
            bNa, bNb, bNc = sNa[big], sNb[big], sNc[big]
            Nab, Nbc, Nca = _norm(bNa + bNb), _norm(bNb + bNc), _norm(bNc + bNa)
            sNa = np.vstack([bNa, Nab, Nca, Nab])
            sNb = np.vstack([Nab, bNb, Nbc, Nbc])
            sNc = np.vstack([Nca, Nbc, bNc, Nca])
            extra_nrm.extend([Nab, Nbc, Nca])
    kept_A.append(sA)
    kept_B.append(sB)
    kept_C.append(sC)
    fA, fB, fC = np.vstack(kept_A), np.vstack(kept_B), np.vstack(kept_C)

    S = np.vstack([P, (fA + fB + fC) / 3.0, 0.5 * (fA + fB), 0.5 * (fB + fC), 0.5 * (fC + fA)] + extra_pts)
    if not with_normals:
        return S
    kept_Na.append(sNa)
    kept_Nb.append(sNb)
    kept_Nc.append(sNc)
    fNa, fNb, fNc = np.vstack(kept_Na), np.vstack(kept_Nb), np.vstack(kept_Nc)
    N = np.vstack([
        Np,
        _norm(fNa + fNb + fNc),
        _norm(fNa + fNb),
        _norm(fNb + fNc),
        _norm(fNc + fNa),
    ] + extra_nrm)
    return S, N


class _SurfaceDepth:
    """Signed distance to the 3D surface, fast: > 0 inside the vessel, < 0 outside.

    Magnitude = distance to the nearest of a dense set of surface samples; sign from that sample's outward normal.
    (Checked against VTK's exact signed distance on a sphere in the self-test.)
    The dense set holds many exact copies of the same point (an edge midpoint is made once by each of its two
    triangles, with the same normal).  Each position is kept once, with its number of copies in .mult: distances and
    signs are exactly the same, the look-ups are faster and the memory smaller."""

    def __init__(self, surface, iso: float):
        from scipy.spatial import cKDTree

        S, N = _dense_surface_points(surface, iso, with_normals=True)
        S = np.ascontiguousarray(S)
        u, first, cnt = np.unique(S.view(np.dtype((np.void, S.dtype.itemsize * 3))).ravel(),
                                  return_index=True, return_counts=True)
        del u
        first.sort(kind="stable")              # keep the samples in their original order (first copy of each)
        self.S, self.N = S[first], N[first]
        del S, N
        # number of copies of each kept sample (copies share position AND normal, checked in the self-test)
        Sv = self.S.view(np.dtype((np.void, self.S.dtype.itemsize * 3))).ravel()
        order = np.argsort(Sv, kind="stable")
        self.mult = np.empty(len(self.S), np.int64)
        self.mult[order] = cnt
        del Sv, order
        self.tree = cKDTree(self.S)

    def __call__(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, float)
        d, j = self.tree.query(X, workers=-1)          # all CPU cores; same answer as one core
        side = np.einsum("ij,ij->i", X - self.S[j], self.N[j])
        return np.where(side > 0, -d, d)


def _frame(T: np.ndarray):
    a = np.cross(T, [1.0, 0.0, 0.0])
    bad = np.linalg.norm(a, axis=1) < 0.1
    a[bad] = np.cross(T[bad], [0.0, 1.0, 0.0])
    U = a / np.linalg.norm(a, axis=1, keepdims=True)
    return U, np.cross(T, U)


def _resample(P: np.ndarray, step: float, *arrays):
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    if len(P) < 2 or s[-1] <= step:
        return (P,) + tuple(arrays)
    m_ = max(2, int(np.ceil(s[-1] / step)) + 1)
    snew = np.linspace(0, s[-1], m_)
    out = [np.column_stack([np.interp(snew, s, P[:, k]) for k in range(3)])]
    for a in arrays:
        out.append(None if a is None else np.interp(snew, s, a))
    return tuple(out)


def _ramp(n: int, s: np.ndarray, fixed_a: bool, fixed_b: bool, L: float) -> np.ndarray:
    """Weight 0 at a fixed (junction) end rising to 1 over length L, so a fixed end does not make a kink."""
    w = np.ones(n)
    if fixed_a:
        w = np.minimum(w, np.clip(s / max(L, 1e-6), 0, 1))
    if fixed_b:
        w = np.minimum(w, np.clip((s[-1] - s) / max(L, 1e-6), 0, 1))
    return w


_BATCH_QUERIES = 1_000_000   # surface look-ups per batch (speed and memory only: any value gives the same result)


def _depth_batched(depth, X, batch: int = _BATCH_QUERIES):
    """depth(X) in large batches: the same values as one call, with bounded memory and all CPU cores busy."""
    X = np.asarray(X, float)
    if len(X) <= batch:
        return depth(X)
    out = np.empty(len(X))
    for a in range(0, len(X), batch):
        heartbeat.tick()
        out[a:a + batch] = depth(X[a:a + batch])
    return out


def centre_centrelines(g: VesselGraph, depth: "_SurfaceDepth", iso: float, step: float):
    """Move every centreline point toward the centre of the largest sphere that fits inside the surface.

    The search runs in the plane across the vessel and only ever moves a point deeper INSIDE the surface (signed
    distance, so a point near or outside the wall moves inward, never further out).  The shifts are then smoothed
    along the vessel (in wide vessels the centre is flat-topped and independent points would zig-zag), and the line
    gets a light smoothing that removes the voxel staircase - otherwise lengths and bend radii are biased.

    All vessel pieces are handled together, so the surface look-ups run in large batches instead of a few hundred at
    a time (on big networks that was most of the run time).  Every piece gets exactly the same calculation as before."""
    from scipy import ndimage as ndi

    items = []
    for e in g.edges.values():
        P0 = e.pts.copy()
        n = len(P0)
        if n < 3:
            continue
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P0, axis=0), axis=1))])
        h = max(float(np.median(np.diff(s))), 1e-3)
        r_est = np.maximum(np.asarray(e.radius, float), iso)
        T = _tangents(ndi.gaussian_filter1d(P0, max(1.0, 1.0 / h), axis=0, mode="nearest"))
        U, V = _frame(T)
        items.append({"e": e, "P0": P0, "n": n, "s": s, "h": h, "r": r_est, "U": U, "V": V})
    if not items:
        return
    heartbeat.tick()
    bd_all = _depth_batched(depth, np.concatenate([it["P0"] for it in items]))
    o = 0
    for it in items:
        it["best"] = it["P0"].copy()
        it["bd"] = bd_all[o:o + it["n"]].copy()
        o += it["n"]
    del bd_all
    for frac, k in ((0.6, 9), (0.15, 7)):
        g1 = np.linspace(-1.0, 1.0, k)
        ga, gb = np.meshgrid(g1, g1)
        ga, gb = ga.ravel(), gb.ravel()
        kk = len(ga)
        i0 = 0
        while i0 < len(items):
            group, tot = [], 0
            while i0 < len(items) and (not group or tot + items[i0]["n"] * kk <= _BATCH_QUERIES):
                group.append(items[i0])
                tot += items[i0]["n"] * kk
                i0 += 1
            cands = []
            for it in group:
                rs = np.clip(frac * it["r"], 0.35 * iso, 4.0)
                cand = it["best"][:, None, :] + rs[:, None, None] * (ga[None, :, None] * it["U"][:, None, :]
                                                                     + gb[None, :, None] * it["V"][:, None, :])
                cands.append(cand)
            heartbeat.tick()
            dall = depth(np.concatenate([c.reshape(-1, 3) for c in cands]))
            o = 0
            for it, cand in zip(group, cands):
                n = it["n"]
                d = dall[o:o + n * kk].reshape(n, -1)
                o += n * kk
                j = np.argmax(d, axis=1)
                nb, nd = cand[np.arange(n), j], d[np.arange(n), j]
                up = nd > it["bd"] + 1e-6
                it["best"][up], it["bd"][up] = nb[up], nd[up]
            del cands, dall
    for it in items:
        e, P0, n, s, h = it["e"], it["P0"], it["n"], it["s"], it["h"]
        fa, fb = g.nodes[e.a].kind == "junction", g.nodes[e.b].kind == "junction"
        rmed = float(np.median(it["r"]))
        w = _ramp(n, s, fa, fb, max(rmed, 2 * iso))
        sh = ndi.gaussian_filter1d(it["best"] - P0, max(1.0, 0.5 * rmed / h), axis=0, mode="nearest") * w[:, None]
        it.update(fa=fa, fb=fb, rmed=rmed, w=w, P1=P0 + sh)
    heartbeat.tick()
    d1_all = _depth_batched(depth, np.concatenate([it["P1"] for it in items]))
    o = 0
    for it in items:
        n, h, w, P1, best = it["n"], it["h"], it["w"], it["P1"], it["best"]
        d1 = d1_all[o:o + n]
        o += n
        worse = (d1 < 0.8 * it["bd"]) & (w > 0.999)
        P1[worse] = best[worse]
        # light smoothing of the line itself (keeps junction ends exactly in place)
        sig = float(np.clip(0.5 * it["rmed"], 0.6, 2.0)) / h
        P2 = P1 + (ndi.gaussian_filter1d(P1, sig, axis=0, mode="nearest") - P1) * w[:, None]
        if not it["fa"]:
            P2[0] = P1[0]
        if not it["fb"]:
            P2[-1] = P1[-1]
        it["P2"], it["d1"] = P2, d1
    heartbeat.tick()
    d2_all = _depth_batched(depth, np.concatenate([it["P2"] for it in items]))
    o = 0
    for it in items:
        n, P0, P1, P2 = it["n"], it["P0"], it["P1"], it["P2"]
        d2 = d2_all[o:o + n]
        o += n
        back = (d2 < 0) & (it["d1"] >= 0)
        P2[back] = P1[back]
        if it["fa"]:
            P2[0] = P0[0]
        if it["fb"]:
            P2[-1] = P0[-1]
        it["e"].pts, it["e"].radius = _resample(P2, step, it["r"])


_SLICE_CELL_DIV = 24.0  # slice radius / cell size in _SliceCells (speed only; any value gives the same result)


class _SliceCells:
    """Surface sample points sorted into cube-shaped grid cells, to find the points of a thin slice (a disc across a
    vessel) without visiting every point of the ball around it.  disc() returns, sorted by index, every point whose cell
    the slice touches: always all points of the slice (|along| < half_thickness, across < radius), plus some nearby
    ones, which the caller removes with its own exact test.  Several cell sizes are kept, so a wide vessel's slice is
    covered with a few thousand cells and a narrow one's with a few dozen."""

    def __init__(self, S, half_thickness: float):
        self.S = S
        self.h = float(half_thickness)
        self.base = max(1.0, 2.5 * self.h)            # cell size >= 2.5 x half-thickness (see disc)
        self.min_reach = 4.0 * self.base               # smaller balls are cheap: searched directly
        self.levels = {}
        d = np.arange(-1, 2)
        self._nb = np.stack(np.meshgrid(d, d, d, indexing="ij"), -1).reshape(-1, 3)

    def _level(self, c):
        lv = self.levels.get(c)
        if lv is None:
            o = self.S.min(0) - c
            ijk = np.floor((self.S - o) / c).astype(np.int64)
            dims = ijk.max(0) + 3
            key = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]
            order = np.argsort(key, kind="stable")    # within a cell the points stay in index order
            ukey, start, count = np.unique(key[order], return_index=True, return_counts=True)
            nb = (self._nb[:, 0] * dims[1] + self._nb[:, 1]) * dims[2] + self._nb[:, 2]
            lv = self.levels[c] = (o, dims, order.astype(np.int64), ukey, start, count, nb)
        return lv

    def disc(self, p, U, V, radius: float, half_thickness: float):
        # Cell size about radius/_SLICE_CELL_DIV (at least base).  The disc is sampled on a square grid in its plane, spacing sp,
        # with sp^2/2 + h^2 <= (0.9 c)^2: every point of the slice is then within 0.9 c of a sample in each
        # coordinate, so its cell is one of the 27 cells around that sample's cell.
        c = self.base
        while c * 2.0 <= radius / _SLICE_CELL_DIV:
            c *= 2.0
        h = max(float(half_thickness), self.h)
        sp = float(np.sqrt(2.0 * ((0.9 * c) ** 2 - h * h)))
        o, dims, order, ukey, start, count, nb = self._level(c)
        m = int(np.ceil(radius / sp)) + 1
        g1 = np.arange(-m, m + 1) * sp
        a, b = np.meshgrid(g1, g1, indexing="ij")
        a, b = a.ravel(), b.ravel()
        ok = a * a + b * b <= (radius + sp) ** 2
        G = p + a[ok, None] * U + b[ok, None] * V
        ijk = np.floor((G - o) / c).astype(np.int64)
        key = np.unique((ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2])
        key = np.unique((key[:, None] + nb[None, :]).ravel())
        pos = np.searchsorted(ukey, key)
        pos[pos >= len(ukey)] = 0
        hit = pos[ukey[pos] == key]
        st, ct = start[hit], count[hit]
        tot = int(ct.sum())
        if tot == 0:
            return np.zeros(0, np.int64)
        rep = np.repeat(st - np.concatenate([[0], np.cumsum(ct)[:-1]]), ct) + np.arange(tot)
        return np.sort(order[rep])


def set_radius_from_surface(g: VesselGraph, surface, iso: float = 0.5, max_shift_vox: float = 0.75,
                            step: Optional[float] = None):
    """Centre the centrelines (see centre_centrelines), then measure at every point:
       radius_mis   = exact distance to the nearest surface triangle (largest sphere that fits),
       radius       = area-equivalent radius of the cross-section (RMS of the wall distance in 24 directions),
       wall_coverage= share of the 24 directions that hit this vessel's wall (low at branch openings),
       outside      = True where the centreline still lies outside the surface (thin/irregular spots) - these
                      points get their radius from their neighbours and are left out of minimum/maximum values.
    The surface samples are used once each with their number of copies as a weight (see _SurfaceDepth): the same
    averages as counting every copy."""
    import vtk

    depth = _SurfaceDepth(surface, iso)
    centre_centrelines(g, depth, iso, step or max(0.25, 0.5 * iso))
    loc = vtk.vtkStaticCellLocator()
    loc.SetDataSet(surface)
    loc.BuildLocator()
    cp = [0.0, 0.0, 0.0]
    cid = vtk.reference(0)
    sid = vtk.reference(0)
    d2 = vtk.reference(0.0)
    tree, S, W = depth.tree, depth.S, depth.mult.astype(np.float64)
    slab = max(0.5 * iso, 0.3)
    nsec = 24
    cells = _SliceCells(S, slab)
    edges = [e for e in g.edges.values() if len(e.pts)]
    sd_all = _depth_batched(depth, np.concatenate([e.pts for e in edges])) if edges else np.zeros(0)
    n_out = n_all = 0
    o = 0
    for e in edges:
        n = len(e.pts)
        sd = sd_all[o:o + n]
        o += n
        out = sd < 0
        rmis = np.empty(n)
        heartbeat.tick()
        for i, p in enumerate(e.pts):
            loc.FindClosestPoint(p.tolist(), cp, cid, sid, d2)
            rmis[i] = np.sqrt(float(d2))
        T = _tangents(e.pts)
        U, V = _frame(T)
        reach = 2.6 * rmis + 2.0 * iso
        # neighbours are looked up one point at a time: a single call for the whole edge builds one Python list per
        # point at once, which on wide vessels (aorta: ~30 mm reach) runs to gigabytes
        req = np.empty(n)
        cov = np.empty(n)
        for i in range(n):
            if i % 200 == 0:
                heartbeat.tick()
            r_keep = 2.5 * rmis[i] + 1.5 * iso
            u = None
            if reach[i] >= cells.min_reach and slab * slab + r_keep * r_keep < 0.999 * reach[i] * reach[i]:
                # Fast path (same result): only the points of the thin slice across the vessel are used below, and
                # all of them lie inside the search ball; so take the surface points of the grid cells that the
                # slice passes through instead of every point in the ball (in the aorta ~50x fewer)
                j = cells.disc(e.pts[i], U[i], V[i], r_keep, slab)
                X = S[j] - e.pts[i]
                ax = X @ T[i]
                ins = np.abs(ax) < slab
                X, w = X[ins], W[j[ins]]
                u = X @ U[i]
                v = X @ V[i]
                rho = np.hypot(u, v)
                keep = rho < r_keep
                if w[keep].sum() >= 6:
                    u, v, rho, w = u[keep], v[keep], rho[keep], w[keep]
                    k = np.floor((np.arctan2(v, u) + np.pi) / (2 * np.pi) * nsec).astype(int) % nsec
                else:
                    u = None                              # too few points in the slice: use the full search below
            if u is None:
                j = np.asarray(tree.query_ball_point(e.pts[i], reach[i], return_sorted=True), np.int64)
                X = S[j] - e.pts[i]
                ax = X @ T[i]
                ins = np.abs(ax) < slab
                X, w = X[ins], W[j[ins]]
                if w.sum() < 6:
                    req[i], cov[i] = rmis[i], 0.0
                    continue
                u = X @ U[i]
                v = X @ V[i]
                rho = np.hypot(u, v)
                k = np.floor((np.arctan2(v, u) + np.pi) / (2 * np.pi) * nsec).astype(int) % nsec
                keep = rho < r_keep                       # flattened sections up to ~2.5:1 are still measured
                k, rho, w = k[keep], rho[keep], w[keep]
            if not len(rho):
                req[i], cov[i] = rmis[i], 0.0
                continue
            near = np.full(nsec, np.inf)
            np.minimum.at(near, k, rho)
            own = rho <= near[k] + max(0.5 * iso, 0.15 * rmis[i])   # this vessel's wall only, not a neighbour behind it
            cnt = np.bincount(k[own], weights=w[own], minlength=nsec)
            ok = cnt > 0
            secmean = np.bincount(k[own], weights=rho[own] * w[own], minlength=nsec)[ok] / cnt[ok]
            cov[i] = ok.mean()
            req[i] = float(np.sqrt(np.mean(secmean ** 2))) if ok.any() else rmis[i]
        if out.any() and not out.all():                # outside points: take values from inside neighbours
            idx = np.arange(n)
            for arr in (rmis, req, cov):
                arr[out] = np.interp(idx[out], idx[~out], arr[~out])
        e.radius_mis = rmis
        e.wall_coverage = cov
        e.radius = np.maximum(req, rmis)
        e.outside = out
        if out.any():
            fl = f"centreline outside the surface at {int(out.sum())} of {n} points"
            e.flags = [f for f in e.flags if not f.startswith("centreline outside the surface")] + [fl]
        n_out += int(out.sum())
        n_all += n
        e.radius_source = ("area-equivalent radius of the cross-section, measured from the 3D surface "
                           "(inscribed-sphere radius kept separately)")
    g.meta["centreline_points_outside_surface"] = {"points": n_out, "of": n_all,
                                                   "percent": round(100.0 * n_out / max(n_all, 1), 2)}


def mark_scan_edge_ends(g: VesselGraph, mask_img):
    """A vessel END is 'at the scan edge' when this vessel's lumen touches the border of the scanned volume close to
    the end (within the vessel radius + 2 voxels).  The skeleton end itself sits about one radius inside the border,
    so testing only the end point misses vessels that leave the scan."""
    import SimpleITK as sitk

    m0 = sitk.GetArrayViewFromImage(mask_img)
    shape = np.array(m0.shape)[::-1]            # i, j, k sizes
    sp0 = np.array(mask_img.GetSpacing())
    M = np.array(mask_img.GetDirection()).reshape(3, 3) @ np.diag(sp0)
    invM = np.linalg.inv(M)
    O0 = np.array(mask_img.GetOrigin())
    for nd in g.nodes.values():
        if g.degree(nd.id) != 1:
            continue
        inc = g.incident(nd.id)
        e = g.edges[inc[0]]
        r = float(np.max((e.radius if e.a == nd.id else e.radius[::-1])[:max(2, len(e.radius) // 5)]))
        ijk = invM @ (nd.pos - O0)
        hw = (r + 2.0 * float(sp0.max())) / sp0
        lo = np.floor(ijk - hw).astype(int)
        hi = np.ceil(ijk + hw).astype(int)
        lo_c, hi_c = np.maximum(lo, 0), np.minimum(hi, shape - 1)
        if np.any(hi_c < lo_c):
            continue
        hit = False
        for ax in range(3):
            for face in ([0] if lo[ax] <= 0 else []) + ([shape[ax] - 1] if hi[ax] >= shape[ax] - 1 else []):
                sl = [slice(lo_c[2], hi_c[2] + 1), slice(lo_c[1], hi_c[1] + 1), slice(lo_c[0], hi_c[0] + 1)]
                sl[2 - ax] = slice(face, face + 1)
                if np.asarray(m0[tuple(sl)]).any():
                    hit = True
        nd.at_scan_edge = bool(hit or nd.at_scan_edge)


def contract_inside_lumen(g: VesselGraph, factor: float = 1.0):
    """Merge two branch points when the segment between them is shorter than the radius of the lumen they sit in.

    Inside wide, non-tubular spaces (aneurysm sacs, big confluences) a skeleton forms a web of tiny segments and
    loops that are not separate vessels.  Collapsing them leaves one node for the sac, with every real vessel
    leaving it still attached.  Self-loops smaller than the lumen are removed for the same reason."""
    changed = True
    while changed:
        changed = False
        for e in sorted(list(g.edges.values()), key=lambda e: e.length):
            if e.id not in g.edges:
                continue
            u, v = e.a, e.b
            if u == v:
                if e.length < factor * 2 * np.pi * g.nodes[u].radius:
                    g.remove_edge(e.id)
                    changed = True
                continue
            nu, nv = g.nodes.get(u), g.nodes.get(v)
            if nu is None or nv is None or nu.kind != "junction" or nv.kind != "junction":
                continue
            if e.length < factor * max(nu.radius, nv.radius):
                keep, drop = (u, v) if nu.radius >= nv.radius else (v, u)
                g.remove_edge(e.id)
                for eid in list(g.incident(drop)):
                    g.reattach(eid, drop, keep)
                g.nodes[keep].radius = max(nu.radius, nv.radius)
                del g.nodes[drop]
                g._adj.pop(drop, None)
                changed = True
    for e in list(g.edges.values()):  # remaining tiny self-loops
        if e.a == e.b and e.length < factor * 2 * np.pi * g.nodes[e.a].radius:
            g.remove_edge(e.id)
    g.cleanup_nodes()
    g.merge_degree2()


def _stub_record(g: VesselGraph, e, junction: int) -> Dict:
    """What a removed dead-end stub looked like - a wide, blind pouch may be a saccular aneurysm (see findings)."""
    Q = e.pts if e.a == junction else e.pts[::-1]
    RM = (e.radius_mis if e.radius_mis is not None else e.radius)
    RM = RM if e.a == junction else RM[::-1]
    others = [g.edges[i] for i in g.incident(junction) if i != e.id]
    R_par, par_pts = 0.0, []
    for o in others:
        P = o.pts if o.a == junction else o.pts[::-1]
        R = o.radius if o.a == junction else o.radius[::-1]
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        sel = (s >= 2.0) & (s <= 8.0)
        R_par = max(R_par, float(np.median(R[sel])) if sel.any() else float(np.median(R)))
        par_pts.append(P)
    if not par_pts:
        return {}
    Pp = np.vstack(par_pts)
    d_par = np.min(np.linalg.norm(Q[:, None, :] - Pp[None, :, :], axis=2), axis=1)
    outside = d_par > R_par
    reach = d_par + RM
    k = int(np.argmax(reach))
    return {"junction_lps": g.nodes[junction].pos.round(2).tolist(), "tip_lps": Q[k].round(2).tolist(),
            "length_mm": round(e.length, 2), "parent_radius_mm": round(R_par, 2),
            "max_inscribed_radius_mm": round(float(RM[outside].max()) if outside.any() else 0.0, 2),
            "protrusion_mm": round(float(reach.max() - R_par), 2), "parent_edges": [o.id for o in others]}


def prune_non_tubes(g: VesselGraph, iso: float, min_cov: float = 0.8):
    """Remove dead-end segments that never form a tube (wall all around) for at least ~2 of their own radii.

    A real branch, however small, leaves its parent as a tube.  A skeleton 'spur' inside a wide space (aneurysm
    sac, confluence, surface bump) touches the wall on one side only, so its wall coverage stays low."""
    changed = True
    removed = 0
    stubs = g.meta.setdefault("removed_stubs", [])
    while changed:
        changed = False
        for e in list(g.edges.values()):
            if e.id not in g.edges or e.wall_coverage is None:
                continue
            da, db = g.degree(e.a), g.degree(e.b)
            if not ((da == 1) ^ (db == 1)):
                continue
            cov = e.wall_coverage if db == 1 else e.wall_coverage[::-1]   # from the junction outward
            rad = e.radius if db == 1 else e.radius[::-1]
            s = e.arclength
            best, run_start = 0.0, None
            for i in range(len(cov)):
                if cov[i] >= min_cov:
                    if run_start is None:
                        run_start = i
                    L = s[i] - s[run_start] if db == 1 else (s[::-1][run_start] - s[::-1][i])
                    best = max(best, abs(L))
                else:
                    run_start = None
            ok_pts = cov >= min_cov
            r_run = float(np.median(rad[ok_pts])) if ok_pts.any() else float(np.median(rad))
            if best < max(2.0 * r_run, 1.5, 2.0 * iso):
                try:
                    stubs.append(_stub_record(g, e, e.a if db == 1 else e.b))   # the end that is NOT free
                except Exception:
                    pass
                g.remove_edge(e.id)
                removed += 1
                changed = True
        if changed:
            g.cleanup_nodes()
            g.merge_degree2()
    g.meta["non_tube_stubs_removed"] = removed



# ----------------------------------------------------------------------------------------------------------------
# How well does the scan resolve each vessel?  (direction-aware: thick slices only matter across the vessel)
# ----------------------------------------------------------------------------------------------------------------
RESOLUTION_RULE = ("A vessel is 'resolved' where its diameter spans at least 3 voxels ACROSS it (the voxel size is "
                   "taken in the directions across the vessel, so a vessel running across thick slices counts the "
                   "slice thickness and one running along them does not). Below 3 voxels the scanner blur decides "
                   "much of the apparent size (Hoogeveen et al. 1998, J Magn Reson Imaging 8:1228). Radius "
                   "uncertainty from this program's test tubes: with the blur correction about +/-0.08 mm when "
                   "resolved, +/-0.2 mm at 2-3 voxels, +/-0.25 mm below 2 voxels; without it the radius tends to be "
                   "too SMALL by up to 0.2 / 0.4 / 0.5 mm.")


def cross_voxel_size(tangents: np.ndarray, spacing, direction) -> np.ndarray:
    """Largest voxel size (mm) in the plane across a vessel, for each unit tangent (n, 3)."""
    Dm = np.asarray(direction, float).reshape(3, 3)
    S = Dm @ np.diag(np.asarray(spacing, float) ** 2) @ Dm.T
    t = np.asarray(tangents, float)
    t = t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    P = np.eye(3)[None] - t[:, :, None] * t[:, None, :]
    return np.sqrt(np.maximum(np.linalg.eigvalsh(P @ S @ P)[:, -1], 0.0))


def annotate_resolution(g: VesselGraph, image, blur_corrected: bool = True) -> Dict:
    """Set voxels_across, cross_voxel_mm, resolved and radius_uncertainty_mm on every segment."""
    if image is None:
        return {}
    sp, Dm = image.GetSpacing(), image.GetDirection()
    n_un = 0
    for e in g.edges.values():
        P = np.asarray(e.pts, float)
        if len(P) < 2 or e.radius is None:
            continue
        s = cross_voxel_size(np.gradient(P, axis=0), sp, Dm)
        q = 2.0 * np.asarray(e.radius, float) / np.maximum(s, 1e-6)
        n = len(P)
        mid = slice(n // 4, 3 * n // 4 + 1) if n >= 4 else slice(None)
        qm, sm = float(np.median(q[mid])), float(np.median(s[mid]))
        e.voxels_across, e.cross_voxel_mm, e.resolved = round(qm, 2), round(sm, 3), bool(qm >= 3.0)
        if blur_corrected:
            e.radius_uncertainty_mm = 0.08 if qm >= 3.0 else (0.2 if qm >= 2.0 else 0.25)
        else:
            e.radius_uncertainty_mm = 0.2 if qm >= 3.0 else (0.4 if qm >= 2.0 else 0.5)
        n_un += int(not e.resolved)
    info = {"segments_under_3_voxels_across": n_un, "of": len(g.edges), "blur_corrected": blur_corrected,
            "rule": RESOLUTION_RULE}
    g.meta["resolution"] = info
    return info



def mark_faint_segments(g: VesselGraph, faint_lps: Optional[np.ndarray], voxel_mm: float, min_share: float = 0.5) -> int:
    """Flag segments whose centreline runs mostly through voxels added by faint tracing: their walls were drawn on
    voxel faces of a faint vessel, so their size is the least certain (radius uncertainty at least 0.3 mm)."""
    if faint_lps is None or len(faint_lps) == 0:
        return 0
    from scipy.spatial import cKDTree

    tree = cKDTree(np.asarray(faint_lps, float))
    n = 0
    for e in g.edges.values():
        P = np.asarray(e.pts, float)
        if len(P) == 0:
            continue
        d, _ = tree.query(P)
        share = float(np.mean(d <= 0.9 * voxel_mm))
        if share >= min_share:
            if "faint continuation (traced)" not in e.flags:
                e.flags.append("faint continuation (traced)")
            e.radius_uncertainty_mm = max(e.radius_uncertainty_mm or 0.0, 0.3)
            n += 1
    return n
