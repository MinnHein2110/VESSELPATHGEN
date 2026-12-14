"""Turn a voxel mask into a 3D surface model (triangles, millimetres, LPS).

With the scan available the wall is placed between voxels where the scan crosses
the half-way (lumen edge) brightness - sub-voxel, from the real grey values -
held to the vessel mask; otherwise it is placed on the voxel boundaries of the
segmentation (discrete flying edges).  Either way it is then lightly smoothed.  The smoothing is volume-preserving (windowed sinc), and the
program MEASURES how far it moved the surface from the voxel boundary, so you
can confirm the model is still faithful to the scan.  Smoothing can be set to 0.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np


def index_to_physical(img) -> np.ndarray:
    """4x4 matrix mapping continuous voxel index (i, j, k) to LPS mm."""
    D = np.array(img.GetDirection(), float).reshape(3, 3)
    S = np.diag(img.GetSpacing())
    M = np.eye(4)
    M[:3, :3] = D @ S
    M[:3, 3] = img.GetOrigin()
    return M


def _vtk_image_from_mask(m: np.ndarray):
    import vtk
    from vtk.util import numpy_support as ns

    im = vtk.vtkImageData()
    im.SetDimensions(m.shape[2], m.shape[1], m.shape[0])
    im.SetSpacing(1, 1, 1)
    im.SetOrigin(0, 0, 0)
    arr = ns.numpy_to_vtk(np.ascontiguousarray(m.astype(np.uint8)).ravel(), deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
    im.GetPointData().SetScalars(arr)
    return im


def _transform_points(pd, M: np.ndarray, offset_ijk):
    import vtk
    from vtk.util import numpy_support as ns

    P = ns.vtk_to_numpy(pd.GetPoints().GetData()).astype(np.float64)
    P = P + np.asarray(offset_ijk, float)
    Q = (M[:3, :3] @ P.T).T + M[:3, 3]
    pts = vtk.vtkPoints()
    pts.SetData(ns.numpy_to_vtk(Q, deep=True))
    out = vtk.vtkPolyData()
    out.DeepCopy(pd)
    out.SetPoints(pts)
    # a mirrored index->LPS mapping (negative determinant) flips triangle orientation; normals are fixed later
    return out


GREY_MAX_VOXELS = 200e6   # bigger vessel regions use the voxel-face method (memory)
ISO_MAX_VOXELS = 80e6     # cube-voxel upsampling of thick slices only up to this size - never coarser than the scan


def _slab_touching_different_labels(arr: np.ndarray, n_labels: int, footprint=None, size: int = 3,
                                    slab_voxels: int = 20_000_000) -> np.ndarray:
    """True at voxels whose neighbourhood contains >= 2 distinct non-zero labels (1..n_labels), computed in z-slabs."""
    from scipy import ndimage as ndi

    nz = arr.shape[0]
    step = max(2, int(slab_voxels // max(1, arr.shape[1] * arr.shape[2])))
    out = np.zeros(arr.shape, bool)
    empty_as = int(n_labels) + 1
    kw = {"footprint": footprint} if footprint is not None else {"size": size}
    for z0 in range(0, nz, step):
        z1 = min(nz, z0 + step)
        a0, a1 = max(0, z0 - 1), min(nz, z1 + 1)
        blk = arr[a0:a1]
        sl_mid = slice(z0 - a0, z0 - a0 + (z1 - z0))
        mx = ndi.maximum_filter(blk, **kw)[sl_mid]
        b2 = blk.copy()
        b2[b2 == 0] = empty_as
        mn = ndi.minimum_filter(b2, **kw)[sl_mid]
        out[z0:z1] = (mx > 0) & (mn <= n_labels) & (mx != mn)
        del b2, mx, mn
    return out


def _same_grid(a, b, tol: float = 1e-3) -> bool:
    return (tuple(a.GetSize()) == tuple(b.GetSize())
            and np.allclose(a.GetSpacing(), b.GetSpacing(), rtol=0, atol=tol)
            and np.allclose(a.GetOrigin(), b.GetOrigin(), rtol=0, atol=tol * 10)
            and np.allclose(a.GetDirection(), b.GetDirection(), rtol=0, atol=tol))


UNCROSS_RULE = ("Smoothing can push two walls that lie very close together (two touching vessels, a tight fold) "
                "through each other. Where smoothed triangles cross, their corners (and a small ring around them) are "
                "put back where the unsmoothed wall was - the half-way brightness of the scan itself - which has no "
                "crossings.")


def _uncross_after_smoothing(raw, smooth):
    """Undo the smoothing only where it made triangles cross (rule: UNCROSS_RULE). Returns (surface, report)."""
    from vtk.util import numpy_support as ns
    import vtk
    from .checks import uncross
    if raw.GetNumberOfPoints() != smooth.GetNumberOfPoints() or raw.GetNumberOfPolys() != smooth.GetNumberOfPolys():
        return smooth, {"applied": False, "reason": "smoothed mesh does not match the unsmoothed one"}
    cells = ns.vtk_to_numpy(smooth.GetPolys().GetConnectivityArray())
    offs = ns.vtk_to_numpy(smooth.GetPolys().GetOffsetsArray())
    if len(cells) != 3 * (len(offs) - 1):
        return smooth, {"applied": False, "reason": "not a triangle mesh"}
    F = cells.reshape(-1, 3).astype(np.int64)
    Vs = ns.vtk_to_numpy(smooth.GetPoints().GetData()).astype(np.float64)
    Vr = ns.vtk_to_numpy(raw.GetPoints().GetData()).astype(np.float64)
    V, rep = uncross(Vs, Vr, F)
    rep["applied"] = True
    rep["rule"] = UNCROSS_RULE
    if rep.get("vertices_put_back"):
        out = vtk.vtkPolyData()
        out.DeepCopy(smooth)
        pts = vtk.vtkPoints()
        pts.SetData(ns.numpy_to_vtk(V, deep=True))
        out.SetPoints(pts)
        return out, rep
    return smooth, rep


def uncross_moved_walls(before, after):
    """After walls were moved (blur correction): where moved triangles cross, put their corners (and a small ring)
    back where they were before the move. Returns (surface, report or None)."""
    from vtk.util import numpy_support as ns
    import vtk
    from .checks import uncross
    if before.GetNumberOfPoints() != after.GetNumberOfPoints() or before.GetNumberOfPolys() != after.GetNumberOfPolys():
        return after, None
    cells = ns.vtk_to_numpy(after.GetPolys().GetConnectivityArray())
    offs = ns.vtk_to_numpy(after.GetPolys().GetOffsetsArray())
    if len(cells) != 3 * (len(offs) - 1):
        return after, None
    F = cells.reshape(-1, 3).astype(np.int64)
    Va = ns.vtk_to_numpy(after.GetPoints().GetData()).astype(np.float64)
    Vb = ns.vtk_to_numpy(before.GetPoints().GetData()).astype(np.float64)
    V, rep = uncross(Va, Vb, F)
    if rep.get("vertices_put_back"):
        out = vtk.vtkPolyData()
        out.DeepCopy(after)
        pts = vtk.vtkPoints()
        pts.SetData(ns.numpy_to_vtk(V, deep=True))
        out.SetPoints(pts)
        return out, rep
    return after, rep


def mask_to_surface(mask_img, smoothing_iterations: int = 20, passband: Optional[float] = None,
                    label: int = 1, image=None, threshold: Optional[float] = None,
                    low_threshold: Optional[float] = None, edge_zones=None,
                    zone_thresholds: Optional[Dict[int, float]] = None) -> Tuple["object", Dict]:
    """Return (vtkPolyData surface in LPS mm, report).

    With the scan (``image``) and the lumen edge ``threshold`` the wall is placed between voxels, where the scan
    crosses the half-way brightness (sub-voxel, greyscale), but only around the vessel mask: everything outside
    the mask that is bright (bone, calcium, other vessels, parts you erased) is held below the edge, and every
    mask voxel stays inside.  Where the dye is fainter (``edge_zones``, see segment.FADING_RULE) zone k uses its own
    edge ``zone_thresholds[k]``.  Mask voxels darker than the edge (painted with the fixing tools, filled cavities,
    faint thin branches) are treated like blood, so their wall sits on the voxel faces as before.  Without the scan
    the wall is placed on the voxel faces (discrete flying edges)."""
    import SimpleITK as sitk
    import vtk
    from scipy import ndimage as ndi
    from vtk.util import numpy_support as ns

    m = sitk.GetArrayViewFromImage(mask_img) == label
    if not m.any():
        raise ValueError("The vessel mask is empty - nothing to build a surface from.")
    zz, yy, xx = np.nonzero(m)
    use_grey = image is not None and threshold is not None and _same_grid(image, mask_img)
    note = ""
    if image is not None and threshold is not None and not use_grey:
        note = " (scan and mask grids differ - used the voxel faces)"
    pad_margin = 3 if use_grey else 2
    lo = np.array([zz.min(), yy.min(), xx.min()]) - pad_margin
    hi = np.array([zz.max(), yy.max(), xx.max()]) + (pad_margin + 1)
    pad_lo = np.maximum(-lo, 0)
    lo = np.maximum(lo, 0)
    hi = np.minimum(hi, np.array(m.shape))
    if use_grey and float(np.prod(hi - lo)) > GREY_MAX_VOXELS:
        use_grey = False
        note = " (vessel region too large for the sub-voxel method on this computer - used the voxel faces)"

    if use_grey:
        thr = float(threshold)
        sl = tuple(slice(int(lo[k]), int(hi[k])) for k in range(3))
        am = np.ascontiguousarray(m[sl])
        F = sitk.GetArrayViewFromImage(image)[sl].astype(np.float32)    # becomes (value - threshold) in place
        crop_i = image[int(lo[2]):int(hi[2]), int(lo[1]):int(hi[1]), int(lo[0]):int(hi[0])]
        spread = max(float(np.percentile(F[am], 75)) - thr, abs(thr) * 0.1, 1.0)
        margin = 0.5 * spread
        st26 = np.ones((3, 3, 3), dtype=bool)

        comp_lab, n_comp = ndi.label(am, structure=st26)
        if n_comp > 1:           # keep separate pieces separate (e.g. an artery and a vein after their bridge is cut)
            sep_excl = (~am) & _slab_touching_different_labels(comp_lab, n_comp, size=3)
        else:
            sep_excl = np.zeros_like(am)
        del comp_lab

        # bright things outside the mask (bone, calcium, other vessels, parts you erased) are held below the edge.
        # Only voxels at or above the edge threshold: the vessel's own half-in/half-out edge voxels are darker and
        # keep their real values - they are what places the wall between voxels.
        T = thr
        if edge_zones is not None and zone_thresholds and _same_grid(edge_zones, mask_img):
            zs = sitk.GetArrayViewFromImage(edge_zones)[sl]
            if zs.any():
                lut = np.full(int(max(zone_thresholds)) + 1, thr, np.float32)
                for k_, t_ in zone_thresholds.items():
                    lut[int(k_)] = float(t_)
                T = lut[zs]
                note += f" (own edge in {len(zone_thresholds)} part(s) where the dye is fainter)"
            del zs
        hard_excl = ((~am) & (F >= T)) | sep_excl
        dark_in = am & (F < T)
        F -= T
        del T
        F[hard_excl] = -margin
        band = ndi.binary_dilation(am, structure=st26) & (~hard_excl)
        np.minimum(F, -margin, out=F, where=~band)
        F[dark_in] = spread                         # painted / filled / faint mask voxels: like blood
        F[am] = np.maximum(F[am], 0.05 * margin)    # every mask voxel stays inside the wall
        # thin parts of the mask that touch only at a corner or an edge are connected in the mask; a wall at the
        # half-way brightness would leave them as loose beads.  A voxel between two such parts of the SAME piece
        # is lifted just above the edge so the wall joins them as the mask does (never between separate pieces).
        cross = ndi.generate_binary_structure(3, 1)
        lab6, n6 = ndi.label(am, structure=cross)
        if n6 > max(n_comp, 1):
            edge_link = (~am) & _slab_touching_different_labels(lab6, n6, footprint=cross) & ~hard_excl & ~sep_excl
            F[edge_link] = np.maximum(F[edge_link], 0.25 * margin)
            lab6b, n6b = ndi.label(am | edge_link, structure=cross)
            del edge_link
            if n6b > max(n_comp, 1):
                corner_link = ((~am) & _slab_touching_different_labels(lab6b, n6b, size=3)
                               & ~hard_excl & ~sep_excl)
                F[corner_link] = np.maximum(F[corner_link], 0.25 * margin)
                del corner_link
            del lab6b
        del hard_excl, dark_in, lab6

        sp = np.array(crop_i.GetSpacing(), float)
        iso = float(sp.min())
        n_iso = float(np.prod(np.array(crop_i.GetSize(), float) * sp / iso))
        if sp.max() > 1.15 * sp.min() and n_iso <= ISO_MAX_VOXELS:
            nsz = [max(2, int(round(crop_i.GetSize()[k] * sp[k] / iso))) for k in range(3)]

            def resample(arr, interp, default):
                im_ = sitk.GetImageFromArray(arr)
                im_.CopyInformation(crop_i)
                return sitk.Resample(im_, nsz, sitk.Transform(), interp, crop_i.GetOrigin(), (iso, iso, iso),
                                     crop_i.GetDirection(), default, sitk.sitkFloat32)

            # cubic (B-spline) upsampling follows thin round vessels between thick slices better than straight
            # lines, but it dips between neighbouring bright voxels and would break thin vessels into loose beads;
            # the straight-line value never dips there - the higher of the two keeps both
            work_img = resample(F, sitk.sitkBSpline, -margin)
            lin_img = resample(F, sitk.sitkLinear, -margin)      # keep the image alive while its pixels are read
            del F
            F = sitk.GetArrayFromImage(work_img)
            np.maximum(F, sitk.GetArrayViewFromImage(lin_img), out=F)
            del lin_img
            outside = sitk.GetArrayFromImage(resample(band.astype(np.float32), sitk.sitkLinear, 0.0)) <= 0.05
            if sep_excl.any():
                outside |= sitk.GetArrayFromImage(resample(sep_excl.astype(np.float32), sitk.sitkLinear, 0.0)) > 0.05
            np.minimum(F, -0.25 * margin, out=F, where=outside)
            del outside
            mode = f"sub-voxel greyscale half-maximum, upsampled to {iso:.2f} mm cube voxels"
        else:
            work_img = crop_i
            mode = "sub-voxel greyscale half-maximum" + (" on the scan's own grid (region too large to upsample)"
                                                         if sp.max() > 1.15 * sp.min() else "")
        del band, sep_excl, am

        F = np.pad(F, 1, constant_values=-margin)
        im = vtk.vtkImageData()
        im.SetDimensions(F.shape[2], F.shape[1], F.shape[0])
        im.SetSpacing(1, 1, 1)
        im.SetOrigin(0, 0, 0)
        scal = ns.numpy_to_vtk(F.ravel(), deep=False)  # shares F's memory; F stays alive until the contour is done
        im.GetPointData().SetScalars(scal)
        fe = vtk.vtkFlyingEdges3D()
        fe.SetInputData(im)
        fe.SetValue(0, 0.0)
        fe.ComputeNormalsOff()
        fe.ComputeGradientsOff()
        fe.ComputeScalarsOff()
        fe.Update()
        M = index_to_physical(work_img)
        raw = _transform_points(fe.GetOutput(), M, (-1, -1, -1))
        del F, scal, im
        pb = 0.10 if passband is None else float(passband)
        extraction_mode = mode
    else:
        sub = m[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        sub = np.pad(sub, [(int(pad_lo[0]), 2), (int(pad_lo[1]), 2), (int(pad_lo[2]), 2)])
        offset = (lo[2] - pad_lo[2], lo[1] - pad_lo[1], lo[0] - pad_lo[0])  # i, j, k offset of the padded crop
        im = _vtk_image_from_mask(sub)
        fe = vtk.vtkDiscreteFlyingEdges3D()
        fe.SetInputData(im)
        fe.SetValue(0, 1)
        fe.ComputeNormalsOff()
        fe.ComputeGradientsOff()
        fe.ComputeScalarsOff()
        fe.Update()
        M = index_to_physical(mask_img)
        raw = _transform_points(fe.GetOutput(), M, offset)
        pb = 0.05 if passband is None else float(passband)
        extraction_mode = "discrete voxel boundary" + note

    surf = raw
    if smoothing_iterations > 0:
        ws = vtk.vtkWindowedSincPolyDataFilter()
        ws.SetInputData(raw)
        ws.SetNumberOfIterations(int(smoothing_iterations))
        ws.SetPassBand(pb)
        ws.BoundarySmoothingOff()
        ws.FeatureEdgeSmoothingOff()
        ws.NonManifoldSmoothingOn()
        ws.NormalizeCoordinatesOn()
        ws.Update()
        surf = ws.GetOutput()
    uncross_rep = None
    if smoothing_iterations > 0:
        surf, uncross_rep = _uncross_after_smoothing(raw, surf)
    surf = clean_and_orient(surf)

    report = surface_report(surf)
    if uncross_rep is not None:
        report["crossing_fix"] = uncross_rep
    report["extraction"] = extraction_mode
    report["smoothing"] = {"method": "windowed sinc (volume-preserving)", "iterations": int(smoothing_iterations),
                           "passband": pb}
    if smoothing_iterations > 0:
        report["deviation_from_voxel_boundary_mm"] = surface_deviation(surf, raw)
        vol_raw = surface_report(clean_and_orient(raw))["volume_mm3"]
        report["volume_change_percent"] = round(100.0 * (report["volume_mm3"] - vol_raw) / max(vol_raw, 1e-9), 3)
    return surf, report


def clean_and_orient(pd):
    import vtk

    tri = vtk.vtkTriangleFilter()
    tri.SetInputData(pd)
    cl = vtk.vtkCleanPolyData()
    cl.SetInputConnection(tri.GetOutputPort())
    cl.PointMergingOn()
    cl.SetTolerance(0.0)
    cl.ConvertPolysToLinesOff()        # a triangle that collapses while merging is dropped, not kept as a line
    cl.ConvertLinesToPointsOff()
    cl.ConvertStripsToPolysOff()
    tri2 = vtk.vtkTriangleFilter()      # triangles that collapsed to lines/points while merging are dropped
    tri2.SetInputConnection(cl.GetOutputPort())
    tri2.PassLinesOff()
    tri2.PassVertsOff()
    nm = vtk.vtkPolyDataNormals()
    nm.SetInputConnection(tri2.GetOutputPort())
    nm.ConsistencyOn()
    nm.AutoOrientNormalsOn()  # outward for closed surfaces
    nm.SplittingOff()
    nm.ComputePointNormalsOn()
    nm.ComputeCellNormalsOff()
    nm.Update()
    out = vtk.vtkPolyData()
    out.DeepCopy(nm.GetOutput())
    if out.GetNumberOfLines() or out.GetNumberOfVerts():      # never hand on anything but triangles
        out.SetLines(vtk.vtkCellArray())
        out.SetVerts(vtk.vtkCellArray())
    return out


def surface_report(pd) -> Dict:
    import vtk

    mp = vtk.vtkMassProperties()
    mp.SetInputData(pd)
    mp.Update()
    fe = vtk.vtkFeatureEdges()
    fe.SetInputData(pd)
    fe.BoundaryEdgesOn()
    fe.NonManifoldEdgesOn()
    fe.FeatureEdgesOff()
    fe.ManifoldEdgesOff()
    fe.Update()
    return {
        "points": pd.GetNumberOfPoints(),
        "triangles": pd.GetNumberOfCells(),
        "area_mm2": round(mp.GetSurfaceArea(), 2),
        "volume_mm3": round(mp.GetVolume(), 2),
        "open_or_nonmanifold_edges": fe.GetOutput().GetNumberOfCells(),
    }


def surface_deviation(surf, reference, max_points: int = 200000) -> Dict:
    """Distance from points of ``surf`` to the ``reference`` surface (mm)."""
    import vtk
    from vtk.util import numpy_support as ns

    dist = vtk.vtkImplicitPolyDataDistance()
    dist.SetInput(reference)
    P = ns.vtk_to_numpy(surf.GetPoints().GetData())
    if len(P) > max_points:
        P = P[np.random.default_rng(0).choice(len(P), max_points, replace=False)]
    d = np.abs(np.array([dist.EvaluateFunction(p) for p in P]))
    return {"mean": round(float(d.mean()), 4), "p95": round(float(np.percentile(d, 95)), 4),
            "max": round(float(d.max()), 4), "points_checked": int(len(P))}


def connected_pieces(pd):
    """Split a surface into connected pieces (largest first)."""
    import vtk

    cf = vtk.vtkPolyDataConnectivityFilter()
    cf.SetInputData(pd)
    cf.SetExtractionModeToAllRegions()
    cf.ColorRegionsOn()
    cf.Update()
    return cf.GetNumberOfExtractedRegions()


# ----------------------------------------------------------------------------------------------------------------
# Scanner blur: measured on the walls of the biggest vessels in the same scan, then undone where it pulls curved
# walls inward.  Nothing in the scan is changed; only the extracted wall is moved back to where the blur took it from.
# ----------------------------------------------------------------------------------------------------------------
BLUR_RULE = ("Every CT/MR image is a little blurred. On a flat wall the half-way brightness still marks the wall, but "
             "on a curved wall the blur pulls the half-way level INWARD by about blur^2 / (2 x radius) - noticeable on "
             "vessels a few mm wide. The blur is measured in this scan on the walls of its biggest vessels (an edge "
             "blurred by a Gaussian of width s rises from 25% to 75% over 1.349 s). Each wall point is then moved "
             "outward by (blur along the wall)^2 / (2 x local radius), at most 0.4 mm and at most 30% of the radius. "
             "Not moved: branch openings and crotches, inner bends and dents, vessel ends, walls next to calcium or "
             "bone, walls not on the half-way brightness (e.g. faint or painted pieces), and wherever a triangle "
             "would turn by more than 60 degrees (so the surface never folds).")


def _centreline_points(graph):
    C, R, T = [], [], []
    for e in graph.edges.values():
        P = np.asarray(e.pts, float)
        if len(P) < 2 or e.radius is None:
            continue
        t = np.gradient(P, axis=0)
        t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
        C.append(P)
        R.append(np.asarray(e.radius, float))
        T.append(t)
    if not C:
        return None
    return np.vstack(C), np.concatenate(R), np.vstack(T)


def _points_normals(pd):
    from vtk.util import numpy_support as ns

    if pd.GetPointData().GetNormals() is None:
        pd = clean_and_orient(pd)
    P = ns.vtk_to_numpy(pd.GetPoints().GetData()).astype(np.float64)
    N = ns.vtk_to_numpy(pd.GetPointData().GetNormals()).astype(np.float64)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    return pd, P, N


def _sample(image, Q: np.ndarray) -> np.ndarray:
    """Scan brightness at physical points Q (n, 3), trilinear; reads only the box around the points."""
    import SimpleITK as sitk
    from scipy import ndimage as ndi

    M4 = np.linalg.inv(index_to_physical(image))
    ijk = Q @ M4[:3, :3].T + M4[:3, 3]
    arr = sitk.GetArrayViewFromImage(image)
    size = np.array(arr.shape)[::-1]  # i, j, k
    lo = np.maximum(np.floor(ijk.min(0)).astype(int) - 1, 0)
    hi = np.minimum(np.ceil(ijk.max(0)).astype(int) + 2, size)
    sub = arr[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]]
    q = ijk - lo
    return ndi.map_coordinates(sub, [q[:, 2], q[:, 1], q[:, 0]], order=1, mode="nearest", output=np.float32)


def _sample_mask(mask_img, Q: np.ndarray) -> np.ndarray:
    """True where physical points Q fall in a voxel that is set in mask_img (nearest voxel; outside = False)."""
    import SimpleITK as sitk

    M4 = np.linalg.inv(index_to_physical(mask_img))
    ijk = np.round(Q @ M4[:3, :3].T + M4[:3, 3]).astype(np.int64)
    arr = sitk.GetArrayViewFromImage(mask_img)
    size = np.array(arr.shape)[::-1]
    ok = np.all((ijk >= 0) & (ijk < size), axis=1)
    out = np.zeros(len(Q), bool)
    out[ok] = arr[ijk[ok, 2], ijk[ok, 1], ijk[ok, 0]] > 0
    return out


def _sample_labels(label_img, Q: np.ndarray) -> np.ndarray:
    """Label value of the nearest voxel at physical points Q (outside the image = 0)."""
    import SimpleITK as sitk

    M4 = np.linalg.inv(index_to_physical(label_img))
    ijk = np.round(Q @ M4[:3, :3].T + M4[:3, 3]).astype(np.int64)
    arr = sitk.GetArrayViewFromImage(label_img)
    size = np.array(arr.shape)[::-1]
    ok = np.all((ijk >= 0) & (ijk < size), axis=1)
    out = np.zeros(len(Q), np.int64)
    out[ok] = arr[ijk[ok, 2], ijk[ok, 1], ijk[ok, 0]]
    return out


def _grow_mask(mask_img, P: np.ndarray, mm: float):
    """mask_img grown by `mm` (ellipsoid in voxels), computed only in the box around points P (+ margin)."""
    import SimpleITK as sitk
    from scipy import ndimage as ndi

    sp = np.array(mask_img.GetSpacing(), float)
    M4 = np.linalg.inv(index_to_physical(mask_img))
    ijk = P @ M4[:3, :3].T + M4[:3, 3]
    arr = sitk.GetArrayViewFromImage(mask_img)
    size = np.array(arr.shape)[::-1]
    pad = np.ceil((mm + 1.5) / sp).astype(int) + 2
    lo = np.maximum(np.floor(ijk.min(0)).astype(int) - pad, 0)
    hi = np.minimum(np.ceil(ijk.max(0)).astype(int) + pad + 1, size)
    sub = arr[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]] > 0
    r = np.maximum(1, np.ceil(mm / sp[::-1])).astype(int)
    zz, yy, xx = np.ogrid[-r[0]:r[0] + 1, -r[1]:r[1] + 1, -r[2]:r[2] + 1]
    sp_z = sp[::-1]
    ball = (zz * sp_z[0]) ** 2 + (yy * sp_z[1]) ** 2 + (xx * sp_z[2]) ** 2 <= mm ** 2 + 1e-9
    grown = ndi.binary_dilation(sub, structure=ball) if sub.any() else sub
    out = sitk.GetImageFromArray(grown.astype(np.uint8))
    out.SetSpacing(mask_img.GetSpacing())
    out.SetDirection(mask_img.GetDirection())
    out.SetOrigin(mask_img.TransformIndexToPhysicalPoint([int(v) for v in lo]))
    return out


def measure_blur(surface, image, graph, min_radius_mm: float = 3.0, max_profiles: int = 4000) -> Optional[Dict]:
    """How much this scan blurs a vessel wall, measured across the walls of its biggest vessels (radius >= 3 mm;
    blur moves a curved wall but hardly changes how steeply it rises).  Returns sigma in-plane and across the
    slices (mm)."""
    from scipy.spatial import cKDTree

    if surface is None or image is None or graph is None:
        return None
    cl = _centreline_points(graph)
    if cl is None:
        return None
    C, R, T = cl
    _, P, N = _points_normals(surface)
    d, j = cKDTree(C).query(P)
    r = R[j]
    ok = (r >= min_radius_mm) & (np.abs(d - r) <= 0.25 * r) & (np.abs(np.einsum("ij,ij->i", N, T[j])) < 0.3)
    idx = np.flatnonzero(ok)
    if idx.size < 100:
        return None
    if idx.size > max_profiles:
        idx = np.random.default_rng(0).choice(idx, max_profiles, replace=False)
    s = np.arange(-3.0, 3.0001, 0.15)
    Q = (P[idx, None, :] + s[None, :, None] * N[idx, None, :]).reshape(-1, 3)
    f = _sample(image, Q).reshape(len(idx), len(s)).astype(np.float64)
    B = np.median(f[:, s <= -1.5], axis=1)
    Tb = np.median(f[:, s >= 1.5], axis=1)
    c = B - Tb
    good = c > 0
    if good.sum() < 50:
        return None
    good &= c >= 0.5 * np.median(c[good])
    # a clean wall has flat blood inside and flat tissue outside; thrombus, plaque, shoulders of an aneurysm and
    # neighbouring structures make the step gradual or bumpy, and would make the blur look larger than it is
    good &= np.std(f[:, s <= -1.5], axis=1) <= 0.15 * np.maximum(c, 1e-6)
    good &= np.std(f[:, s >= 1.5], axis=1) <= 0.25 * np.maximum(c, 1e-6)
    g = (f - Tb[:, None]) / np.maximum(c[:, None], 1e-6)
    smid = 0.5 * (s[:-1] + s[1:])

    def crossing(level):
        above = g >= level
        X = above[:, :-1] & ~above[:, 1:]
        score = np.where(X, np.abs(smid)[None, :], np.inf)
        k = np.argmin(score, axis=1)
        valid = np.isfinite(score[np.arange(len(k)), k])
        g0, g1 = g[np.arange(len(k)), k], g[np.arange(len(k)), k + 1]
        pos = s[k] + (g0 - level) / np.maximum(g0 - g1, 1e-9) * (s[1] - s[0])
        return pos, valid

    s75, v75 = crossing(0.75)
    s25, v25 = crossing(0.25)
    w = s25 - s75
    keep = good & v75 & v25 & (w > 0.05) & (w < 3.0)
    if keep.sum() < 50:
        return None
    sig2 = (w[keep] / 1.349) ** 2
    Dm = np.array(image.GetDirection(), float).reshape(3, 3)
    kdir = Dm[:, 2]
    x = np.abs(N[idx][keep] @ kdir) ** 2             # 0: wall faces sideways in the slice, 1: faces the next slice
    sp = np.array(image.GetSpacing(), float)
    lo_ = x < 0.1
    if lo_.sum() < 30:
        return None
    q = 40.0     # lower part of the spread: anything left that is not a clean edge only makes edges wider
    a = float(np.percentile(sig2[lo_], q))           # sigma^2 in the slice plane
    hi_ = x >= 0.5
    if hi_.sum() >= 30:
        b = (float(np.percentile(sig2[hi_], q)) - a) / max(float(np.median(x[hi_])), 1e-6)
        sz2, how = a + b, f"measured on {int(hi_.sum())} wall profiles facing the next slice"
    else:
        sz2 = a + (sp[2] ** 2 - float(np.mean(sp[:2])) ** 2) / 12.0
        how = ("from the in-plane blur and the slice spacing (too few big-vessel walls face the next slice to "
               "measure it directly)")
    sxy, sz = float(np.sqrt(max(a, 0.0))), float(np.sqrt(max(sz2, 0.0)))
    if not (0.1 <= sxy <= 1.5 and 0.1 <= sz <= 2.5):
        return None
    return {"sigma_inplane_mm": round(sxy, 3), "sigma_slice_mm": round(sz, 3), "slice_sigma_source": how,
            "profiles_used": int(keep.sum()), "measured_on": f"walls of vessels with radius >= {min_radius_mm:g} mm"}


def correct_for_blur(surface, image, graph, blur: Optional[Dict] = None, max_shift_mm: float = 0.4,
                     max_frac: float = 0.3, smooth_iter: int = 8, update_radii: bool = True,
                     threshold: Optional[float] = None, tissue: Optional[float] = None, avoid_mask=None,
                     max_turn_deg: float = 60.0, edge_zones=None, zone_thresholds: Optional[Dict[int, float]] = None):
    """Move each wall point outward by the amount the scanner blur pulled it in (see BLUR_RULE).
    Returns (new_surface, report).  The surface topology (and watertightness) is unchanged.  With update_radii the
    network's radii are raised by the mean outward move of the wall around each centreline point (the area-equivalent
    radius of a cross-section grows by the mean outward move of its wall), so no second slow measurement is needed."""
    import vtk
    from scipy import sparse
    from scipy.spatial import cKDTree
    from vtk.util import numpy_support as ns

    rep: Dict = {"applied": False, "rule": BLUR_RULE}
    blur = blur or measure_blur(surface, image, graph)
    if not blur:
        rep["reason"] = ("scanner blur could not be measured here (it needs a vessel at least 6 mm wide with clean "
                         "walls); walls were left as found")
        return surface, rep
    cl = _centreline_points(graph)
    pd, P, N = _points_normals(surface)
    C, R, T = cl
    d, j = cKDTree(C).query(P)
    r = np.maximum(R[j], 0.3)
    e1 = np.cross(T[j], N)                     # direction around the vessel, along the wall
    ne = np.linalg.norm(e1, axis=1)
    valid = (ne > 0.7) & (np.abs(d - r) <= 0.5 * r)
    # only walls that curve AROUND their own vessel (convex): at branch crotches, inner bends and dents the blur
    # pulls the other way, and pushing out there would fold the surface
    radial = (P - C[j]) / np.maximum(d, 1e-9)[:, None]
    valid &= np.einsum("ij,ij->i", radial, N) >= 0.6
    skipped = {"crotch_or_dent": int((~valid).sum())}
    if threshold is not None and tissue is not None and threshold > tissue:
        # only walls that sit on the half-way brightness: walls drawn on voxel faces (faint or painted pieces)
        # were not pulled in by blur
        Iv = _sample(image, P).astype(np.float64)
        Tp = np.full(len(P), float(threshold))
        if edge_zones is not None and zone_thresholds:
            zp = _sample_labels(edge_zones, P)
            for k_, t_ in zone_thresholds.items():
                Tp[zp == int(k_)] = float(t_)
        on_edge = np.abs(Iv - Tp) <= 0.35 * np.maximum(Tp - tissue, 1e-6)
        skipped["not_on_half_way_brightness"] = int((valid & ~on_edge).sum())
        valid &= on_edge
    if avoid_mask is not None:
        # never push the wall into calcium or bone (sampled 0.5 mm beyond the furthest the wall could go)
        near_av = _grow_mask(avoid_mask, P, 1.0)          # calcium/bone grown by 1 mm (only around the surface)
        av = np.zeros(len(P), bool)
        for t_ in (0.0, 0.5 * max_shift_mm, max_shift_mm + 0.5):
            av |= _sample_mask(near_av, P + t_ * N)
        skipped["next_to_calcium_or_bone"] = int((valid & av).sum())
        valid &= ~av
    e1 /= np.maximum(ne, 1e-9)[:, None]
    Dm = np.array(image.GetDirection(), float).reshape(3, 3)
    S = Dm @ np.diag([blur["sigma_inplane_mm"] ** 2, blur["sigma_inplane_mm"] ** 2, blur["sigma_slice_mm"] ** 2]) @ Dm.T
    s2 = np.einsum("ij,jk,ik->i", e1, S, e1)
    delta = np.where(valid, 0.5 * s2 / r, 0.0)
    delta = np.minimum(delta, np.minimum(max_shift_mm, max_frac * r))
    # blend over the mesh so branch openings (not moved) join smoothly
    tri = ns.vtk_to_numpy(pd.GetPolys().GetData()).reshape(-1, 4)[:, 1:]
    rows = np.concatenate([tri[:, 0], tri[:, 1], tri[:, 2], tri[:, 1], tri[:, 2], tri[:, 0], np.arange(len(P))])
    cols = np.concatenate([tri[:, 1], tri[:, 2], tri[:, 0], tri[:, 0], tri[:, 1], tri[:, 2], np.arange(len(P))])
    A = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(P), len(P)))
    A.data[:] = 1.0
    A = sparse.diags(1.0 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    for _ in range(smooth_iter):
        delta = A @ delta
    delta[~valid] = 0.0          # blending only ever lowers the move next to walls that must not move
    # never close a narrow gap: where another part of the surface faces this wall close in front of it (a
    # neighbouring vessel, the far side of a tight bend), both may use at most 40% of the gap between them
    mv = np.flatnonzero(delta > 0.005)
    if mv.size:
        vt = cKDTree(P)
        reach = delta[mv] + 0.3
        _, nn = vt.query(P[mv] + reach[:, None] * N[mv], k=6)
        lim = delta[mv].copy()
        for c_ in range(nn.shape[1]):
            w = nn[:, c_]
            ahead = np.einsum("ij,ij->i", P[w] - P[mv], N[mv])
            facing = (np.einsum("ij,ij->i", N[w], N[mv]) < -0.3) & (ahead > 0) & (w != mv)
            lim = np.where(facing, np.minimum(lim, np.maximum(0.4 * ahead - 0.05, 0.0)), lim)
        skipped["held_back_near_another_wall"] = int((lim < delta[mv] - 1e-6).sum())
        delta[mv] = lim
    # never fold a triangle: where a triangle would turn by more than max_turn_deg or shrink below 20% of its
    # area, its corners move less (halved, up to 6 times, then not at all)
    a0, b0, c0 = P[tri[:, 0]], P[tri[:, 1]], P[tri[:, 2]]
    n0 = np.cross(b0 - a0, c0 - a0)
    A0 = np.linalg.norm(n0, axis=1)
    cos_lim = np.cos(np.radians(max_turn_deg))
    folded = 0
    for it in range(7):
        Q = P + delta[:, None] * N
        n1 = np.cross(Q[tri[:, 1]] - Q[tri[:, 0]], Q[tri[:, 2]] - Q[tri[:, 0]])
        A1 = np.linalg.norm(n1, axis=1)
        bad = (np.einsum("ij,ij->i", n0, n1) < cos_lim * A0 * A1) | (A1 < 0.2 * A0)
        if not bad.any():
            break
        folded = int(bad.sum()) if it == 0 else folded
        vb = np.unique(tri[bad].ravel())
        delta[vb] = 0.0 if it == 6 else 0.5 * delta[vb]
    skipped["triangles_held_back_to_avoid_folding"] = folded
    out = vtk.vtkPolyData()
    out.DeepCopy(pd)
    pts = vtk.vtkPoints()
    pts.SetData(ns.numpy_to_vtk(np.ascontiguousarray(P + delta[:, None] * N), deep=True))
    out.SetPoints(pts)
    out = clean_and_orient(out)
    if update_radii:
        cnt = np.bincount(j, minlength=len(C))
        mean_shift = np.bincount(j, weights=delta, minlength=len(C)) / np.maximum(cnt, 1)
        k0 = 0
        for e in graph.edges.values():
            Pe = np.asarray(e.pts, float)
            if len(Pe) < 2 or e.radius is None:
                continue
            sh, ok_ = mean_shift[k0:k0 + len(Pe)], cnt[k0:k0 + len(Pe)] > 0
            k0 += len(Pe)
            if not ok_.any():
                continue
            idx_ = np.arange(len(Pe))
            sh = np.interp(idx_, idx_[ok_], sh[ok_])
            e.radius = np.asarray(e.radius, float) + sh
            if e.radius_mis is not None:
                e.radius_mis = np.asarray(e.radius_mis, float) + sh
            e.radius_source = (e.radius_source or "") + "; + scanner-blur correction"
        for nd in graph.nodes.values():          # junction radii follow (they are read at branch points)
            rs = [(graph.edges[eid].radius[0] if graph.edges[eid].a == nd.id else graph.edges[eid].radius[-1])
                  for eid in graph.incident(nd.id)]
            if rs:
                nd.radius = float(max(rs))
        rep["radii_updated"] = True
    moved = delta > 0.005
    rep["walls_not_moved"] = skipped
    rep.update({"applied": True, "blur": blur,
                "wall_moved_outward_mm": {"median": round(float(np.median(delta[moved])), 3) if moved.any() else 0.0,
                                          "p95": round(float(np.percentile(delta[moved], 95)), 3) if moved.any() else 0.0,
                                          "max": round(float(delta.max()), 3)},
                "share_of_wall_moved": round(float(moved.mean()), 3)})
    return out, rep
