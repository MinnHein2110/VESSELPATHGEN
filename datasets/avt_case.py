"""VesselPath accuracy test for ONE AVT case: run VesselPath the way the app does, then compare its
geometry with the expert outline.

Writes into the case's result folder (about 1 MB, no 3D model files):
    report.txt            plain-English report
    report.json           every number, for later use
    overview.png          front and side views: expert only (red), VesselPath only (blue), both (yellow)
    vesselpath_mask.nrrd  VesselPath's vessel mask (compressed, small) so it can be re-scored later
    vesselpath.log        VesselPath's own log

The scan and outline files are only read, never changed.  The only thing VesselPath gets from the
outline is ONE click point inside the aorta (the same single click you make in the app).

Usage:  <python> avt_case.py SCAN.nrrd OUTLINE.seg.nrrd RESULT_FOLDER [--engine VESSELPATH_ADDON_FOLDER]
"""
import argparse
import json
import os
import platform
import sys
import time
import traceback

import numpy as np

SCORING_VERSION = 2
T0 = time.time()
STEP_TIMES = {}
CASE_NAME = ""


def say(msg):
    print("[%6.1f min] %s" % ((time.time() - T0) / 60.0, msg), flush=True)


def peak_memory_gb():
    try:
        import resource  # Linux / mac
        kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(kb / 1024.0 ** 2 if sys.platform != "darwin" else kb / 1024.0 ** 3, 2)
    except ImportError:
        pass
    try:  # Windows
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        c = PMC()
        c.cb = ctypes.sizeof(PMC)
        k32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        if not psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
            return None
        return round(c.PeakWorkingSetSize / 1024.0 ** 3, 2)
    except Exception:  # noqa: BLE001
        return None


class Step:
    def __init__(self, name):
        self.name = name

    def __enter__(self):
        self.t = time.time()
        say(self.name + " ...")

    def __exit__(self, *exc):
        STEP_TIMES[self.name] = round((time.time() - self.t) / 60.0, 2)
        say("%s done (%.1f min)" % (self.name, STEP_TIMES[self.name]))
        return False


def ras(p):
    """LPS (ITK) -> RAS (what Slicer shows)."""
    return [round(-float(p[0]), 1), round(-float(p[1]), 1), round(float(p[2]), 1)]


def stats(d):
    d = np.asarray(d, float)
    if d.size == 0:
        return {"points": 0}
    return {"points": int(d.size), "median_mm": round(float(np.median(d)), 3), "mean_mm": round(float(d.mean()), 3),
            "p5_mm": round(float(np.percentile(d, 5)), 3), "p95_mm": round(float(np.percentile(d, 95)), 3),
            "within_0.5mm": round(float(np.mean(np.abs(d) <= 0.5)), 4),
            "within_1mm": round(float(np.mean(np.abs(d) <= 1.0)), 4),
            "within_2mm": round(float(np.mean(np.abs(d) <= 2.0)), 4)}


# --------------------------------------------------------------------------------------- geometry helpers
def poly_points(pd):
    from vtk.util import numpy_support as ns
    return ns.vtk_to_numpy(pd.GetPoints().GetData()).astype(np.float64)


def point_normals(pd):
    import vtk
    from vtk.util import numpy_support as ns
    n = vtk.vtkPolyDataNormals()
    n.SetInputData(pd)
    n.ComputePointNormalsOn()
    n.ComputeCellNormalsOff()
    n.SplittingOff()
    n.ConsistencyOn()
    n.AutoOrientNormalsOff()
    n.Update()
    return ns.vtk_to_numpy(n.GetOutput().GetPointData().GetNormals()).astype(np.float64)


def signed_distance(points, surface_pd):
    """Signed distance (mm) of points to a closed surface: + outside, - inside."""
    import vtk
    from vtk.util import numpy_support as ns
    ipd = vtk.vtkImplicitPolyDataDistance()
    ipd.SetInput(surface_pd)
    out = vtk.vtkDoubleArray()
    ipd.FunctionValue(ns.numpy_to_vtk(np.ascontiguousarray(points, dtype=np.float64), deep=True), out)
    return ns.vtk_to_numpy(out).astype(np.float64).copy()


def subsample(n, k, seed=0):
    if n <= k:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, k, replace=False))


def self_intersections_tiled(pd, checks, tile=30.0, max_triangles=8_000_000):
    """Crossing triangle pairs, counted tile by tile (memory-light; pairs on tile overlaps may count twice)."""
    from vtk.util import numpy_support as ns
    V = ns.vtk_to_numpy(pd.GetPoints().GetData()).astype(float)
    F = ns.vtk_to_numpy(pd.GetPolys().GetConnectivityArray()).reshape(-1, 3)
    if len(F) > max_triangles:
        return None, "too many triangles to check"
    C = V[F].mean(1)
    lo = C.min(0)
    key = np.floor((C - lo) / tile).astype(int)
    tot, skipped = 0, 0
    for k in np.unique(key, axis=0):
        cmin = lo + k * tile - 1.0
        cmax = lo + (k + 1) * tile + 1.0
        sel = np.all((C >= cmin) & (C <= cmax), axis=1)
        Fs = F[sel]
        u, inv = np.unique(Fs, return_inverse=True)
        r = checks.self_intersections(V[u], inv.reshape(-1, 3)).get("self_intersecting_pairs")
        if r is None or r < 0:
            skipped += 1
        else:
            tot += r
    return int(tot), ("%d dense tiles not checked" % skipped if skipped else "")


def pieces_of(mask, sp, min_mm3, signed_dist=None, deep_mm=None):
    """Connected pieces of a boolean mask with their size, length and position."""
    from scipy import ndimage as ndi
    lab, n = ndi.label(mask, structure=np.ones((3, 3, 3), bool))
    if n == 0:
        return []
    vox = float(np.prod(sp))
    counts = np.bincount(lab.ravel())
    out = []
    objs = ndi.find_objects(lab)
    for i in np.nonzero(counts[1:] * vox >= min_mm3)[0] + 1:
        sl = objs[i - 1]
        sub = lab[sl] == i
        zz, yy, xx = np.nonzero(sub)
        P = np.c_[zz + sl[0].start, yy + sl[1].start, xx + sl[2].start] * sp      # (z,y,x) mm in index space
        c = P.mean(0)
        if len(P) >= 3:
            w, v = np.linalg.eigh(np.cov((P - c).T))
            proj = (P - c) @ v[:, -1]
            length = float(proj.max() - proj.min()) + float(sp.min())
        else:
            length = float(sp.max())
        item = {"volume_mm3": round(float(len(P) * vox), 1), "length_mm": round(length, 1),
                "center_index_zyx": [int(round(a)) for a in (c / sp)]}
        if signed_dist is not None and deep_mm is not None:
            item["share_deeper_than_%gmm" % deep_mm] = round(float(np.mean(signed_dist[sl][sub] <= -deep_mm)), 3)
        out.append(item)
    out.sort(key=lambda d: -d["volume_mm3"])
    return out


# --------------------------------------------------------------------------------------- AI labels (as the app)
LANDMARKS = ("hip_left", "hip_right", "femur_left", "femur_right", "sacrum", "skull", "humerus_left",
             "humerus_right", "brain", "liver", "kidney_left", "kidney_right", "thyroid_gland",
             "urinary_bladder", "spleen")


def ai_labels(img_hu, work_dir, quality):
    """TotalSegmentator 'total' on the scan, then grouped into VesselPath's label image exactly as the app's
    VesselPathLogic.segmentation_to_labels does (bones/muscles/organs/lungs as groups, every vessel class and a few
    landmarks individually; individual classes painted last).  quality 'normal' falls back to 'fast' on failure
    (as the app does when the full-resolution run fails, e.g. out of GPU memory)."""
    import SimpleITK as sitk
    from totalsegmentator.map_to_binary import class_map as TS_MAP
    from totalsegmentator.python_api import totalsegmentator
    from vesselpath import naming

    nii_in = os.path.join(work_dir, "_ai_input.nii.gz")
    nii_out = os.path.join(work_dir, "_ai_labels.nii.gz")
    sitk.WriteImage(img_hu, nii_in)
    note = ""
    try:
        totalsegmentator(nii_in, nii_out, ml=True, fast=(quality == "fast"), task="total", quiet=True,
                         nr_thr_resamp=1, nr_thr_saving=1)
    except Exception as e:  # noqa: BLE001
        if quality != "normal":
            raise
        note = "full-resolution AI run failed (%s: %s); retried in fast mode, as the app does" % (type(e).__name__, e)
        say("  " + note)
        quality = "fast"
        totalsegmentator(nii_in, nii_out, ml=True, fast=True, task="total", quiet=True,
                         nr_thr_resamp=1, nr_thr_saving=1)
    try:
        lab = sitk.ReadImage(nii_out)
    finally:
        for p_ in (nii_in,):
            try:
                os.remove(p_)
            except OSError:
                pass
    if lab.GetSize() != img_hu.GetSize() or not np.allclose(lab.GetSpacing(), img_hu.GetSpacing(), atol=1e-3):
        lab = sitk.Resample(lab, img_hu, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
    arr = sitk.GetArrayFromImage(lab)
    for p in (nii_in, nii_out):
        try:
            os.remove(p)
        except OSError:
            pass
    names = TS_MAP["total"]
    present = set(int(v) for v in np.unique(arr) if v)
    groups = {}
    for vid in sorted(present):
        cls = names.get(vid)
        if cls is None:
            continue
        if cls in naming.TS_VESSELS and naming.TS_VESSELS[cls][1] != "heart":
            groups.setdefault(cls, []).append(vid)
        elif cls in LANDMARKS:
            groups.setdefault(cls, []).append(vid)
        elif naming.is_bone(cls):
            groups.setdefault("bone_union", []).append(vid)
        elif cls in naming.MUSCLE_CLASSES:
            groups.setdefault("muscle_union", []).append(vid)
        elif cls in naming.HEART_CLASSES:
            groups.setdefault("heart", []).append(vid)
        elif cls.startswith("lung_"):
            groups.setdefault("lung_union", []).append(vid)
        elif cls in naming.ENHANCING_ORGANS:
            groups.setdefault("organ_union", []).append(vid)
    out = np.zeros(arr.shape, np.uint16)
    cmap = {}
    for k, cls in enumerate(sorted(groups, key=lambda g: (not g.endswith("_union"), g))):
        out[np.isin(arr, groups[cls])] = k + 1
        cmap[k + 1] = cls
    del arr
    lab_img = sitk.GetImageFromArray(out)
    lab_img.CopyInformation(img_hu)
    return lab_img, cmap, quality, note


# --------------------------------------------------------------------------------------- picture
def overview_png(path, img_hu, E, V, region, sp, title, lines, known=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def rgb(axis):
        bg = np.clip((img_hu.max(axis=axis).astype(np.float32) + 100.0) / 700.0, 0, 1) * 0.55
        e = E.any(axis=axis)
        scored = region if known is None else (region & ~(known & ~E))
        v = (V & scored).any(axis=axis)
        other = (V & ~scored).any(axis=axis)
        im = np.dstack([bg, bg, bg])
        im[other] = [0.35, 0.55, 0.6]
        im[e & ~v] = [0.95, 0.15, 0.15]
        im[v & ~e] = [0.2, 0.45, 1.0]
        im[e & v] = [1.0, 0.85, 0.1]
        return im

    cor = rgb(1)            # (z, x): front view
    sag = rgb(2)            # (z, y): side view
    fig, axs = plt.subplots(1, 2, figsize=(12, 8.5), dpi=90,
                            gridspec_kw={"width_ratios": [cor.shape[1] * sp[2], sag.shape[1] * sp[1]]})
    for ax, im, w, ttl in ((axs[0], cor, sp[2], "front view"), (axs[1], sag, sp[1], "side view")):
        ax.imshow(im, origin="lower", aspect=sp[0] / w, interpolation="nearest")
        ax.set_title(ttl, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(title, fontsize=12)
    fig.text(0.01, 0.01, "\n".join(lines) + "\nyellow = both agree    red = expert only (missed)    blue = VesselPath only "
             "(extra, within 10 mm)\ngrey-blue = veins, heart and lung vessels (recognised by the AI) and other vessels further away - not outlined by the experts, not scored", fontsize=8,
             family="monospace", va="bottom")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.12, wspace=0.03)
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------------------- main
def run(scan_path, seg_path, out_dir, engine, ai="normal"):
    global CASE_NAME
    sys.path.insert(0, engine)
    import SimpleITK as sitk
    from scipy import ndimage as ndi
    from scipy.spatial import cKDTree
    from vesselpath import case as vcase, checks, surface as vsurf

    os.makedirs(out_dir, exist_ok=True)
    CASE_NAME = os.path.basename(scan_path).replace(".nrrd", "")
    R = {"case": CASE_NAME, "scan_file": scan_path, "outline_file": seg_path, "engine": engine,
         "started": time.strftime("%Y-%m-%d %H:%M:%S"), "computer": platform.platform(),
         "python": sys.version.split()[0], "notes": []}

    # ---------------------------------------------------------------- load
    with Step("loading scan and expert outline"):
        raw = sitk.ReadImage(scan_path)
        exp = sitk.ReadImage(seg_path)
        same = (raw.GetSize() == exp.GetSize() and np.allclose(raw.GetSpacing(), exp.GetSpacing(), atol=1e-4)
                and np.allclose(raw.GetOrigin(), exp.GetOrigin(), atol=1e-3)
                and np.allclose(raw.GetDirection(), exp.GetDirection(), atol=1e-4))
        if not same:
            exp = sitk.Resample(exp, raw, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
            R["notes"].append("outline grid differed from the scan grid - outline placed on the scan grid "
                              "(nearest voxel)")
        E = sitk.GetArrayViewFromImage(exp) > 0
        E = np.ascontiguousarray(E)
        a = sitk.GetArrayViewFromImage(raw)
        samp = np.asarray(a[::3, ::7, ::7], dtype=np.float32)
        p5, p50 = float(np.percentile(samp, 5)), float(np.percentile(samp, 50))
        offset = 1024 if p5 > -200 else 0
        R["scan"] = {"size_xyz": list(raw.GetSize()), "spacing_xyz_mm": [round(s, 4) for s in raw.GetSpacing()],
                     "slice_thickness_mm": round(raw.GetSpacing()[2], 3), "stored_type": raw.GetPixelIDTypeAsString(),
                     "stored_value_p5": round(p5, 1), "stored_value_median": round(p50, 1),
                     "hu_offset_removed": offset}
        if offset:
            hu = (np.asarray(a, dtype=np.int32) - offset).clip(-32768, 32767).astype(np.int16)
            img = sitk.GetImageFromArray(hu)
            img.CopyInformation(raw)
            del hu
            R["notes"].append("this scan stores CT values +1024 (air = 0); converted to standard HU in memory "
                              "(the file is unchanged)")
        else:
            img = raw
        del a, samp
        sp = np.array(img.GetSpacing())[::-1]         # (z, y, x) mm
        vox = float(np.prod(sp))
        sl_axis = np.array(img.GetDirection()).reshape(3, 3)[:, 2]

    # ---------------------------------------------------------------- the one click
    with Step("placing the click in the aorta"):
        lab, n = ndi.label(E, structure=np.ones((3, 3, 3), bool))
        sizes = np.bincount(lab.ravel())
        big = int(np.argmax(sizes[1:]) + 1)
        sl = ndi.find_objects(lab)[big - 1]
        sl = tuple(slice(max(s.start - 2, 0), s.stop + 2) for s in sl)
        sub = lab[sl] == big
        edt = ndi.distance_transform_edt(sub, sampling=sp)
        k = np.unravel_index(int(np.argmax(edt)), edt.shape)
        idx = (int(k[2] + sl[2].start), int(k[1] + sl[1].start), int(k[0] + sl[0].start))
        click = img.TransformIndexToPhysicalPoint(idx)
        R["expert"] = {"volume_ml": round(float(E.sum()) * vox / 1000.0, 2), "pieces": int(n),
                       "largest_piece_ml": round(float(sizes[big]) * vox / 1000.0, 2)}
        R["click"] = {"ras_mm": ras(click), "lps_mm": [round(float(c), 2) for c in click],
                      "depth_inside_outline_mm": round(float(edt[k]), 1),
                      "rule": "deepest point of the expert's largest piece (the aorta); VesselPath gets only this point"}
        del lab, edt, sub

    # ---------------------------------------------------------------- VesselPath, exactly as the app runs it
    captured = {}
    orig_blur = vsurf.correct_for_blur

    def keep_uncorrected(s, *aa, **kk):
        captured["s0"] = s
        return orig_blur(s, *aa, **kk)

    vsurf.correct_for_blur = keep_uncorrected
    c = vcase.Case(out_dir, progress=lambda m: say("  VesselPath: " + m))
    c.set_image(img, "CT", source=os.path.basename(scan_path))
    bone_margin = 1.0                                         # app default
    R["ai"] = {"used": ai != "off"}
    lab_img = cmap = None
    if ai != "off":
        with Step("AI labels (TotalSegmentator, as in the app)"):
            lab_img, cmap, q_used, ai_note = ai_labels(img, out_dir, ai)
            c.set_labels(lab_img, cmap, fast=(q_used == "fast"))
            if q_used == "fast":
                bone_margin = 2.0                             # the app raises the bone margin in fast mode
            R["ai"].update({"quality": q_used, "classes": len(cmap), "note": ai_note,
                            "vessel_classes": sorted(v for v in cmap.values() if not v.endswith("_union"))})
            if ai_note:
                R["notes"].append(ai_note)
            sitk.WriteImage(lab_img, os.path.join(out_dir, "ai_labels.nrrd"), True)
            R["ai"]["label_values"] = {str(k): v for k, v in cmap.items()}
    with Step("scan check"):
        chk = c.run_scan_check()
    with Step("finding vessels"):
        c.find_vessels(seeds=[click], bone_margin_mm=bone_margin)
    with Step("3D model + network + blur correction"):
        c.build_model()
    vsurf.correct_for_blur = orig_blur
    s1 = c.surface
    s0 = captured.get("s0", s1)
    R["vesselpath"] = {"settings": ("app defaults: AI labels on (%s quality), " % R["ai"].get("quality") if ai != "off"
                                    else "app defaults but AI labels off: ") +
                                   "one click in the aorta, detail max, keep connected, calcium kept out of lumen, "
                                   "artery/vein separation on, faint tracing on, smoothing 20, blur correction on, "
                                   "bone margin %.1f mm" % bone_margin,
                       "seg_stats": {k2: v for k2, v in (c.seg.stats or {}).items() if not isinstance(v, (list, dict))},
                       "warnings": list(getattr(c.seg, "warnings", []) or [])[:20],
                       "scan_check_verdict": (chk or {}).get("verdict"),
                       "network": c.graph.summary() if c.graph is not None else None,
                       "resolution": (c.graph.meta.get("resolution") if c.graph is not None else None)}
    br = dict(c.blur_report or {})
    br.pop("rule", None)
    R["blur_correction"] = br
    sitk.WriteImage(sitk.Cast(c.mask, sitk.sitkUInt8), os.path.join(out_dir, "vesselpath_mask.nrrd"), True)

    # ---------------------------------------------------------------- compare voxel masks
    with Step("comparing with the expert outline"):
        V = np.ascontiguousarray(sitk.GetArrayViewFromImage(c.mask) > 0)
        # vessels the experts did not outline by design (AVT = aorta + its branches): veins, heart, lung vessels,
        # as recognised by the AI labels (grown by 3 mm because the AI outlines are coarse)
        other_ai = heart_ai = None
        if lab_img is not None:
            from vesselpath import naming as vnaming
            la = sitk.GetArrayViewFromImage(lab_img)
            ids_other = [k2 for k2, v2 in cmap.items() if v2 == "heart" or v2 == "lung_union" or
                         (v2 in vnaming.TS_VESSELS and vnaming.TS_VESSELS[v2][1] not in ("systemic artery", "unknown"))]
            ids_heart = [k2 for k2, v2 in cmap.items() if v2 == "heart"]
            grow = np.maximum(np.round(3.0 / sp).astype(int), 1)
            st_ = np.zeros(tuple(2 * grow + 1), bool)
            zz_, yy_, xx_ = np.ogrid[-grow[0]:grow[0] + 1, -grow[1]:grow[1] + 1, -grow[2]:grow[2] + 1]
            st_[((zz_ * sp[0]) ** 2 + (yy_ * sp[1]) ** 2 + (xx_ * sp[2]) ** 2) <= 9.0] = True
            other_ai = np.isin(la, ids_other)
            heart_ai = np.isin(la, ids_heart)
        # signed distance to the expert outline (mm, - inside), only in the outline's box + 12 mm
        zz, yy, xx = [np.nonzero(E.any(axis=ax))[0] for ax in ((1, 2), (0, 2), (0, 1))]
        m = np.ceil(12.0 / sp).astype(int)
        box = (slice(max(zz[0] - m[0], 0), zz[-1] + m[0] + 1), slice(max(yy[0] - m[1], 0), yy[-1] + m[1] + 1),
               slice(max(xx[0] - m[2], 0), xx[-1] + m[2] + 1))
        Eb, Vb = E[box], V[box]
        if other_ai is not None:
            Ob = ndi.binary_dilation(other_ai[box], structure=st_)
            Hb = ndi.binary_dilation(heart_ai[box], structure=st_)
        else:
            Ob = Hb = np.zeros(Eb.shape, bool)
        e_img = sitk.GetImageFromArray(Eb.astype(np.uint8))
        e_img.SetSpacing(img.GetSpacing())
        dE = sitk.GetArrayFromImage(sitk.SignedMaurerDistanceMap(e_img, insideIsPositive=False,
                                                                 squaredDistance=False, useImageSpacing=True))
        region = dE <= 10.0                                  # within 10 mm of the outline
        both = int((Eb & Vb).sum())
        nE = int(Eb.sum())
        nV_region = int((Vb & region).sum())
        missed = pieces_of(Eb & ~Vb, sp, 30.0, dE, 1.0)
        missed_real = [p for p in missed if p["share_deeper_than_1mm"] >= 0.25 and p["length_mm"] >= 8.0]
        extra_all = Vb & region & (dE > 1.5)
        extra_known = extra_all & Ob                    # veins / heart / lung vessels the AI recognised
        extra_other = extra_all & ~Ob                   # everything else: unlabelled side branches or leaks
        extra = pieces_of(extra_other, sp, 30.0)
        if Hb.any():
            lab_m, _ = ndi.label(Eb & ~Vb, structure=np.ones((3, 3, 3), bool))
            for p in missed_real:
                zi, yi, xi = p["center_index_zyx"]
                li = lab_m[min(max(zi, 0), lab_m.shape[0] - 1), min(max(yi, 0), lab_m.shape[1] - 1),
                           min(max(xi, 0), lab_m.shape[2] - 1)]
                p["next_to_heart"] = bool(li and Hb[lab_m == li].any())
            del lab_m
        for p in missed_real + extra:
            zi, yi, xi = p.pop("center_index_zyx")
            p["center_ras_mm"] = ras(img.TransformIndexToPhysicalPoint((int(xi + box[2].start), int(yi + box[1].start),
                                                                        int(zi + box[0].start))))
        lab_v, _ = ndi.label(Vb, structure=np.ones((3, 3, 3), bool))
        n_v_region = int(len(np.setdiff1d(np.unique(lab_v[region]), [0])))
        del lab_v
        nV_art = int((Vb & region).sum() - extra_known.sum())
        R["overlap"] = {
            "found_share_of_outline": round(both / max(nE, 1), 4),
            "dice_within_10mm": round(2.0 * both / max(nE + nV_region, 1), 4),
            "dice_arteries_within_10mm": round(2.0 * both / max(nE + nV_art, 1), 4) if lab_img is not None else None,
            "extra_recognised_veins_heart_lung_ml": round(float(extra_known.sum()) * vox / 1000.0, 2),
            "extra_other_ml": round(float(extra_other.sum()) * vox / 1000.0, 2),
            "missed_next_to_heart_count": sum(1 for p in missed_real if p.get("next_to_heart")),
            "vesselpath_inside_outline_share_within_10mm": round(both / max(nV_region, 1), 4),
            "missed_ml": round(float((Eb & ~Vb).sum()) * vox / 1000.0, 2),
            "missed_pieces": missed_real[:15], "missed_pieces_count": len(missed_real),
            "missed_wall_layers_ml": round(sum(p["volume_mm3"] for p in missed if p not in missed_real) / 1000.0, 2),
            "extra_within_10mm_ml": round(float((Vb & region & (dE > 1.5)).sum()) * vox / 1000.0, 2),
            "extra_pieces": extra[:15], "extra_pieces_count": len(extra),
            "vesselpath_pieces_within_10mm": int(n_v_region),
            "other_vessels_found_not_scored_ml": round(float(V.sum() - (Vb & region).sum()) * vox / 1000.0, 1),
        }
        full_region = np.zeros(V.shape, bool)
        full_region[box] = region
        full_known = np.zeros(V.shape, bool)
        full_known[box] = Ob
        del dE

    # ---------------------------------------------------------------- compare walls (sub-voxel surfaces)
    with Step("comparing wall positions"):
        e_full = sitk.GetImageFromArray(E.astype(np.uint8))
        e_full.CopyInformation(img)
        es, _ = vsurf.mask_to_surface(e_full)                 # expert wall on the voxel faces, lightly smoothed
        del e_full
        # sign check: the click lies inside both walls, so its distance must come out negative
        sign_e = -1.0 if signed_distance(np.array([click]), es)[0] > 0 else 1.0
        sign_v = -1.0 if signed_distance(np.array([click]), s1)[0] > 0 else 1.0
        if sign_e < 0 or sign_v < 0:
            R["notes"].append("a surface had inward-facing normals; distance signs were flipped to match")
        cl_pts, cl_rad = [], []
        for ed in c.graph.edges.values():
            cl_pts.append(ed.pts)
            cl_rad.append(ed.radius)
        cl_pts = np.vstack(cl_pts)
        tree = cKDTree(cl_pts)
        cl_rad = np.concatenate(cl_rad)
        M = np.array(img.GetDirection()).reshape(3, 3) @ np.diag(img.GetSpacing())
        ijk = np.rint((np.linalg.inv(M) @ (cl_pts - np.array(img.GetOrigin())).T).T).astype(int)
        ok = np.all((ijk >= 0) & (ijk < np.array(img.GetSize())), axis=1)
        cl_outlined = np.zeros(len(cl_pts), bool)
        cl_outlined[ok] = E[ijk[ok, 2], ijk[ok, 1], ijk[ok, 0]]
        R["centreline_share_inside_outline"] = round(float(cl_outlined.mean()), 3)

        def wall(pd, label):
            P = poly_points(pd)
            N = point_normals(pd)
            ii = subsample(len(P), 800_000)
            P, N = P[ii], N[ii]
            d = sign_e * signed_distance(P, es)
            jcl = tree.query(P, k=1)[1]
            outlined = cl_outlined[jcl]                # wall of a vessel the expert outlined
            near = (np.abs(d) <= 5.0) & outlined
            side = np.abs(N @ sl_axis) < 0.5
            r = cl_rad[jcl]
            out = {"wall_points_checked": int(len(P)), "share_on_outlined_vessels": round(float(outlined.mean()), 4),
                   "share_within_5mm_of_outline": round(float(near.mean()), 4),
                   "sideways_walls": stats(d[near & side]), "up_down_walls": stats(d[near & ~side])}
            bins = {}
            for lo, hi, nm in ((0, 2, "radius_under_2mm"), (2, 4, "radius_2_to_4mm"), (4, 8, "radius_4_to_8mm"),
                               (8, 1e9, "radius_8mm_plus")):
                sel = near & side & (r >= lo) & (r < hi)
                s_ = stats(d[sel])
                if s_["points"]:
                    s_["typical_radius_mm"] = round(float(np.median(r[sel])), 2)
                    s_["radius_error_pct_median"] = round(100.0 * s_["median_mm"] / max(s_["typical_radius_mm"], 1e-6), 1)
                bins[nm] = s_
            out["sideways_by_vessel_size"] = bins
            say("  %s: sideways walls median %+.2f mm, %.0f%% within 1 mm" % (
                label, out["sideways_walls"].get("median_mm", float("nan")),
                100 * out["sideways_walls"].get("within_1mm", 0)))
            return out

        R["wall_final"] = wall(s1, "final model (blur-corrected)")
        R["wall_before_blur_correction"] = wall(s0, "before blur correction") if s0 is not s1 else None
        Q = poly_points(es)
        Q = Q[subsample(len(Q), 800_000, 1)]
        dq = sign_v * signed_distance(Q, s1)
        R["expert_wall_to_vesselpath"] = {"points": int(len(Q)), "median_abs_mm": round(float(np.median(np.abs(dq))), 3),
                                          "p95_abs_mm": round(float(np.percentile(np.abs(dq), 95)), 3),
                                          "within_1mm": round(float(np.mean(np.abs(dq) <= 1.0)), 4),
                                          "within_2mm": round(float(np.mean(np.abs(dq) <= 2.0)), 4)}

    # ---------------------------------------------------------------- is the model CFD-ready
    with Step("checking the 3D model (in memory only, not saved)"):
        ck = checks.closed_surface_checks(s1, self_intersection=False)
        si, si_note = self_intersections_tiled(s1, checks)
        import vtk
        cf = vtk.vtkPolyDataConnectivityFilter()
        cf.SetInputData(s1)
        cf.SetExtractionModeToLargestRegion()
        cf.Update()
        mp = vtk.vtkMassProperties()
        mp.SetInputData(cf.GetOutput())
        mp.Update()
        largest_ml = mp.GetVolume() / 1000.0
        R["model_checks"] = {"watertight": bool(ck["watertight"]), "pieces": ck["pieces"], "triangles": ck["triangles"],
                             "open_edges": ck["open_edges"], "nonmanifold_edges": ck["nonmanifold_edges"],
                             "normals_outward": bool(ck["normals_outward"]), "volume_ml": round(ck["volume_mm3"] / 1000.0, 2),
                             "crossing_triangle_pairs": si, "crossing_note": si_note,
                             "largest_piece_share_of_volume": round(largest_ml / max(ck["volume_mm3"] / 1000.0, 1e-9), 4)}

    with Step("drawing the overview picture"):
        o = R["overlap"]
        w = R["wall_final"]["sideways_walls"]
        overview_png(os.path.join(out_dir, "overview.png"), sitk.GetArrayViewFromImage(img), E, V, full_region, sp,
                     "%s - found %.0f%% of the outlined vessels, wall %+.2f mm (median, sideways walls)"
                     % (CASE_NAME, 100 * o["found_share_of_outline"], w.get("median_mm", float("nan"))),
                     ["missed pieces: %d   extra next to the tree: %.1f ml (%.1f ml of it recognised veins/heart/lung "
                      "vessels)" % (o["missed_pieces_count"], o["extra_within_10mm_ml"],
                                    o["extra_recognised_veins_heart_lung_ml"])], known=full_known)

    R["time_min"] = dict(STEP_TIMES, total=round((time.time() - T0) / 60.0, 1))
    R["peak_memory_gb"] = peak_memory_gb()
    R["status"] = "ok"
    R["scoring_version"] = SCORING_VERSION
    return R


# --------------------------------------------------------------------------------------- text report
def pct(x):
    return "-" if x is None else "%.0f%%" % (100 * x)


def mm(x):
    return "-" if x is None else "%+.2f mm" % x


def write_text(R, path):
    L = []
    add = L.append
    s, o = R["scan"], R["overlap"]
    wf, wb = R["wall_final"], R.get("wall_before_blur_correction")
    sw = wf["sideways_walls"]
    add("VesselPath accuracy test - AVT case %s" % R["case"])
    add("=" * 72)
    add("Scan:   %d x %d x %d voxels, %.2f x %.2f mm in-plane, slices %.2f mm apart%s"
        % (tuple(s["size_xyz"]) + tuple(s["spacing_xyz_mm"]) + (", CT values had +1024 removed (file unchanged)"
                                                                 if s["hu_offset_removed"] else "",)))
    add("Expert outline: %.1f ml in %d piece(s)" % (R["expert"]["volume_ml"], R["expert"]["pieces"]))
    add("Click:  one point in the aorta at RAS %s (deepest point of the outline, %.1f mm from its wall)."
        % (R["click"]["ras_mm"], R["click"]["depth_inside_outline_mm"]))
    add("        VesselPath got only this point - never the outline itself.")
    add("Settings: %s" % R["vesselpath"]["settings"])
    t = R["time_min"]
    add("Time:   %.1f min in total; peak memory %s GB" % (t["total"], R.get("peak_memory_gb")))
    add("")
    add("IN ONE LINE: found %s of the outlined vessels; walls %s from the expert's (median, sideways walls); "
        "%d missed stretch(es)." % (pct(o["found_share_of_outline"]), mm(sw.get("median_mm")), o["missed_pieces_count"]))
    add("")
    add("1. DID IT FIND THE OUTLINED VESSELS?")
    add("   found:                          %s of the outlined volume" % pct(o["found_share_of_outline"]))
    add("   overlap (Dice) near the tree:   %.3f   (1.0 = identical)" % o["dice_within_10mm"])
    if o.get("dice_arteries_within_10mm") is not None:
        add("   overlap (Dice), arteries only:  %.3f   (veins/heart/lung vessels the AI recognised next to the tree"
            % o["dice_arteries_within_10mm"])
        add("                                           are not counted as errors - the experts outlined arteries only)")
    add("   VesselPath pieces touching the tree: %d   (1 = the outlined tree is one connected model)"
        % o["vesselpath_pieces_within_10mm"])
    add("   missed stretches:               %d  (%.2f ml missed in total; %.2f ml of that is only a thin wall layer)"
        % (o["missed_pieces_count"], o["missed_ml"], o["missed_wall_layers_ml"]))
    for p in o["missed_pieces"][:8]:
        add("      - %5.0f mm long, %6.0f mm3, around RAS %s%s" % (p["length_mm"], p["volume_mm3"], p["center_ras_mm"],
                                                              "  (next to the heart: left out by the heart rule)"
                                                              if p.get("next_to_heart") else ""))
    add("   extra next to the tree:         %.2f ml more than 1.5 mm outside the outline, of which"
        % o["extra_within_10mm_ml"])
    add("      %.2f ml are veins / heart / lung vessels the AI recognised (real vessels, not outlined by the experts)"
        % o.get("extra_recognised_veins_heart_lung_ml", 0.0))
    add("      %.2f ml are something else in %d piece(s): side branches the outline left out, or leaks (see overview.png)"
        % (o.get("extra_other_ml", o["extra_within_10mm_ml"]), o["extra_pieces_count"]))
    for p in o["extra_pieces"][:6]:
        add("      - %5.0f mm long, %6.0f mm3, around RAS %s" % (p["length_mm"], p["volume_mm3"], p["center_ras_mm"]))
    add("   other vessels found further away (not outlined, not scored): %.0f ml" % o["other_vessels_found_not_scored_ml"])
    add("")
    add("2. WALL POSITION (what decides the CFD geometry)")
    add("   + = VesselPath's wall lies OUTSIDE the expert's (vessel drawn wider), - = inside (narrower).")
    add("   Only walls of vessels the expert outlined are compared (%s of VesselPath's wall)."
        % pct(wf.get("share_on_outlined_vessels")))
    add("   Walls facing sideways (the outline is sharp there: %.2f mm voxels):" % s["spacing_xyz_mm"][0])
    add("   %-18s %9s %10s %15s %9s %9s %10s" % ("", "points", "median", "middle 90%", "<0.5 mm", "<1 mm", "radius err"))

    def row(name, d):
        if not d or not d.get("points"):
            add("   %-18s %9s" % (name, "none"))
            return
        add("   %-18s %9d %+9.2f  %+6.2f..%+6.2f %8s %8s %9s" % (
            name, d["points"], d["median_mm"], d["p5_mm"], d["p95_mm"], pct(d["within_0.5mm"]), pct(d["within_1mm"]),
            ("%+.0f%%" % d["radius_error_pct_median"]) if "radius_error_pct_median" in d else ""))
    row("all sizes", sw)
    for k, nm in (("radius_under_2mm", "radius < 2 mm"), ("radius_2_to_4mm", "radius 2-4 mm"),
                  ("radius_4_to_8mm", "radius 4-8 mm"), ("radius_8mm_plus", "radius >= 8 mm")):
        row(nm, wf["sideways_by_vessel_size"].get(k))
    if wb:
        b = wb["sideways_walls"]
        add("   before blur correction: median %s, %s within 1 mm  (after: %s, %s)"
            % (mm(b.get("median_mm")), pct(b.get("within_1mm")), mm(sw.get("median_mm")), pct(sw.get("within_1mm"))))
    ud = wf["up_down_walls"]
    add("   Walls facing up/down: median %s, %s within 2 mm (the outline is coarse there: %.1f mm slices)"
        % (mm(ud.get("median_mm")), pct(ud.get("within_2mm")), s["slice_thickness_mm"]))
    e2v = R["expert_wall_to_vesselpath"]
    add("   Expert wall within 1 mm of VesselPath's wall: %s; within 2 mm: %s" % (pct(e2v["within_1mm"]), pct(e2v["within_2mm"])))
    add("")
    add("3. IS THE 3D MODEL CFD-READY? (checked in memory, no file saved)")
    mc = R["model_checks"]
    add("   watertight: %s   pieces: %d (largest holds %s of the volume)   triangles: %d   crossing triangle pairs: %s %s"
        % ("yes" if mc["watertight"] else "NO", mc["pieces"], pct(mc.get("largest_piece_share_of_volume")),
           mc["triangles"], mc["crossing_triangle_pairs"], mc["crossing_note"]))
    br = R.get("blur_correction") or {}
    if br.get("applied"):
        add("   blur measured: %s mm in-plane, %s mm across slices; walls moved out by median %s mm"
            % (br["blur"]["sigma_inplane_mm"], br["blur"]["sigma_slice_mm"], br["wall_moved_outward_mm"]["median"]))
    else:
        add("   blur correction not applied: %s" % br.get("reason"))
    add("")
    add("4. SCAN CHECK (VesselPath's own verdict): %s" % R["vesselpath"].get("scan_check_verdict"))
    if R["vesselpath"]["warnings"]:
        add("   VesselPath warnings:")
        for w in R["vesselpath"]["warnings"][:8]:
            add("   - %s" % w)
    if R["notes"]:
        add("")
        add("NOTES")
        for n in R["notes"]:
            add(" - %s" % n)
    add("")
    add("Time per step (min): " + ", ".join("%s %.1f" % (k, v) for k, v in R["time_min"].items()))
    with open(path, "w", encoding="utf-8", newline="\r\n") as f:
        f.write("\n".join(L) + "\n")


def _js(o):
    if hasattr(o, "item"):
        return o.item()
    if hasattr(o, "tolist"):
        return o.tolist()
    return str(o)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scan")
    ap.add_argument("outline")
    ap.add_argument("out")
    ap.add_argument("--engine", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "VesselPath",
                                                       "addon", "VesselPath"))
    ap.add_argument("--ai", choices=["normal", "fast", "off"], default="normal",
                    help="AI labels like the app: normal (default; falls back to fast), fast, or off")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for old in ("report.json", "report.txt", "failed.json", "vesselpath.log", "_ai_input.nii.gz", "_ai_labels.nii.gz",
                "ai_labels.nrrd", "overview.png"):
        p = os.path.join(a.out, old)
        if os.path.exists(p):
            os.remove(p)
    try:
        R = run(a.scan, a.outline, a.out, os.path.abspath(a.engine), a.ai)
    except MemoryError:
        R = {"case": CASE_NAME, "status": "failed", "reason": "ran out of memory", "time_min": dict(STEP_TIMES),
             "peak_memory_gb": peak_memory_gb()}
    except Exception as e:  # noqa: BLE001
        R = {"case": CASE_NAME, "status": "failed", "reason": "%s: %s" % (type(e).__name__, e),
             "traceback": traceback.format_exc()[-4000:], "time_min": dict(STEP_TIMES), "peak_memory_gb": peak_memory_gb()}
    if R.get("status") == "ok":
        with open(os.path.join(a.out, "report.json"), "w", encoding="utf-8") as f:
            json.dump(R, f, indent=1, default=_js)
        write_text(R, os.path.join(a.out, "report.txt"))
        say("REPORT WRITTEN: " + os.path.join(a.out, "report.txt"))
        return 0
    with open(os.path.join(a.out, "failed.json"), "w", encoding="utf-8") as f:
        json.dump(R, f, indent=1, default=_js)
    say("FAILED: %s" % R.get("reason"))
    return 2


if __name__ == "__main__":
    sys.exit(main())
