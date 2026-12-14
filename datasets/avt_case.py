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

SCORING_VERSION = 4          # must match run_avt_test.py
BIG_SCAN_VOXELS = 60_000_000      # above this: crop the scan to the body first (only air and table left out)
SEAM_ZONE_HALF_MM = 30.0          # accuracy within this distance of a chunk join is reported separately
# the AI runs in memory-sized pieces with VesselPath's own code (vesselpath/aipieces.py, also used by the app)
T0 = time.time()
STEP_TIMES = {}
CASE_NAME = ""
MIN_CHUNKS = 1                    # --min-chunks: the join check forces pieces even when the whole scan would fit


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


def _run_totalsegmentator(nii_in, nii_out, fast, split):
    """TotalSegmentator 'total' in a separate Python process, so that running out of (GPU) memory there cannot
    take the whole case down. Returns (ok, reason)."""
    import subprocess
    code = ("import sys\n"
            "from totalsegmentator.python_api import totalsegmentator\n"
            "totalsegmentator(sys.argv[1], sys.argv[2], ml=True, fast=(sys.argv[3] == '1'), task='total', quiet=True,\n"
            "                 nr_thr_resamp=1, nr_thr_saving=1, force_split=(sys.argv[4] == '1'))\n")
    py = os.environ.get("VP_PYTHON") or sys.executable
    if os.path.exists(nii_out):
        os.remove(nii_out)
    say("  AI: TotalSegmentator %s%s" % ("fast" if fast else "full resolution", ", in 3 chunks" if split else ""))
    log_path = nii_out + ".log"
    # output goes to a file, not a pipe: if the AI's main process dies, its helper processes could keep a pipe open
    # and the case would wait for ever
    with open(log_path, "w", encoding="utf-8", errors="replace") as lf:
        p = subprocess.Popen([py, "-c", code, nii_in, nii_out, "1" if fast else "0", "1" if split else "0"],
                             stdout=lf, stderr=subprocess.STDOUT, start_new_session=(os.name != "nt"))
        code_ = p.wait()
    _stop_leftover_helpers(p.pid)
    try:
        with open(log_path, encoding="utf-8", errors="replace") as lf:
            tail = [t for t in lf.read().strip().splitlines() if t.strip()][-3:]
        os.remove(log_path)
    except OSError:
        tail = []
    if code_ != 0 or not os.path.exists(nii_out):
        return False, "exit code %s: %s" % (code_, " | ".join(t.strip()[:160] for t in tail) or "no message")
    return True, ""


def _stop_leftover_helpers(pid):
    """After the AI process ends, stop any helper process it left behind (they would hold memory for nothing)."""
    import subprocess
    try:
        if os.name == "nt":
            ps = ("Get-CimInstance Win32_Process -Filter 'ParentProcessId=%d' | "
                  "ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }" % int(pid))
            subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)
        else:
            import signal
            os.killpg(int(pid), signal.SIGKILL)
    except Exception:  # noqa: BLE001 - nothing left, or not allowed: either way carry on
        pass


def body_box(img_hu, margin_mm=10.0):
    """Index box (x0, y0, z0, x1, y1, z1) around the patient's body: everything denser than -500 HU that is joined
    to the largest such piece, plus a margin. Only air and the scanner table are left out."""
    import SimpleITK as sitk
    from scipy import ndimage as ndi
    a = sitk.GetArrayViewFromImage(img_hu)
    step = 4                                              # look at every 4th voxel in-plane: plenty for a box
    sub = np.asarray(a[:, ::step, ::step]) > -500
    lab, n = ndi.label(sub)
    if n == 0:
        return None
    big = int(np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    zz, yy, xx = np.nonzero(lab == big)
    sp = np.array(img_hu.GetSpacing())
    mx, my, mz = [int(np.ceil(margin_mm / s)) for s in sp]
    size = img_hu.GetSize()
    x0, x1 = max(xx.min() * step - mx - step, 0), min(xx.max() * step + mx + step + 1, size[0])
    y0, y1 = max(yy.min() * step - my - step, 0), min(yy.max() * step + my + step + 1, size[1])
    z0, z1 = max(zz.min() - mz, 0), min(zz.max() + mz + 1, size[2])
    return int(x0), int(y0), int(z0), int(x1), int(y1), int(z1)


def free_memory_gb():
    """Memory free for new programs right now (GB), or None if it cannot be read (VesselPath's own reading)."""
    from vesselpath import aipieces
    return aipieces.free_memory_gb()


def ai_labels(img_hu, work_dir, quality, min_chunks=1):
    """TotalSegmentator 'total' on the scan, then grouped into VesselPath's label image exactly as the app's
    VesselPathLogic.segmentation_to_labels does (bones/muscles/organs/lungs as groups, every vessel class and a few
    landmarks individually; individual classes painted last).  The scan is labelled in as many pieces as the free
    memory needs, with VesselPath's own piece-by-piece code (vesselpath.aipieces, the same the app uses): a piece
    that runs out of memory makes the next try use twice as many pieces, down to the smallest pieces; quality
    'normal' falls back to 'fast' only if even that fails (as the app does)."""
    import SimpleITK as sitk
    from totalsegmentator.map_to_binary import class_map as TS_MAP
    from vesselpath import aipieces, naming

    test_fast = os.environ.get("VP_AI_TEST_FAST_SPLIT") == "1"   # testing only: pieces in fast mode
    nx, ny, nz = img_hu.GetSize()

    def run_piece_for(fast):
        def run_piece(k0, k1):
            sub = sitk.RegionOfInterest(img_hu, [nx, ny, k1 - k0], [0, 0, k0]) if (k0, k1) != (0, nz) else img_hu
            s_in = os.path.join(work_dir, "_ai_input.nii.gz")
            s_out = os.path.join(work_dir, "_ai_labels.nii.gz")
            sitk.WriteImage(sub, s_in)
            try:
                ok, why = _run_totalsegmentator(s_in, s_out, fast=fast, split=False)
                if not ok:
                    raise RuntimeError(why)
                lab = sitk.ReadImage(s_out)
                if lab.GetSize() != sub.GetSize() or not np.allclose(lab.GetSpacing(), sub.GetSpacing(), atol=1e-3):
                    lab = sitk.Resample(lab, sub, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
                return sitk.GetArrayFromImage(lab).astype(np.uint16)
            finally:
                for p_ in (s_in, s_out):
                    try:
                        os.remove(p_)
                    except OSError:
                        pass
        return run_piece

    note = ""
    fast = (quality == "fast")
    log = lambda m: say("  " + m)
    try:
        arr, pinfo = aipieces.label_in_pieces(img_hu.GetSize(), img_hu.GetSpacing(), fast, run_piece_for(fast),
                                              min_pieces=min_chunks if (not fast or test_fast) else 1, log=log)
    except RuntimeError as e:
        if fast:
            raise RuntimeError("AI labelling failed: %s" % e)
        note = "full-resolution AI did not fit even in the smallest pieces (%s); retried in fast mode, as the app does" % e
        say("  " + note)
        quality, fast = "fast", True
        try:
            arr, pinfo = aipieces.label_in_pieces(img_hu.GetSize(), img_hu.GetSpacing(), True, run_piece_for(True),
                                                  min_pieces=min_chunks if test_fast else 1, log=log)
        except RuntimeError as e2:
            raise RuntimeError("AI labelling failed: %s" % e2)
    seam_info = None
    if pinfo["pieces"] > 1:
        seam_info = dict(pinfo)
        seam_info["seam_z_mm"] = [round(float(img_hu.TransformContinuousIndexToPhysicalPoint((0.0, 0.0, c - 0.5))[2]), 1)
                                  for c in pinfo["cut_slices"]]
        seam_info["tries"] = pinfo["failed_tries"]
        if test_fast:
            seam_info["test_mode_fast_ai"] = True
    elif pinfo["failed_tries"]:
        note = (note + "; " if note else "") + "AI tries that failed first: " + "; ".join(pinfo["failed_tries"])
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
    # each AI class belongs to exactly one group, so a look-up table gives the same result as painting the groups
    # one by one, with one pass over the scan and no extra full-size masks
    lut = np.zeros(int(arr.max()) + 1, np.uint16)
    cmap = {}
    for k, cls in enumerate(sorted(groups, key=lambda g: (not g.endswith("_union"), g))):
        lut[groups[cls]] = k + 1
        cmap[k + 1] = cls
    out = lut[arr]
    del arr
    lab_img = sitk.GetImageFromArray(out)
    lab_img.CopyInformation(img_hu)
    return lab_img, cmap, quality, note, seam_info is not None, seam_info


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
def run(scan_path, seg_path, out_dir, engine, ai="normal", big_mode="auto", reuse_ai=None):
    global CASE_NAME
    sys.path.insert(0, engine)
    import SimpleITK as sitk
    from scipy import ndimage as ndi
    from scipy.spatial import cKDTree
    from vesselpath import case as vcase, checks, surface as vsurf, segment as vseg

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
        # stored as HU + 1024?  Judged by fat, which every body scan has: true HU puts it near -100, shifted values
        # near +920 (the old rule, 5th percentile above -200, was fooled by the -2000 border outside the scan circle)
        fat_true = float(np.mean((samp >= -150) & (samp <= -50)))
        fat_shift = float(np.mean((samp >= 874) & (samp <= 974)))
        offset = 1024 if (fat_shift > 0.01 and fat_shift > 3.0 * fat_true) else 0
        R["scan"] = {"size_xyz": list(raw.GetSize()), "spacing_xyz_mm": [round(s, 4) for s in raw.GetSpacing()],
                     "slice_thickness_mm": round(raw.GetSpacing()[2], 3), "stored_type": raw.GetPixelIDTypeAsString(),
                     "stored_value_p5": round(p5, 1), "stored_value_median": round(p50, 1),
                     "fat_range_share_true_hu": round(fat_true, 4), "fat_range_share_shifted": round(fat_shift, 4),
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
        big_scan = (int(np.prod(raw.GetSize())) > BIG_SCAN_VOXELS) if big_mode == "auto" else (big_mode == "on")
        R["scan"]["big_scan_mode"] = big_scan
        if big_scan:
            bb = body_box(img)
            ez, ey, ex = [np.nonzero(E.any(axis=ax))[0] for ax in ((1, 2), (0, 2), (0, 1))]
            if bb is not None:
                x0, y0, z0, x1, y1, z1 = bb
                # never cut into the outline (it lies inside the body anyway)
                x0, y0, z0 = min(x0, int(ex[0])), min(y0, int(ey[0])), min(z0, int(ez[0]))
                x1, y1, z1 = max(x1, int(ex[-1]) + 1), max(y1, int(ey[-1]) + 1), max(z1, int(ez[-1]) + 1)
                size0 = img.GetSize()
                img = sitk.RegionOfInterest(img, [x1 - x0, y1 - y0, z1 - z0], [x0, y0, z0])
                exp = sitk.RegionOfInterest(exp, [x1 - x0, y1 - y0, z1 - z0], [x0, y0, z0])
                E = np.ascontiguousarray(sitk.GetArrayViewFromImage(exp) > 0)
                kept = float(np.prod(img.GetSize())) / float(np.prod(size0))
                R["scan"]["body_crop"] = {"index_box_xyz": [x0, y0, z0, x1, y1, z1], "kept_share": round(kept, 3),
                                          "cropped_size_xyz": list(img.GetSize())}
                R["notes"].append("big scan: cropped to the body (+10 mm) before processing, keeping %.0f%% of the "
                                  "voxels; only air and the scanner table were left out, values unchanged" % (100 * kept))
                say("  big scan: cropped to the body, %.0f%% of the voxels kept" % (100 * kept))
        raw = None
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
    def refuse(e_, when):
        """VesselPath refused the scan (e.g. no contrast): record why, with an independent measurement of the blood
        brightness inside the expert's outline, and stop - a correct refusal, not a crash."""
        av = sitk.GetArrayViewFromImage(img)
        core = ndi.binary_erosion(E, iterations=2)
        core = core if core.sum() > 100 else E
        ring = ndi.binary_dilation(E, iterations=12) & ~ndi.binary_dilation(E, iterations=6)
        tis = np.asarray(av[ring], np.float32)
        tis = tis[(tis > -50) & (tis < 120)]
        R["refused"] = {"reason": str(e_), "when": when,
                        "blood_in_expert_outline_hu": round(float(np.median(np.asarray(av[core], np.float32))), 1),
                        "soft_tissue_near_it_hu": round(float(np.median(tis)), 1) if tis.size else None}
        R["status"] = "refused"
        R["scoring_version"] = SCORING_VERSION
        R["time_min"] = dict(STEP_TIMES)
        R["peak_memory_gb"] = peak_memory_gb()
        say("  VesselPath refused this scan (%s): %s" % (when, e_))
        return R

    with Step("quick scan check before the AI (as the app does)"):
        try:
            R["precheck"] = {k: round(float(v), 4) for k, v in vseg.precheck_scan(img, [click], "CT").items()}
        except Exception as e_:  # noqa: BLE001
            if type(e_).__name__ != "ScanNotSuitable":
                raise
            return refuse(e_, "in the quick check before the AI step")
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
    ai_split = False
    if ai != "off":
        with Step("AI labels (TotalSegmentator, as in the app)"):
            inf = None
            if reuse_ai:
                # what the earlier run used: its ai_info.json, or (older runs) the AI part of its report
                import glob as _glob
                olds = sorted(_glob.glob(os.path.join(reuse_ai, "report_v*.json")), key=os.path.getmtime)
                olds += [p_ for p_ in [os.path.join(reuse_ai, "report.json")] if os.path.exists(p_)]
                R_old = {}
                if olds:
                    try:
                        with open(olds[-1], encoding="utf-8") as f_:
                            R_old = json.load(f_)
                    except Exception:  # noqa: BLE001
                        R_old = {}
                prev_off = (R_old.get("scan") or {}).get("hu_offset_removed")
                try:
                    with open(os.path.join(reuse_ai, "ai_info.json"), encoding="utf-8") as f_:
                        inf = json.load(f_)
                except Exception:  # noqa: BLE001
                    a_old = R_old.get("ai") or {}
                    inf = ({"cmap": a_old["label_values"], "quality": a_old.get("quality"), "note": a_old.get("note", ""),
                            "split": int(a_old.get("chunks", 1) or 1) > 1, "seam_info": None}
                           if a_old.get("label_values") and a_old.get("quality") else None)
                if inf is None or not os.path.exists(os.path.join(reuse_ai, "ai_labels.nrrd")):
                    R["notes"].append("earlier AI labels not re-used: their record is missing - the AI was run again")
                    reuse_ai = None
                elif inf.get("split") and not inf.get("seam_info"):
                    # only if the earlier run read the scan the same way (CT number offset) and did not use the
                    # old 3-chunk method
                    R["notes"].append("earlier AI labels not re-used: they were made with the old 3-chunk method - "
                                      "the AI was run again in memory-sized pieces")
                    reuse_ai = None
                elif prev_off is None or int(prev_off) != int(R["scan"]["hu_offset_removed"]):
                    R["notes"].append("earlier AI labels not re-used: that run read the CT numbers differently "
                                      "(offset %s, now %s) - the AI was run again" % (prev_off, R["scan"]["hu_offset_removed"]))
                    reuse_ai = None
                if reuse_ai is None:
                    say("  " + R["notes"][-1])
            if reuse_ai:
                # re-scoring: take the AI result of an earlier run of this same case (same AI, same scan)
                lab_img = sitk.ReadImage(os.path.join(reuse_ai, "ai_labels.nrrd"))
                if lab_img.GetSize() != img.GetSize() or not np.allclose(lab_img.GetOrigin(), img.GetOrigin(), atol=1e-3):
                    lab_img = sitk.Resample(lab_img, img, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
                cmap = {int(k): v for k, v in inf["cmap"].items()}
                q_used, ai_note, ai_split, seam_info = inf["quality"], inf.get("note", ""), inf["split"], inf.get("seam_info")
                R["notes"].append("AI labels re-used from the earlier run of this case (same AI, same scan)")
                say("  " + R["notes"][-1])
            else:
                lab_img, cmap, q_used, ai_note, ai_split, seam_info = ai_labels(img, out_dir, ai, min_chunks=MIN_CHUNKS)
            c.set_labels(lab_img, cmap, fast=(q_used == "fast"))
            if q_used == "fast":
                bone_margin = 2.0                             # the app raises the bone margin in fast mode
            R["ai"].update({"quality": q_used, "classes": len(cmap), "note": ai_note,
                            "chunks": (seam_info or {}).get("pieces", 1) if ai_split else 1,
                            "vessel_classes": sorted(v for v in cmap.values() if not v.endswith("_union"))})
            if ai_note:
                R["notes"].append(ai_note)
            sitk.WriteImage(lab_img, os.path.join(out_dir, "ai_labels.nrrd"), True)
            with open(os.path.join(out_dir, "ai_info.json"), "w", encoding="utf-8") as f_:
                json.dump({"cmap": {str(k): v for k, v in cmap.items()}, "quality": q_used, "note": ai_note,
                           "split": ai_split, "seam_info": seam_info}, f_, indent=1, default=_js)
            R["ai"]["label_values"] = {str(k): v for k, v in cmap.items()}
    seam_zone_of = None
    if ai_split:
        seams = list((seam_info or {}).get("seam_z_mm") or [])
        SEAM_HALF_MM = SEAM_ZONE_HALF_MM

        def seam_zone_of(z, _s=seams):
            z = np.asarray(z, float)
            return np.any([np.abs(z - zs) <= SEAM_HALF_MM for zs in _s], axis=0)
        R["seam_check"] = {"seam_z_mm": [round(z, 1) for z in seams], "zone_half_width_mm": SEAM_HALF_MM,
                           "how": ("AI in %d pieces cut along the slices, each labelled with %.0f mm of extra scan above "
                                   "and below the part kept; accuracy inside the +-%.0f mm zones around the cuts is "
                                   "compared with accuracy elsewhere in the same scan"
                                   % ((seam_info or {}).get("pieces", 0), (seam_info or {}).get("context_mm", 80.0), SEAM_HALF_MM)),
                           "pieces": seam_info}
    with Step("scan check"):
        chk = c.run_scan_check()
    with Step("finding vessels"):
        try:
            c.find_vessels(seeds=[click], bone_margin_mm=bone_margin)
        except Exception as e_:  # noqa: BLE001
            if type(e_).__name__ != "ScanNotSuitable":
                raise
            return refuse(e_, "when finding the vessels")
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
        if lab_img is not None:
            try:
                R["aorta_tree_only"] = aorta_tree_scores(V, E, la, cmap, sp)
            except Exception as e_:  # noqa: BLE001 - an extra score must never cost the case
                R["notes"].append("aorta-tree score not computed: %s" % e_)
        if seam_zone_of is not None:
            # patient z of every slice of the comparison box -> seam-zone slices
            zc = np.array([img.TransformContinuousIndexToPhysicalPoint((0.0, 0.0, float(k)))[2]
                           for k in range(box[0].start, box[0].start + Eb.shape[0])])
            zin = seam_zone_of(zc)
            Eb_in, Vb_in = Eb[zin], Vb[zin]
            Eb_out, Vb_out = Eb[~zin], Vb[~zin]
            reg_in, reg_out = region[zin], region[~zin]
            ko_in, ko_out = (extra_known[zin], extra_known[~zin])

            def _ov(Ex, Vx, rg, kn):
                b_ = int((Ex & Vx).sum())
                nE_ = int(Ex.sum())
                nV_ = int((Vx & rg).sum() - kn.sum())
                return {"outline_ml": round(nE_ * vox / 1000.0, 2),
                        "found_share": round(b_ / max(nE_, 1), 4) if nE_ else None,
                        "dice_arteries": round(2.0 * b_ / max(nE_ + nV_, 1), 4) if nE_ else None}
            R["seam_check"]["inside_zones"] = _ov(Eb_in, Vb_in, reg_in, ko_in)
            R["seam_check"]["outside_zones"] = _ov(Eb_out, Vb_out, reg_out, ko_out)
            mz = []
            for p_ in missed_real:
                zi = p_.get("center_ras_mm", [0, 0, None])[2]
                if zi is not None and bool(seam_zone_of(np.array([zi]))[0]):
                    mz.append(p_)
            R["seam_check"]["missed_stretches_in_zones"] = len(mz)
        if R["scan"].get("body_crop"):
            # no vessel may touch a side of the body crop that is not also a side of the original scan
            x0, y0, z0, x1, y1, z1 = R["scan"]["body_crop"]["index_box_xyz"]
            sz0 = R["scan"]["size_xyz"]
            touch = 0
            if x0 > 0:
                touch += int(V[:, :, 0].sum())
            if x1 < sz0[0]:
                touch += int(V[:, :, -1].sum())
            if y0 > 0:
                touch += int(V[:, 0, :].sum())
            if y1 < sz0[1]:
                touch += int(V[:, -1, :].sum())
            if z0 > 0:
                touch += int(V[0].sum())
            if z1 < sz0[2]:
                touch += int(V[-1].sum())
            R["scan"]["body_crop"]["vessel_voxels_on_cut_sides"] = touch
            if touch:
                R["notes"].append("WARNING: %d vessel voxels touch a side of the body crop - the crop may have cut "
                                  "something; check overview.png" % touch)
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
            if seam_zone_of is not None:
                zf = seam_zone_of(P[:, 2])
                out["seam_zone_sideways"] = stats(d[near & side & zf])
                out["outside_seam_zone_sideways"] = stats(d[near & side & ~zf])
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


def write_refused_text(R, path):
    s, rf = R["scan"], R["refused"]
    L = ["VesselPath accuracy test - AVT case %s" % R["case"], "=" * 72,
         "Scan:   %d x %d x %d voxels, %.2f x %.2f mm in-plane, slices %.2f mm apart%s"
         % (tuple(s["size_xyz"]) + tuple(s["spacing_xyz_mm"]) + (", CT values had +1024 removed (file unchanged)"
                                                                  if s["hu_offset_removed"] else "",)),
         "Expert outline: %.1f ml" % R["expert"]["volume_ml"], "",
         "RESULT: VesselPath REFUSED this scan %s (a correct refusal, not a crash). Its message:"
         % rf.get("when", ""), "",
         "   " + rf["reason"], "",
         "Independent check (measured here, not by VesselPath): blood inside the expert's outline %s HU, soft tissue "
         "around it %s HU." % (rf["blood_in_expert_outline_hu"], rf["soft_tissue_near_it_hu"]),
         "This case is counted separately in the summary, not in the accuracy figures."]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


AORTA_TREE_MM = 15.0   # rule fixed in advance (2026-12-12, before any score with it was seen in this test run):
                       # the AI's main arteries plus the first 15 mm of their branches


def aorta_tree_scores(V, E, la, cmap, sp, tree_mm=AORTA_TREE_MM):
    """'Aorta tree only' score. What the experts outline in AVT is the aorta tree; VesselPath models every connected
    vessel. So VesselPath's vessels are cut down to the aorta tree by a rule fixed in advance, WITHOUT looking at the
    expert outline: keep its vessels within 15 mm of what the AI labels as main arteries (its 'systemic artery'
    classes: aorta, brachiocephalic trunk, carotid, subclavian, iliac arteries ...), and drop what the AI labels as
    veins, heart or lungs. That part is compared with the outline over the whole scan (Dice, as the challenges score).
    The AI's own main-artery labels are scored the same way, for comparison. V, E, la: arrays on the same grid."""
    import SimpleITK as sitk
    from vesselpath import naming as vnaming
    kind = lambda v: vnaming.TS_VESSELS[v][1] if v in vnaming.TS_VESSELS else None
    main = [k for k, v in cmap.items() if kind(v) == "systemic artery"]
    other = [k for k, v in cmap.items() if v in ("heart", "lung_union") or kind(v) not in (None, "systemic artery", "unknown")]
    A = np.isin(la, main)
    if not A.any():
        return None
    N = np.isin(la, other)
    U_ = V | A
    zz, yy, xx = [np.nonzero(U_.any(axis=ax))[0] for ax in ((1, 2), (0, 2), (0, 1))]
    del U_
    m = np.ceil((tree_mm + 2.0) / np.asarray(sp)).astype(int)
    box = (slice(max(zz[0] - m[0], 0), zz[-1] + m[0] + 1), slice(max(yy[0] - m[1], 0), yy[-1] + m[1] + 1),
           slice(max(xx[0] - m[2], 0), xx[-1] + m[2] + 1))
    a_img = sitk.GetImageFromArray(A[box].astype(np.uint8))
    a_img.SetSpacing(tuple(float(v) for v in np.asarray(sp)[::-1]))
    D = sitk.GetArrayFromImage(sitk.SignedMaurerDistanceMap(a_img, insideIsPositive=False, squaredDistance=False,
                                                            useImageSpacing=True))
    T = np.zeros(V.shape, bool)
    T[box] = V[box] & (D <= tree_mm) & ~N[box]
    del D
    nE = int(E.sum())
    vox = float(np.prod(sp)) / 1000.0
    tE, aE = int((T & E).sum()), int((A & E).sum())
    return {"rule": "VesselPath's vessels within %.0f mm of the AI's main arteries (%s), minus what the AI labels as "
                    "veins, heart or lungs; chosen without the expert outline, fixed in advance; Dice over the whole scan"
                    % (tree_mm, ", ".join(sorted(cmap[k] for k in main))),
            "dice": round(2.0 * tE / max(int(T.sum()) + nE, 1), 4), "found_share": round(tE / max(nE, 1), 4),
            "kept_ml": round(int(T.sum()) * vox, 1), "all_vessels_dice": round(2.0 * int((V & E).sum()) / max(int(V.sum()) + nE, 1), 4),
            "ai_main_arteries_dice": round(2.0 * aE / max(int(A.sum()) + nE, 1), 4),
            "ai_main_arteries_found_share": round(aE / max(nE, 1), 4)}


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
    at = R.get("aorta_tree_only")
    if at:
        add("   aorta tree only (whole scan):   %.3f overlap, %s found  - VesselPath's vessels within 15 mm of the AI's"
            % (at["dice"], pct(at["found_share"])))
        add("                                   main arteries, minus AI veins/heart/lungs (rule fixed in advance, outline")
        add("                                   not used). Same way: all VesselPath vessels %.3f; the AI's own main"
            % at["all_vessels_dice"])
        add("                                   arteries %.3f (found %s)." % (at["ai_main_arteries_dice"],
                                                                         pct(at["ai_main_arteries_found_share"])))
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
    bc = s.get("body_crop")
    sc = R.get("seam_check")
    if bc or sc:
        add("4. BIG-SCAN MODE (to fit in memory) AND ITS EFFECT")
        if bc:
            add("   body crop: %.0f%% of the voxels kept (only air and table left out); vessel voxels on the cut sides: %d %s"
                % (100 * bc["kept_share"], bc.get("vessel_voxels_on_cut_sides", -1),
                   "(good: nothing was cut)" if bc.get("vessel_voxels_on_cut_sides", 1) == 0 else "(CHECK overview.png)"))
        if sc:
            pz = sc.get("pieces") or {}
            add("   AI ran in %s pieces (%.1f GB free at the start), cut at z = %s mm; each piece saw %.0f mm of extra "
                "scan above and below the part kept." % (pz.get("pieces", "?"), pz.get("free_memory_gb_at_start") or float("nan"),
                                                         ", ".join("%.0f" % z for z in sc["seam_z_mm"]), pz.get("context_mm", 80.0)))
            for t in pz.get("tries") or []:
                add("   (earlier try: %s)" % t)
            add("   Accuracy within +-%.0f mm of the joins compared with the rest of the scan:" % sc["zone_half_width_mm"])
            iz, oz = sc.get("inside_zones", {}), sc.get("outside_zones", {})
            add("   %-22s %12s %12s" % ("", "near joins", "elsewhere"))
            add("   %-22s %12s %12s" % ("outlined vessel (ml)", iz.get("outline_ml"), oz.get("outline_ml")))
            add("   %-22s %12s %12s" % ("found", pct(iz.get("found_share")), pct(oz.get("found_share"))))
            add("   %-22s %12s %12s" % ("Dice, arteries only", iz.get("dice_arteries"), oz.get("dice_arteries")))
            wi = (R["wall_final"] or {}).get("seam_zone_sideways", {})
            wo = (R["wall_final"] or {}).get("outside_seam_zone_sideways", {})
            add("   %-22s %12s %12s" % ("wall offset (median)", mm(wi.get("median_mm")), mm(wo.get("median_mm"))))
            add("   %-22s %12s %12s" % ("wall within 1 mm", pct(wi.get("within_1mm")), pct(wo.get("within_1mm"))))
            add("   missed stretches near the joins: %d" % sc.get("missed_stretches_in_zones", 0))
        add("")
    add("%d. SCAN CHECK (VesselPath's own verdict): %s" % (5 if (bc or sc) else 4, R["vesselpath"].get("scan_check_verdict")))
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
    ap.add_argument("--reuse-ai", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--big-mode", choices=["auto", "on", "off"], default="auto",
                    help="crop to the body first: auto (scans over %d million voxels), on, off" % (BIG_SCAN_VOXELS // 10**6))
    ap.add_argument("--min-chunks", type=int, default=1, help=argparse.SUPPRESS)
    ap.add_argument("--ai", choices=["normal", "fast", "off"], default="normal",
                    help="AI labels like the app: normal (default; falls back to fast), fast, or off")
    a = ap.parse_args()
    global MIN_CHUNKS
    MIN_CHUNKS = max(1, a.min_chunks)
    os.makedirs(a.out, exist_ok=True)
    keep_ai = bool(a.reuse_ai) and os.path.abspath(a.reuse_ai) == os.path.abspath(a.out)
    for old in ("report.json", "report.txt", "failed.json", "vesselpath.log", "_ai_input.nii.gz", "_ai_labels.nii.gz",
                "_ai_slab_input.nii.gz", "_ai_slab_labels.nii.gz", "ai_info.json",
                "ai_labels.nrrd", "overview.png"):
        if keep_ai and old in ("ai_info.json", "ai_labels.nrrd"):
            continue                      # about to be re-used (and rewritten after this run)
        p = os.path.join(a.out, old)
        if os.path.exists(p):
            os.remove(p)
    try:
        R = run(a.scan, a.outline, a.out, os.path.abspath(a.engine), a.ai, a.big_mode, a.reuse_ai)
    except MemoryError:
        R = {"case": CASE_NAME, "status": "failed", "reason": "ran out of memory", "time_min": dict(STEP_TIMES),
             "peak_memory_gb": peak_memory_gb()}
    except Exception as e:  # noqa: BLE001
        R = {"case": CASE_NAME, "status": "failed", "reason": "%s: %s" % (type(e).__name__, e),
             "traceback": traceback.format_exc()[-4000:], "time_min": dict(STEP_TIMES), "peak_memory_gb": peak_memory_gb()}
    if R.get("status") in ("ok", "refused"):
        with open(os.path.join(a.out, "report.json"), "w", encoding="utf-8") as f:
            json.dump(R, f, indent=1, default=_js)
        (write_text if R["status"] == "ok" else write_refused_text)(R, os.path.join(a.out, "report.txt"))
        say("REPORT WRITTEN: " + os.path.join(a.out, "report.txt"))
        return 0
    with open(os.path.join(a.out, "failed.json"), "w", encoding="utf-8") as f:
        json.dump(R, f, indent=1, default=_js)
    say("FAILED: %s" % R.get("reason"))
    return 2


if __name__ == "__main__":
    sys.exit(main())
