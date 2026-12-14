"""Find the blood-filled vessel lumen in a scan, keeping as much detail as the
scan really contains.

Method (every number is recorded with where it came from):
  1. Measure the brightness of blood inside a known vessel (AI label such as
     the aorta, or points the user clicked inside vessels).
  2. Measure the surrounding tissue just outside that vessel.
  3. Main edge threshold = halfway between the two ("half-maximum" edge): the
     place where the image brightness crosses the middle between blood and
     tissue is taken as the vessel wall.
  4. Small vessels: thin vessels look darker than big ones (partial volume), so
     a lower threshold is allowed ONLY where the image is tube-shaped
     (multi-scale Hessian vesselness) AND the voxels connect to the main tree.
  5. Bone / other excluded structures are removed with AI labels when
     available, otherwise with an intensity heuristic (flagged as less reliable).

Nothing here changes the scan.  The output is a voxel mask on the scan's grid.
"""
from __future__ import annotations

from . import heartbeat
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np


class ScanNotSuitable(ValueError):
    """The scan cannot show the blood channel of the vessels (for example no contrast in the blood, or CT numbers
    that are not in Hounsfield units). The message says why in plain words and what to do."""


NO_CONTRAST_HU = 40.0           # blood less than this much brighter than tissue on CT: no contrast in the blood
MAX_PLAUSIBLE_VESSEL_ML = 4000.0  # all vessels of an adult body hold about 5 L of blood, mostly in small vessels


def ct_values_look_shifted(arr: np.ndarray):
    """True when CT values look stored as HU + 1024 (fat near +920 instead of -100). Fat is in almost every body
    scan; true-HU scans have hardly any voxels near +920 (only bone or contrast), shifted ones none near -100."""
    s = np.asarray(arr[::2, ::5, ::5], np.float32)
    fat_true = float(np.mean((s >= -150) & (s <= -50)))
    fat_shifted = float(np.mean((s >= 874) & (s <= 974)))
    return (fat_shifted > 0.01 and fat_shifted > 3.0 * fat_true), fat_true, fat_shifted


SHIFTED_MESSAGE = (
    "This scan's CT numbers look shifted by +1024: fat reads about +920 instead of about -100 HU (air about "
    "0 instead of -1000). VesselPath stopped instead of guessing, because bone, fat and blood would all be "
    "misjudged. Load the scan so that it shows true Hounsfield units (DICOM files do this automatically; "
    "for an NRRD or NIfTI file, subtract 1024 from its values), then find the vessels again.")


def no_contrast_message(blood: float, tissue: float) -> str:
    return (f"The blood is only {blood - tissue:.0f} HU brighter than the tissue around it (blood {blood:.0f} HU, "
            f"tissue {tissue:.0f} HU). This looks like a CT without contrast dye in the blood. VesselPath finds the "
            "blood channel by its brightness, so on this scan the blood cannot be told apart from the vessel wall, a "
            "clot or the tissue around it, and any model would be guesswork. Please use a CT angiography (contrast) "
            "scan, or an MR angiography scan.")


def precheck_scan(img, seeds: Optional[List[Sequence[float]]], modality: str = "CT", box_mm: float = 40.0):
    """Quick check BEFORE the slow AI step, with the same rules as segment_vessels: are the CT numbers shifted, and
    is there contrast dye in the blood at the clicked point(s)?  Raises ScanNotSuitable; otherwise returns a dict
    with what was measured (empty when there is no click to measure at).  Only a box around the clicks is read, so
    it is quick and small even on a whole-body scan.  The full check runs again when the vessels are found."""
    import SimpleITK as sitk

    out: Dict[str, float] = {}
    if modality != "CT":
        return out
    shifted, ft, fs = ct_values_look_shifted(sitk.GetArrayViewFromImage(img))
    out.update(fat_share_true=ft, fat_share_shifted=fs)
    if shifted:
        raise ScanNotSuitable(SHIFTED_MESSAGE)
    if not seeds:
        return out
    size = np.array(img.GetSize())
    idx = np.array([img.TransformPhysicalPointToContinuousIndex([float(v) for v in s]) for s in seeds])
    inside = np.all((idx >= 0) & (idx <= size - 1), axis=1)
    if not inside.any():
        return out
    idx = idx[inside]
    r = np.ceil(box_mm / np.array(img.GetSpacing())).astype(int)
    lo = np.maximum(np.floor(idx.min(0)).astype(int) - r, 0)
    hi = np.minimum(np.ceil(idx.max(0)).astype(int) + r + 1, size)
    if np.prod(hi - lo) > 64e6:                      # clicks far apart: the first one is enough
        lo = np.maximum(np.floor(idx[0]).astype(int) - r, 0)
        hi = np.minimum(np.ceil(idx[0]).astype(int) + r + 1, size)
    sub = sitk.RegionOfInterest(img, [int(v) for v in hi - lo], [int(v) for v in lo])
    arr = sitk.GetArrayFromImage(sub).astype(np.float32)
    pts = [list(s) for s, ok in zip(seeds, inside) if ok]
    blood, _bsd, tissue, sources = estimate_intensities(sub, arr, pts, None, modality, None)
    out.update(blood=blood, tissue=tissue)
    if blood - tissue < NO_CONTRAST_HU and not sources.get("blood_warning"):
        raise ScanNotSuitable(no_contrast_message(blood, tissue))
    return out


@dataclass
class SegmentationResult:
    mask: "object"                      # SimpleITK uint8 image, 1 = lumen
    blood: float
    blood_sd: float
    tissue: float
    threshold: float
    low_threshold: Optional[float]
    sources: Dict[str, str]
    warnings: List[str] = field(default_factory=list)
    stats: Dict[str, float] = field(default_factory=dict)
    calcium_mask: "object" = None       # SimpleITK uint8 image, 1 = calcium / very bright wall material (CT only)
    calcium_spots: List[Dict] = field(default_factory=list)
    calcium_info: Dict = field(default_factory=dict)
    unkept_tubes: List[Dict] = field(default_factory=list)   # separate tube-shaped pieces that were NOT kept
    artery_vein_cuts: List[Dict] = field(default_factory=list)   # thin artery-vein contacts that were separated
    faint_traced: List[Dict] = field(default_factory=list)   # faint vessel continuations added (see FAINT_RULE)
    wall_avoid_mask: "object" = None   # SimpleITK uint8: bone + calcium - walls are never pushed into it
    faint_voxels_lps: Optional[np.ndarray] = None   # (n, 3) centres of the voxels added by faint tracing
    edge_zones: "object" = None        # SimpleITK uint8: where the dye is fainter, zone k uses edge_zone_thresholds[k]
    edge_zone_thresholds: Dict[int, float] = field(default_factory=dict)


def _robust(vals: np.ndarray):
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med))) * 1.4826
    return med, mad


def _ball(radius_vox: Sequence[float]):
    rz, ry, rx = [max(0, int(round(r))) for r in radius_vox]
    z, y, x = np.ogrid[-rz:rz + 1, -ry:ry + 1, -rx:rx + 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        d = (z / max(rz, 1e-9)) ** 2 * (rz > 0) + (y / max(ry, 1e-9)) ** 2 * (ry > 0) + (x / max(rx, 1e-9)) ** 2 * (rx > 0)
    return d <= 1.0


def _phys_to_index(img, p):
    idx = img.TransformPhysicalPointToContinuousIndex(tuple(float(v) for v in p))
    return np.array([idx[2], idx[1], idx[0]])  # z, y, x


WIDE_VESSEL_MM = 2.0   # a clicked vessel at least this radius shows its true blood brightness in its centre


def _seed_vessel_check(arr: np.ndarray, sp: np.ndarray, c: np.ndarray, modality: str):
    """Look at the vessel under one clicked point.

    Scanner blur makes a thin vessel look darker than the blood inside it, so blood measured there is too dark and
    every vessel then comes out too wide.  Returns {'radius_mm'} of the bright vessel at the point and, if it is
    thin, {'blood_vals', 'anchor', 'dist_mm'}: blood from the centre of the nearest WIDER vessel that it joins
    (followed through voxels at least 60% as bright as the thin vessel itself; nothing is jumped).  None if the
    surroundings cannot be judged.  'Thin' is judged against the plain tissue around (5th percentile of the non-fat
    voxels within 40 mm, so it is found even around a big aneurysm), at half-way to the point's own peak."""
    from scipy import ndimage as ndi

    shape = np.array(arr.shape)
    c = np.clip(c, 0, shape - 1)
    R = np.ceil(40.0 / sp).astype(int)
    lo, hi = np.maximum(c - R, 0), np.minimum(c + R + 1, shape)
    raw = arr[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    vals = raw[raw > -30] if modality == "CT" else raw.ravel()
    if vals.size < 100:
        return None
    tis = float(np.percentile(vals, 5))
    cc = c - lo
    r1 = np.maximum(1, np.round(1.5 / sp)).astype(int)
    nb = tuple(slice(max(0, cc[i] - r1[i]), min(raw.shape[i], cc[i] + r1[i] + 1)) for i in range(3))
    sub = ndi.gaussian_filter(raw.astype(np.float32), sigma=np.maximum(0.6 / sp, 0.3))
    pk = np.array(np.unravel_index(int(np.argmax(sub[nb])), sub[nb].shape)) + [s_.start for s_ in nb]
    peak = float(sub[tuple(pk)])            # the clicked vessel's own (blur-dimmed if thin) brightness
    if peak - tis <= 1e-3:
        return None
    lab, _ = ndi.label(sub >= 0.5 * (peak + tis))
    if lab[tuple(pk)] == 0:
        return None
    comp = ndi.binary_fill_holes(lab == lab[tuple(pk)])
    edt = ndi.distance_transform_edt(np.pad(comp, 1), sampling=sp)[1:-1, 1:-1, 1:-1]
    out = {"radius_mm": float(edt[nb].max())}
    if out["radius_mm"] >= WIDE_VESSEL_MM:
        return out
    lab2, _ = ndi.label(sub >= tis + 0.6 * (peak - tis))
    if lab2[tuple(pk)] == 0:
        return out
    comp2 = ndi.binary_fill_holes(lab2 == lab2[tuple(pk)])
    edt2 = ndi.distance_transform_edt(np.pad(comp2, 1), sampling=sp)[1:-1, 1:-1, 1:-1]
    core = comp2 & (edt2 >= WIDE_VESSEL_MM + 0.5)
    if not core.any():
        return out
    cz, cy, cx = np.nonzero(core)
    dd = np.sqrt(((cz - cc[0]) * sp[0]) ** 2 + ((cy - cc[1]) * sp[1]) ** 2 + ((cx - cc[2]) * sp[2]) ** 2)
    j = int(np.argmin(dd))
    zz, yy, xx = np.ogrid[:raw.shape[0], :raw.shape[1], :raw.shape[2]]
    dj = np.sqrt(((zz - cz[j]) * sp[0]) ** 2 + ((yy - cy[j]) * sp[1]) ** 2 + ((xx - cx[j]) * sp[2]) ** 2)
    bv = raw[core & (dj <= 3.0)]
    if bv.size < 20 or float(np.median(bv)) <= peak:   # must be brighter than the blur-dimmed thin vessel
        return out
    out.update(blood_vals=bv.astype(np.float64), anchor=np.array([cz[j], cy[j], cx[j]]) + lo, dist_mm=float(dd[j]))
    return out


def estimate_intensities(img, arr: np.ndarray, seeds: Optional[List[Sequence[float]]] = None,
                         vessel_mask: Optional[np.ndarray] = None, modality: str = "CT",
                         tissue_mask: Optional[np.ndarray] = None):
    """Return blood median, blood spread, tissue median and how each was measured."""
    from scipy import ndimage as ndi

    sp = np.array(img.GetSpacing())[::-1]  # z, y, x
    sources: Dict[str, str] = {}
    core = None
    if vessel_mask is not None and vessel_mask.any():
        er = ndi.binary_erosion(vessel_mask, structure=_ball(1.0 / sp), iterations=1)
        core = er if er.sum() > 50 else vessel_mask
        blood, bsd = _robust(arr[core])
        sources["blood"] = f"median of {int(core.sum())} voxels inside the AI-labelled artery(ies), 1 mm in from the edge"
    elif seeds:
        vals_all, vals_wide, borrowed, anchors, thin = [], [], [], [], []
        shape = np.array(arr.shape)
        for s in seeds:
            c = np.round(_phys_to_index(img, s)).astype(int)
            r = np.maximum(1, np.round(1.5 / sp)).astype(int)
            sl = tuple(slice(max(0, c[i] - r[i]), min(arr.shape[i], c[i] + r[i] + 1)) for i in range(3))
            box = arr[sl].ravel()
            if box.size == 0:
                continue
            vals_all.append(box)
            chk = _seed_vessel_check(arr, sp, c, modality)
            if chk is None or chk["radius_mm"] >= WIDE_VESSEL_MM:
                vals_wide.append(box)
                anchors.append(np.clip(c, 0, shape - 1))
            else:
                thin.append(chk)
                if "blood_vals" in chk:
                    borrowed.append(chk["blood_vals"])
                    anchors.append(chk["anchor"])
        if not vals_all:
            raise ValueError("Seed points are outside the scan.")
        thin_txt = f"narrower than about {2 * WIDE_VESSEL_MM:.0f} mm"
        if vals_wide:
            v = np.concatenate(vals_wide)
            sources["blood"] = (f"median of {v.size} voxels within 1.5 mm of {len(vals_wide)} clicked point(s)"
                                + (f"; {len(thin)} other click(s) on thin vessels ({thin_txt}) not used, "
                                   "because blur makes thin vessels look darker than their blood" if thin else ""))
        elif borrowed:
            v = np.concatenate(borrowed)
            far = ", ".join(f"{t['dist_mm']:.0f}" for t in thin if "dist_mm" in t)
            sources["blood"] = (f"the clicked vessel(s) are thin ({thin_txt}) and look darker than their "
                                f"blood because of scanner blur, so blood was measured in the centre of the wider "
                                f"vessel they join ({far} mm away, followed through bright voxels only): median of "
                                f"{v.size} voxels")
        else:
            v = np.concatenate(vals_all)
            for s in seeds:
                anchors.append(np.clip(np.round(_phys_to_index(img, s)).astype(int), 0, shape - 1))
            sources["blood"] = f"median of {v.size} voxels within 1.5 mm of the {len(seeds)} clicked point(s)"
            sources["blood_warning"] = (f"The clicked vessel is thin ({thin_txt}) and no wider vessel joins "
                                        "it nearby. Scanner blur makes thin vessels look darker than their blood, so "
                                        "vessels may come out too WIDE. Click inside a bigger vessel too (or run the AI "
                                        "labels) for accurate walls.")
        blood, bsd = _robust(v)
        bsd = max(bsd, 1.0)
        core_thr = blood - 3.0 * bsd
        lab, _ = ndi.label(arr >= core_thr)
        ids = set(int(lab[tuple(a)]) for a in anchors if lab[tuple(a)] > 0)
        core = np.isin(lab, list(ids)) if ids else np.zeros(arr.shape, bool)
    else:
        raise ValueError("Need either AI vessel labels or at least one point clicked inside a vessel "
                         "to measure what blood looks like in this scan.")
    if tissue_mask is not None and tissue_mask.any():
        er = ndi.binary_erosion(tissue_mask, structure=_ball(1.0 / sp))
        tm = er if er.sum() > 200 else tissue_mask
        tvals = arr[tm]
        if modality == "CT":
            hi_t = max(100.0, blood - 2.0 * max(bsd, 10.0)) if blood > 80.0 else 100.0
            lean = tvals[(tvals > 0.0) & (tvals < hi_t)]
            if lean.size < 200:
                lean = tvals[(tvals > -30.0) & (tvals < hi_t)]
            if lean.size >= 50:
                tissue = float(np.median(lean))
                sources["tissue"] = (f"median of {int(lean.size)} non-fat voxels (> 0 HU) inside AI-labelled muscle "
                                     "(intramuscular fat <= 0 HU ignored)")
                return blood, bsd, tissue, sources
        tissue = float(np.median(tvals))
        sources["tissue"] = f"median of {int(tm.sum())} voxels inside AI-labelled muscle"
        return blood, bsd, tissue, sources
    # tissue: a ring 1-3 mm outside the vessel, ignoring fat (CT below -30 HU) and other bright things
    d3 = ndi.binary_dilation(core, structure=_ball(3.0 / sp))
    d1 = ndi.binary_dilation(core, structure=_ball(1.0 / sp))
    ring = d3 & ~d1
    vals = arr[ring]
    if modality == "CT":
        vals = vals[(vals > -30) & (vals < blood - 3 * max(bsd, 10))]
    else:
        vals = vals[vals < blood - 3 * max(bsd, 1e-3)]
    if vals.size < 20:
        tissue = 50.0 if modality == "CT" else float(np.percentile(arr, 50))
        sources["tissue"] = "too few tissue voxels near the vessel - typical soft-tissue value used (CT 50 HU)"
    else:
        tissue = float(np.median(vals))
        sources["tissue"] = f"median of {vals.size} non-fat voxels 1-3 mm outside the vessel"
    return blood, bsd, tissue, sources


def _estimate_noise_sd(arr: np.ndarray, modality: str, tissue: float, contrast: float, fallback_sd: float) -> float:
    """High-frequency quantum noise SD from 2-voxel-separated in-plane soft-tissue pairs."""
    sub = np.asarray(arr[::2, ::2, :], np.float32)
    if sub.shape[2] < 4:
        return fallback_sd
    a0, a2 = sub[:, :, :-2], sub[:, :, 2:]
    if modality == "CT":
        lo_t = -10.0
        hi_t = min(95.0, max(tissue + 45.0, tissue + 0.4 * max(contrast, 40.0)))
        max_jump = max(60.0, 0.6 * max(contrast, 40.0))
        min_sd = 1.0
    else:
        hw = 0.30 * max(abs(contrast), 1e-3)
        lo_t, hi_t = tissue - hw, tissue + hw
        max_jump = 0.6 * max(abs(contrast), 1e-3)
        min_sd = 1e-4
    d = np.abs(a2 - a0)
    ok = (a0 > lo_t) & (a0 < hi_t) & (a2 > lo_t) & (a2 < hi_t) & (d < max_jump)
    if int(ok.sum()) < 100:
        return fallback_sd
    return max(float(np.median(d[ok]) * (1.4826 / np.sqrt(2.0))), min_sd)


def _denoised_ge_slabs(arr: np.ndarray, levels: Sequence[float], sp: np.ndarray,
                       sigma_mm: float = 0.55, slab: int = 64) -> List[np.ndarray]:
    """Compute boolean masks [sm >= lvl for lvl in levels] using metric slab Gaussian smoothing."""
    from scipy import ndimage as ndi

    sigma_vox = np.clip(float(sigma_mm) / np.asarray(sp, float), 0.15, 0.85)
    nz = arr.shape[0]
    halo = max(2, int(np.ceil(3.0 * sigma_vox[0])))
    outs = [np.zeros(arr.shape, bool) for _ in levels]
    for z0 in range(0, nz, slab):
        z1 = min(nz, z0 + slab)
        a0, a1 = max(0, z0 - halo), min(nz, z1 + halo)
        sm = ndi.gaussian_filter(np.asarray(arr[a0:a1], np.float32), sigma=tuple(float(s) for s in sigma_vox))
        mid = sm[z0 - a0: z0 - a0 + (z1 - z0)]
        for out, lvl in zip(outs, levels):
            out[z0:z1] = mid >= float(lvl)
        del sm, mid
        heartbeat.tick()
    return outs


def _prune_corner_whiskers(mask: np.ndarray, keep_coords: Sequence[Sequence[int]] = (), slab: int = 64) -> np.ndarray:
    """Remove 1-voxel dead-end diagonal corner pimples (0 face neighbors and <= 1 26-neighbor) in z-slabs."""
    from scipy import ndimage as ndi

    nz = mask.shape[0]
    k6 = np.zeros((3, 3, 3), np.uint8)
    k6[1, 1, 0] = k6[1, 1, 2] = k6[1, 0, 1] = k6[1, 2, 1] = k6[0, 1, 1] = k6[2, 1, 1] = 1
    k26 = np.ones((3, 3, 3), np.uint8)
    k26[1, 1, 1] = 0
    drop = np.zeros(mask.shape, bool)
    for z0 in range(0, nz, slab):
        z1 = min(nz, z0 + slab)
        a0, a1 = max(0, z0 - 1), min(nz, z1 + 1)
        blk = mask[a0:a1].astype(np.uint8)
        m_sub = mask[z0:z1]
        if not m_sub.any():
            continue
        sl_mid = slice(z0 - a0, z0 - a0 + (z1 - z0))
        nb6 = ndi.convolve(blk, k6, mode="constant", cval=0)[sl_mid]
        nb26 = ndi.convolve(blk, k26, mode="constant", cval=0)[sl_mid]
        drop[z0:z1] = m_sub & (nb6 == 0) & (nb26 <= 1)
        del blk, nb6, nb26
        heartbeat.tick()
    if drop.any():
        for c in keep_coords:
            drop[int(c[0]), int(c[1]), int(c[2])] = False
        mask[drop] = False
    return mask


def vesselness(img, region_mask: Optional[np.ndarray], scales_mm: Sequence[float] = (0.5, 0.75, 1.0, 1.5),
               progress: Optional[Callable[[str], None]] = None, slab: int = 48,
               clamp_max: Optional[float] = None) -> np.ndarray:
    """Multi-scale Frangi vesselness (bright tubes), max over scales, values ~0..1.
    Computed in overlapping slabs along the body axis so memory stays small even for whole-body scans."""
    import SimpleITK as sitk

    arr = sitk.GetArrayViewFromImage(img)
    nz = arr.shape[0]
    sp = np.array(img.GetSpacing())
    halo = int(np.ceil(4 * max(scales_mm) / sp[2])) + 2
    out = np.zeros(arr.shape, np.float32)
    f = sitk.ObjectnessMeasureImageFilter()
    f.SetObjectDimension(1)
    f.SetBrightObject(True)
    f.SetScaleObjectnessMeasure(False)
    f.SetAlpha(0.5)
    f.SetBeta(0.5)
    # one global "structure" constant per scale, from a sample of the image (keeps slabs consistent)
    sample = np.asarray(arr[::max(1, nz // 16)], np.float32)
    if clamp_max is not None:
        sample = np.minimum(sample, float(clamp_max))
    gam = {}
    for s in scales_mm:
        sm = sitk.SmoothingRecursiveGaussian(sitk.GetImageFromArray(sample), float(s))
        a = sitk.GetArrayViewFromImage(sm) * float(s * s)
        gam[s] = float(max(1e-3, 0.25 * (np.percentile(a, 99.9) - np.percentile(a, 50.0))))
    for z0 in range(0, nz, slab):
        z1 = min(nz, z0 + slab)
        a0, a1 = max(0, z0 - halo), min(nz, z1 + halo)
        sub_arr = np.asarray(arr[a0:a1], np.float32)
        if clamp_max is not None:
            sub_arr = np.minimum(sub_arr, float(clamp_max))
        sub = sitk.GetImageFromArray(sub_arr)
        sub.SetSpacing(img.GetSpacing())
        best = None
        for s in scales_mm:
            sm = sitk.SmoothingRecursiveGaussian(sub, float(s)) * float(s * s)
            f.SetGamma(gam[s])
            v = sitk.GetArrayFromImage(f.Execute(sm)).astype(np.float32)
            best = v if best is None else np.maximum(best, v)
        out[z0:z1] = best[z0 - a0: z0 - a0 + (z1 - z0)]
        if progress:
            progress(f"vesselness {min(100, int(100 * z1 / nz))}%")
        heartbeat.tick()
    # Bright spots (calcium, stents, bone rims) are clamped above (clamp_max), so the strongest response is a real
    # tube again and can set the scale; the cut-offs used with these scores (0.12 thin branches, 0.15 inside organs)
    # were tuned for this scale.
    mx = float(out.max())
    if mx > 0:
        out /= mx
    return out


def heuristic_bone_mask(arr: np.ndarray, spacing_zyx, blood: float, blood_sd: float) -> np.ndarray:
    """Fallback when no AI bone labels: dense (cortical-bone-like) components, closed and filled.
    Calcified plaques are small, so components smaller than 0.5 ml are not treated as bone."""
    from scipy import ndimage as ndi

    dense_thr = max(700.0, blood + 4.0 * blood_sd)
    dense = arr >= dense_thr
    lab, n = ndi.label(dense, structure=np.ones((3, 3, 3)))
    if n == 0:
        return np.zeros(arr.shape, bool)
    vox_ml = float(np.prod(spacing_zyx)) / 1000.0
    sizes = ndi.sum(dense, lab, index=np.arange(1, n + 1))
    keep = np.flatnonzero(sizes * vox_ml >= 0.5) + 1
    bone = np.isin(lab, keep)
    bone = ndi.binary_closing(bone, structure=_ball(2.0 / np.asarray(spacing_zyx)))
    for z in range(bone.shape[0]):  # fill marrow inside the cortex slice by slice
        bone[z] = ndi.binary_fill_holes(bone[z])
    return bone


def _elongated(coords: np.ndarray, sp: np.ndarray, ratio: float = 4.0) -> bool:
    if len(coords) < 6:
        return False
    X = coords * sp
    X = X - X.mean(0)
    ev = np.sort(np.linalg.eigvalsh(np.cov(X.T)))[::-1]
    return ev[0] >= ratio * max(ev[1], 1e-6)


CALCIUM_RULE = ("brighter than blood by at least 3 x the blood noise (SD), each spot reaching at least 5 SD, at the "
                "lumen and touching the tissue outside it (calcium sits in the wall), not on or next to bone. "
                "The spot's edge is put half-way between blood and the spot's own peak (half-maximum, the same rule as "
                "the lumen edge), which limits 'blooming' (CT makes calcium look bigger than it is).")
CALCIUM_SOURCES = [
    ("Patient-specific calcium thresholds of mean + k x SD are common practice, e.g. 2 SD above the mean "
     "(US patent 8649843, automated aortic calcium scoring)", "https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/8649843"),
    ("3 SD above soft tissue to exclude 99.5% of noise (Raggi et al., individual attenuation threshold)",
     "https://ctisus.com/learning/journalclub/232141"),
    ("Calcium blooming on clinical CT shrinks the apparent lumen (coronary phantom study, arXiv 2401.04215)",
     "https://arxiv.org/pdf/2401.04215"),
]



def _severs(local: np.ndarray, patch: np.ndarray, min_piece: int, far: np.ndarray) -> bool:
    """Would removing ``patch`` from the lumen ``local`` (a small box) cut a real channel in two?

    A piece counts as a channel if it reaches beyond the calcium's surroundings (``far``) AND is not tiny or runs
    on out of the box:
    a real branch leads away from the calcium, while the bright shell that blooming leaves around a spot stays
    wrapped around it and may be trimmed.  Conservative: a split that might reconnect outside the box counts."""
    from scipy import ndimage as ndi

    st26 = np.ones((3, 3, 3), dtype=bool)
    lab, n = ndi.label(local, structure=st26)
    if n == 0:
        return False
    ids = np.unique(lab[patch & local])
    ids = ids[ids > 0]
    if ids.size == 0:
        return False

    edge = np.zeros(local.shape, bool)              # box faces: a piece touching them continues outside the box
    edge[0], edge[-1] = True, True
    edge[:, 0], edge[:, -1] = True, True
    edge[:, :, 0], edge[:, :, -1] = True, True

    def channels(lab_, idx_):
        if len(idx_) == 0:
            return 0
        sizes = ndi.sum(lab_ > 0, lab_, index=idx_)
        reach = ndi.maximum(far, lab_, index=idx_) > 0
        leaves = ndi.maximum(edge, lab_, index=idx_) > 0
        return int(np.sum(reach & ((sizes >= min_piece) | leaves)))

    before = channels(lab, ids)
    after = np.isin(lab, ids) & ~patch
    alab, an = ndi.label(after, structure=st26)
    return channels(alab, np.arange(1, an + 1)) > before


def find_calcium(img, arr: np.ndarray, mask: np.ndarray, blood: float, blood_sd: float, sp: np.ndarray,
                 bone: Optional[np.ndarray] = None, wall_region: Optional[np.ndarray] = None, remove: bool = True,
                 min_piece_voxels: int = 20):
    """Very bright spots in the vessel wall: calcified plaque (or metal such as a stent if extremely bright).

    Rule: see CALCIUM_RULE.  With remove=True the spot voxels are not lumen (blood cannot be where calcium is) and
    the thin bright halo that blooming leaves just outside a spot is trimmed (only right next to calcium).
    Returns (new_mask, calcium_mask, spots, info).  Nothing in the scan is changed."""
    from scipy import ndimage as ndi

    sd = max(float(blood_sd), 10.0)
    t_det, t_peak = blood + 3.0 * sd, blood + 5.0 * sd
    st6 = ndi.generate_binary_structure(3, 1)
    vox = float(np.prod(sp))
    zz, yy, xx = np.nonzero(mask)
    info = {"rule": CALCIUM_RULE, "sources": CALCIUM_SOURCES, "detect_threshold": round(t_det, 1),
            "peak_threshold": round(t_peak, 1), "blood": round(float(blood), 1), "blood_sd": round(sd, 1)}
    calc = np.zeros(mask.shape, bool)
    if zz.size == 0:
        return mask, calc, [], info
    pad = 4
    lo = np.maximum([zz.min() - pad, yy.min() - pad, xx.min() - pad], 0)
    hi = np.minimum([zz.max() + pad + 1, yy.max() + pad + 1, xx.max() + pad + 1], mask.shape)
    box = tuple(slice(lo[i], hi[i]) for i in range(3))
    a, m = arr[box], mask[box]
    near_struct = _ball(np.maximum(1.5, sp) / sp)
    near = ndi.binary_dilation(m, structure=near_struct)
    if wall_region is not None:
        near |= wall_region[box]
    cand = (a >= t_det) & near
    if bone is not None and bone.any():
        cand &= ~ndi.binary_dilation(bone[box], structure=_ball(2.0 / sp))
    lab, n = ndi.label(cand, structure=np.ones((3, 3, 3)))
    spots: List[Dict] = []
    rejected = {"too faint (noise-like)": 0, "single voxel": 0, "not in the wall (inside the blood only)": 0}
    c_box = np.zeros(m.shape, bool)
    if n:
        for i, sl in enumerate(ndi.find_objects(lab), start=1):
            sl2 = tuple(slice(max(0, s_.start - 1), min(m.shape[k], s_.stop + 1)) for k, s_ in enumerate(sl))
            comp = lab[sl2] == i
            if comp.sum() < 2:
                rejected["single voxel"] += 1
                continue
            vals = a[sl2][comp]
            peak3 = float(np.sort(vals)[-3:].mean())
            if peak3 < t_peak:
                rejected["too faint (noise-like)"] += 1
                continue
            ring = ndi.binary_dilation(comp, structure=st6) & ~comp
            if not (ring & ~m[sl2]).any():
                rejected["not in the wall (inside the blood only)"] += 1
                continue
            t_half = 0.5 * (blood + peak3)
            core = comp & (a[sl2] >= t_half)
            if not core.any():
                continue
            c_box[sl2] |= core
            kji = np.argwhere(core).mean(0) + [s_.start + lo[k] for k, s_ in enumerate(sl2)]
            p = img.TransformContinuousIndexToPhysicalPoint([float(kji[2]), float(kji[1]), float(kji[0])])
            pk = float(vals.max())
            spots.append({"lps": [round(float(v), 2) for v in p], "volume_mm3": round(float(core.sum()) * vox, 2),
                          "peak_hu": round(pk, 0), "edge_threshold_hu": round(t_half, 0),
                          "lumen_voxels_reassigned": int((core & m[sl2]).sum()),
                          "kind": "very bright - possibly metal (stent, clip, coil)" if pk >= 2500 else "calcium"})
    calc[box] = c_box
    del lab, cand, near                     # box-sized arrays not needed below
    new = mask.copy()
    trimmed = 0
    if remove and c_box.any():
        mb = m & ~c_box
        nearc = ndi.binary_dilation(c_box, structure=near_struct)
        opened = ndi.binary_opening(mb, structure=st6, iterations=1)
        # halo = thin fringe right next to a spot (blooming); it can be as bright as blood, so brightness cannot
        # tell it apart - what protects real lumen is the channel check below, patch by patch
        cand_drop = nearc & mb & (~opened)
        drop = np.zeros_like(mb)
        if cand_drop.any():
            st26 = np.ones((3, 3, 3), dtype=bool)
            plab, pn = ndi.label(cand_drop, structure=st26)
            rb = np.maximum(3, np.ceil(5.0 / sp)).astype(int)          # look 5 mm around each patch
            for j, psl in enumerate(ndi.find_objects(plab), start=1):
                heartbeat.tick()
                bsl = tuple(slice(max(0, q.start - rb[k]), min(mb.shape[k], q.stop + rb[k])) for k, q in enumerate(psl))
                patch = plab[bsl] == j
                far = ndi.distance_transform_edt(~c_box[bsl], sampling=sp) > 3.0   # > 3 mm from the calcium
                if not _severs(mb[bsl] & ~drop[bsl], patch, min_piece_voxels, far):
                    drop[bsl] |= patch          # decided patch by patch: one risky patch no longer blocks the rest
            del plab
        del nearc, opened, cand_drop
        mb &= ~drop
        trimmed = int(drop.sum())
        fl, fn = ndi.label(mb, structure=np.ones((3, 3, 3)))
        if fn:
            # every kept piece was at least min_piece_voxels before this step, so smaller pieces now are crumbs
            # left by taking out calcium and its halo (often single voxels just outside the trimmed fringe)
            sizes = ndi.sum(mb, fl, index=np.arange(1, fn + 1))
            bad = np.flatnonzero(sizes < min_piece_voxels) + 1
            if bad.size:
                frag = np.isin(fl, bad)
                trimmed += int(frag.sum())
                mb &= ~frag
        new[box] = mb
    info.update({"spots": len(spots), "calcium_volume_mm3": round(float(c_box.sum()) * vox, 1),
                 "lumen_voxels_reassigned": int((c_box & m).sum()), "halo_voxels_trimmed": trimmed,
                 "candidates_rejected": rejected, "removed_from_lumen": bool(remove)})
    return new, calc, spots, info


AV_RULE = ("A contact between an AI-labelled artery and a contrast-filled AI-labelled vein is cut only if the scan is "
           "darker in the contact than inside both vessels by at least 30% of their brightness above the lumen edge "
           "(the two vessel walls between them, blurred together) AND the contact is narrower than both vessels "
           "(at most 0.85 x the smaller radius). A real connection (e.g. a fistula) is bright - full of contrast - and "
           "is kept.")


LUNG_RULE = ("Inside the lungs (AI lung labels, not the AI-named lung vessels) a bright voxel is kept only if the "
             "parts of the LUNG that are not bright within about 4 mm of it are mostly air (below -300 HU): vessels in "
             "the lung run through air, while a bright patch with soft tissue around it is consolidated or collapsed "
             "lung, not a vessel.  Tissue outside the lung (where a vessel enters it) is not counted, and a voxel with "
             "too little lung around it to judge is kept.  Tube shape is not asked here, because noise inside a "
             "bright patch can look tube-shaped and big lung vessels are not tube-shaped at the smallest scales.  "
             "Limit: a bright patch with aerated lung all round it (e.g. an enhancing nodule) is not recognised.")


def _lung_air_rule(arr: np.ndarray, strong: np.ndarray, lung: np.ndarray, sp: np.ndarray,
                   air_hu: float = -300.0, half_mm: float = 4.0, min_air_share: float = 0.5) -> np.ndarray:
    """Apply LUNG_RULE to strong (in place, returned): bright voxels inside the lung kept only where the non-bright
    voxels around them are mostly air.  Works in the box around the bright lung voxels only."""
    from scipy import ndimage as ndi

    cand = strong & lung
    zz, yy, xx = np.nonzero(cand)
    if not zz.size:
        return strong
    pad = np.ceil((half_mm + 1.0) / sp).astype(int)
    lo = np.maximum([zz.min(), yy.min(), xx.min()] - pad, 0)
    hi = np.minimum([zz.max(), yy.max(), xx.max()] + pad + 1, arr.shape)
    del zz, yy, xx
    box = tuple(slice(int(lo[k]), int(hi[k])) for k in range(3))
    size = tuple(int(v) for v in (2 * np.maximum(np.round(half_mm / sp), 1) + 1))
    # only what lies INSIDE the lung counts as surroundings: where a vessel enters the lung, the soft tissue of the
    # chest wall or the lung root next to it says nothing about the lung (and must not cut the vessel there)
    nb = ~strong[box] & lung[box]
    f_nb = ndi.uniform_filter(nb.astype(np.float32), size)
    f_air = ndi.uniform_filter((nb & (arr[box] < air_hu)).astype(np.float32), size)
    judged = f_nb > 0.02                     # too little lung around it to judge: kept
    soft = f_air < min_air_share * np.maximum(f_nb, 1e-6)
    del nb, f_nb, f_air
    drop = cand[box] & judged & soft
    strong[box] &= ~drop
    return strong


def _cut_bridges_in_box(sub_m: np.ndarray, sub_a: np.ndarray, sub_v: np.ndarray, sub_arr: np.ndarray,
                        sp: np.ndarray, thr_ref: float, out: np.ndarray, g0: Sequence[int], img,
                        cuts: List[Dict], bound_zero: Sequence[tuple], core_bounds: Optional[Sequence[tuple]] = None) -> int:
    """Watershed-split artery/vein kissing contacts inside one bounding box and write cuts into ``out``."""
    from scipy import ndimage as ndi
    from skimage.segmentation import watershed

    if not sub_a.any() or not sub_v.any():
        return 0
    st26 = np.ones((3, 3, 3), dtype=bool)
    markers = np.zeros(sub_m.shape, np.int32)
    markers[sub_a] = 1
    markers[sub_v] = 2
    # Pad scan/component boundaries with background so distances measure to the wall, while internal
    # sub-box cut faces replicate the mask so vessels crossing the box face are not treated as capped.
    p_m = np.pad(sub_m, 1, mode="edge")
    for ax, (b0, b1) in enumerate(bound_zero):
        if b0:
            s_ = [slice(None)] * 3
            s_[ax] = 0
            p_m[tuple(s_)] = False
        if b1:
            s_ = [slice(None)] * 3
            s_[ax] = -1
            p_m[tuple(s_)] = False
    edt = ndi.distance_transform_edt(p_m, sampling=sp)[1:-1, 1:-1, 1:-1]
    del p_m
    w = np.clip((sub_arr - 0.8 * thr_ref) / max(abs(thr_ref), 1e-3), 0.1, 2.0)
    elev = edt * w
    del w
    np.negative(elev, out=elev)
    ws = watershed(elev, markers, mask=sub_m)
    del elev, markers
    w1, w2 = (ws == 1), (ws == 2)
    seam = w2 & ndi.binary_dilation(w1, structure=st26)
    if not seam.any():
        return 0
    grp, _ = ndi.label(ndi.binary_dilation(seam, structure=st26, iterations=2) & sub_m, structure=st26)
    glab = np.where(seam, grp, 0)
    reach = np.maximum(3, np.ceil(8.0 / sp)).astype(int)
    cut_vox = 0
    for gid, gsl in enumerate(ndi.find_objects(glab), start=1):
        if gsl is None:
            continue
        heartbeat.tick()
        box = tuple(slice(max(0, q.start - reach[k]), min(sub_m.shape[k], q.stop + reach[k])) for k, q in enumerate(gsl))
        p = glab[box] == gid
        if core_bounds is not None:
            ctr = np.argwhere(p).mean(0) + [box[k].start for k in range(3)]
            if not all(core_bounds[k][0] <= ctr[k] < core_bounds[k][1] for k in range(3)):
                continue
        c_b, e_b, i_b, w1b, w2b = sub_m[box], edt[box], sub_arr[box], w1[box], w2[box]
        boundary = (w1b & ndi.binary_dilation(w2b, structure=st26)) | (w2b & ndi.binary_dilation(w1b, structure=st26))
        near = ndi.binary_dilation(p, structure=st26, iterations=4) & c_b & ~boundary
        side_a, side_v = near & w1b, near & w2b
        if side_a.sum() < 3 or side_v.sum() < 3 or not (w1b & c_b).any() or not (w2b & c_b).any():
            continue
        r_neck = float(e_b[p].max())
        r_a, r_v = float(e_b[w1b & c_b].max()), float(e_b[w2b & c_b].max())
        ratio = r_neck / max(min(r_a, r_v), 1e-6)
        neck = p | (w1b & ndi.binary_dilation(p, structure=st26))
        i_neck = float(np.median(i_b[neck]))
        i_side = min(float(np.median(i_b[side_a])), float(np.median(i_b[side_v])))
        dip = (i_side - i_neck) / max(i_side - thr_ref, 1.0)
        if not (dip >= 0.3 and ratio <= 0.85):
            continue
        g0_box = [int(g0[k]) + box[k].start for k in range(3)]
        gsl2 = tuple(slice(g0_box[k], g0_box[k] + p.shape[k]) for k in range(3))
        p_new = p & out[gsl2]
        if not p_new.any():
            continue
        out[gsl2][p_new] = False
        n_p = int(p_new.sum())
        cut_vox += n_p
        kji = np.argwhere(p_new).mean(0) + g0_box
        lps = ([round(float(v), 2) for v in img.TransformContinuousIndexToPhysicalPoint(
            [float(kji[2]), float(kji[1]), float(kji[0])])] if img is not None else None)
        cuts.append({"lps": lps, "voxels": n_p, "neck_radius_mm": round(r_neck, 2),
                     "artery_radius_mm": round(r_a, 2), "vein_radius_mm": round(r_v, 2),
                     "neck_to_vessel_ratio": round(ratio, 2), "neck_darker_by": round(dip, 2)})
    return cut_vox


def _coarse_or(arr_b: np.ndarray, blk: np.ndarray) -> np.ndarray:
    """Max-pool a 3D boolean array by integer strides ``blk`` = (bz, by, bx)."""
    s = np.array(arr_b.shape)
    rem = (-s) % blk
    if rem.any():
        arr_b = np.pad(arr_b, [(0, int(r)) for r in rem], mode="constant", constant_values=False)
    ns = np.array(arr_b.shape) // blk
    return arr_b.reshape(int(ns[0]), int(blk[0]), int(ns[1]), int(blk[1]), int(ns[2]), int(blk[2])).any(axis=(1, 3, 5))


def _free_gb() -> float:
    """Free memory in GB (assume 4 GB when it cannot be read)."""
    try:
        from .aipieces import free_memory_gb
        f = free_memory_gb()
        return float(f) if f else 4.0
    except Exception:  # noqa: BLE001
        return 4.0


def _cut_artery_vein_bridges(mask: np.ndarray, arr: np.ndarray, sp: np.ndarray, thr: float,
                             low_thr: Optional[float], artery_mask: Optional[np.ndarray],
                             vein_mask: Optional[np.ndarray], img=None):
    """Separate an AI-labelled artery and a contrast-filled AI-labelled vein where they only touch through a thin,
    darker partial-volume bridge (see AV_RULE).  Returns (mask, cut_voxels, cuts) - every cut with its place, so it
    can be checked; nothing is cut where the AI labels do not say artery on one side and vein on the other."""
    from scipy import ndimage as ndi

    cuts: List[Dict] = []
    if artery_mask is None or vein_mask is None:
        return mask, 0, cuts
    thr_ref = float(thr)
    st6 = ndi.generate_binary_structure(3, 1)
    st26 = np.ones((3, 3, 3), dtype=bool)
    a_raw = artery_mask & ~vein_mask
    v_raw = vein_mask & ~artery_mask
    a_er = ndi.binary_erosion(a_raw, structure=st6)
    v_er = ndi.binary_erosion(v_raw, structure=st6)
    a_seed = mask & (a_er if (mask & a_er).sum() >= 10 else a_raw)
    v_seed = mask & (v_er if (mask & v_er).sum() >= 10 else v_raw)
    if not a_seed.any() or not v_seed.any():
        return mask, 0, cuts
    lab, _ = ndi.label(mask, structure=st26)
    both = sorted((set(np.unique(lab[a_seed])) - {0}) & (set(np.unique(lab[v_seed])) - {0}))
    if not both:
        return mask, 0, cuts
    out = mask.copy()
    cut_vox = 0
    objs = ndi.find_objects(lab)
    for cid in both:
        heartbeat.tick()
        sl = objs[cid - 1]
        comp_shape = tuple(q.stop - q.start for q in sl)
        # The whole box at once is the exact rule; local boxes around the artery-vein contacts give nearly the same
        # cuts with a fraction of the memory (a small contact can come out differently).  So: whole box whenever it
        # fits in memory (about 60 bytes a voxel, at most 40% of the free memory), local boxes only when it would not.
        box_gb = 60.0 * float(np.prod(comp_shape)) / 1e9
        if box_gb <= 0.4 * _free_gb():
            comp = lab[sl] == cid
            cut_vox += _cut_bridges_in_box(
                comp, a_seed[sl] & comp, v_seed[sl] & comp, arr[sl], sp, thr_ref, out,
                (sl[0].start, sl[1].start, sl[2].start), img, cuts, ((True, True),) * 3)
            continue
        # Large tree: locate artery-vein proximity zones on a ~2 mm coarse grid, then solve watershed only in local +-12 mm boxes
        comp = lab[sl] == cid
        blk = np.maximum(1, np.floor(2.0 / sp).astype(int))
        a_c = _coarse_or(a_seed[sl] & comp, blk)
        v_c = _coarse_or(v_seed[sl] & comp, blk)
        m_c = _coarse_or(comp, blk)
        del comp
        iters = max(3, int(np.ceil(12.0 / float(np.min(sp * blk)))))
        zone_c = ndi.binary_dilation(a_c, structure=st26, iterations=iters) & ndi.binary_dilation(
            v_c, structure=st26, iterations=iters) & m_c
        del a_c, v_c, m_c
        if not zone_c.any():
            continue
        zone_c = ndi.binary_dilation(zone_c, structure=st26, iterations=2)
        zlab, _ = ndi.label(zone_c, structure=st26)
        del zone_c
        pad = np.ceil(12.0 / sp).astype(int)
        for zsl in ndi.find_objects(zlab):
            if zsl is None:
                continue
            c0 = [zsl[k].start * int(blk[k]) for k in range(3)]
            c1 = [min(comp_shape[k], zsl[k].stop * int(blk[k])) for k in range(3)]
            b0 = [max(0, c0[k] - int(pad[k])) for k in range(3)]
            b1 = [min(comp_shape[k], c1[k] + int(pad[k])) for k in range(3)]
            lsl = tuple(slice(b0[k], b1[k]) for k in range(3))
            gsl = tuple(slice(sl[k].start + b0[k], sl[k].start + b1[k]) for k in range(3))
            sub_m = lab[gsl] == cid
            bound_z = tuple((b0[k] == 0, b1[k] == comp_shape[k]) for k in range(3))
            core_b = tuple((c0[k] - b0[k], c1[k] - b0[k]) for k in range(3))
            cut_vox += _cut_bridges_in_box(
                sub_m, a_seed[gsl] & sub_m, v_seed[gsl] & sub_m, arr[gsl], sp, thr_ref, out,
                (gsl[0].start, gsl[1].start, gsl[2].start), img, cuts, bound_z, core_b)
            del sub_m
        del zlab
    return out, cut_vox, cuts


FAINT_RULE = ("A vessel that fades (contrast thinning out towards its far end) is followed further only through voxels "
              "that are tube-shaped (vesselness >= 0.12, as for thin vessels), at least 15% of the way from tissue to "
              "blood, and clearly brighter than their OWN surroundings (median at least 4 x the image noise above the "
              "soft tissue around them). A continuation must start at the end of a thin vessel already found (at most 4 "
              "mm wide there), run on in roughly its direction (within 50 degrees), reach at least 2 mm beyond it and "
              "be long and thin. Nothing is jumped: a stretch without such voxels (e.g. a "
              "blocked vessel) stops it. It never enters bone, calcium, AI-labelled organs or AI-labelled veins.")


def _trace_faint(arr, V, strong, excl, organs, veins, sp, img, tissue: float, contrast: float, noise: float,
                 modality: str):
    """Add faint continuations of vessels (see FAINT_RULE).  Returns (mask, pieces, voxels_added)."""
    from scipy import ndimage as ndi

    cand = (arr >= tissue + 0.15 * contrast) & (V >= 0.12) & ~strong & ~excl
    if organs is not None:
        cand &= ~organs
    if veins is not None:
        cand &= ~veins
    if not cand.any():
        return strong, [], 0
    st26 = np.ones((3, 3, 3), bool)
    shell = ndi.binary_dilation(strong, structure=st26) & ~strong
    core = cand & ~shell
    lab, n = ndi.label(core, structure=st26)
    if n == 0:
        return strong, [], 0
    shell_c = shell & cand          # only a bright, tube-shaped voxel may bridge to a vessel (no 1-voxel dark gap)
    touch = np.unique(lab[ndi.binary_dilation(shell_c, structure=st26) & core])
    touch = touch[touch > 0]
    objs = ndi.find_objects(lab)
    pad = np.ceil(6.0 / sp).astype(int)
    soft_lo = -30.0 if modality == "CT" else -np.inf
    added = np.zeros(strong.shape, bool)
    pieces = []
    for i in touch:
        sl = objs[i - 1]
        lo = np.maximum(np.array([s_.start for s_ in sl]) - pad, 0)
        hi = np.minimum(np.array([s_.stop for s_ in sl]) + pad, strong.shape)
        box = tuple(slice(lo[k], hi[k]) for k in range(3))
        comp = lab[box] == i
        nvox = int(comp.sum())
        if nvox < 3 or nvox > 3000:
            continue
        reach = float(ndi.distance_transform_edt(~strong[box], sampling=sp)[comp].max())
        if reach < 2.0:
            continue
        X = np.argwhere(comp) * sp
        ev = np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov((X - X.mean(0)).T)), 0.0))
        length, width = 3.5 * ev[-1], 3.5 * ev[-2]
        if length < 3.0 or length < 2.0 * max(width, float(sp.min())):
            continue
        # it must CONTINUE a thin vessel from its end: touch it where that vessel is at most 4 mm wide, and run
        # roughly in the same direction (a structure lying against the side of a vessel is not its continuation)
        st_box = strong[box]
        near = ndi.binary_dilation(st_box, structure=st26, iterations=2) & comp
        if not near.any():
            continue
        cpt = np.argwhere(near).mean(0)
        S_ = np.argwhere(st_box)
        loc = S_[np.linalg.norm((S_ - cpt) * sp, axis=1) <= 4.0]
        if len(loc) < 4:
            continue
        thick = ndi.distance_transform_edt(np.pad(st_box, 1), sampling=sp)[1:-1, 1:-1, 1:-1]
        if float(thick[tuple(loc.T)].max()) > 2.0:
            continue
        L_ = loc * sp
        a1 = np.linalg.eigh(np.cov((L_ - L_.mean(0)).T))[1][:, -1]
        start = X[np.linalg.norm(X - cpt * sp, axis=1) <= 6.0]      # direction where it LEAVES the vessel end
        if len(start) < 3:
            continue
        a2 = np.linalg.eigh(np.cov((start - start.mean(0)).T))[1][:, -1]
        if abs(float(a1 @ a2)) < 0.64:
            continue
        a_box = arr[box]
        ring = ~strong[box] & ~cand[box] & ~excl[box] & (a_box > soft_lo) & (a_box < tissue + 0.5 * contrast)
        if int(ring.sum()) < 30:
            continue
        if float(np.median(a_box[comp])) < float(np.median(a_box[ring])) + 4.0 * noise:
            continue
        # a faint vessel one voxel thin may hang together only through corners; fill each corner-only step with
        # the brighter in-between voxel, so its surface does not pinch and its centreline does not break
        lab6, n6 = ndi.label(comp)
        if n6 > 1:
            cross = ndi.generate_binary_structure(3, 1)
            big = n6 + 1
            mx = ndi.maximum_filter(lab6, footprint=cross)
            mn = ndi.minimum_filter(np.where(lab6 > 0, lab6, big), footprint=cross)
            link = (lab6 == 0) & (mx > 0) & (mn < big) & (mn != mx) & ~excl[box]
            comp = comp | (link & (a_box >= tissue + 0.1 * contrast))
        added[box] |= comp
        c_ = np.argwhere(comp).mean(0) + lo
        pieces.append({"voxels": nvox, "length_mm": round(float(length), 1),
                       "centre_lps": [round(float(v), 2) for v in img.TransformContinuousIndexToPhysicalPoint(
                           [float(c_[2]), float(c_[1]), float(c_[0])])]})
    if not pieces:
        return strong, [], 0
    bridge = shell_c & ndi.binary_dilation(added, structure=st26)
    added |= bridge
    out = strong | added | bridge
    # keep only pieces that really joined a vessel (a piece whose bridge failed is dropped, not counted)
    lab2, _ = ndi.label(out, structure=st26)
    joined = np.unique(lab2[strong])
    joined = joined[joined > 0]
    out &= np.isin(lab2, joined)
    kept = []
    for p_ in pieces:
        idx = np.round(img.TransformPhysicalPointToContinuousIndex(p_["centre_lps"])).astype(int)[::-1]
        idx = np.clip(idx, 0, np.array(out.shape) - 1)
        if out[tuple(idx)] or not added[tuple(idx)]:
            kept.append(p_)
    if kept:
        kept[0]["_voxels_zyx"] = np.argwhere(added & out).astype(np.int32)   # all traced voxels (taken off later)
    return out, kept, int(out.sum() - strong.sum())


FADING_RULE = ("Where the contrast dye is fainter in part of the main arteries (for example the leg or neck arteries "
               "when the scan ran ahead of the dye), the wall there is put half-way between THAT part's own blood "
               "brightness and the tissue - the same half-way rule as everywhere else, with the local blood. Blood "
               "is measured deep inside the AI-labelled main arteries (at least 1.5 mm in from their edge) in 15 mm "
               "thick slabs along the body, as the upper quarter of the brightness there (so that clot inside the AI "
               "label does not pull it down); the local edge is used only where that blood is clearly fainter (at "
               "least 15% of the blood-tissue difference) and only within 2 mm of those AI-labelled arteries, never "
               "in bone, AI-labelled organs or veins. Parts whose blood is less than 40 HU brighter than the tissue "
               "(CT) are left as they are: there the dye is too faint to place a wall.")


def _fading_zones(arr, sp, art, excl, organs, veins, tissue: float, blood: float, thr: float, contrast: float,
                  min_contrast: float, slab_mm: float = 15.0, max_zones: int = 250, noise_sd: float = 0.0):
    """Zones of the main arteries where the dye is fainter or split into a dimmer patent channel (see FADING_RULE).
    Returns (zones uint8 array or None, {zone: edge threshold}, list of plain records)."""
    from scipy import ndimage as ndi

    zz, yy, xx = np.nonzero(art)
    if zz.size == 0:
        return None, {}, []
    pad = np.ceil(3.0 / sp).astype(int) + 1
    lo = np.maximum([zz.min(), yy.min(), xx.min()] - pad, 0)
    hi = np.minimum([zz.max(), yy.max(), xx.max()] + pad + 1, arr.shape)
    del zz, yy, xx
    box = tuple(slice(int(lo[i]), int(hi[i])) for i in range(3))
    A = art[box]
    C = ndi.binary_erosion(A, structure=_ball(1.5 / sp))
    ab = arr[box]
    zones = np.zeros(A.shape, np.uint8)
    table: Dict[int, float] = {}
    recs: List[Dict] = []
    grow = _ball(2.0 / sp)
    blur_halo = _ball(1.5 / sp)
    split_grow = _ball(3.0 / sp)
    st6 = ndi.generate_binary_structure(3, 1)
    st26 = np.ones((3, 3, 3), bool)
    sigma_vox = tuple(float(s) for s in np.clip(0.55 / np.asarray(sp, float), 0.15, 0.85))
    min_split_vox = max(25, int(round(120.0 / float(np.prod(sp)))))
    step = max(1, int(round(slab_mm / sp[0])))
    for z0 in range(0, A.shape[0], step):
        z1 = min(z0 + step, A.shape[0])
        cs = C[z0:z1]
        if int(cs.sum()) < 20:
            continue
        al, _ = ndi.label(A[z0:z1], structure=st26)
        cl, cn = ndi.label(cs, structure=st26)
        a_s = ab[z0:z1]
        for i in range(1, cn + 1):
            comp = cl == i
            if int(comp.sum()) < 20:
                continue
            local = float(np.percentile(a_s[comp], 75))    # upper quarter: clot inside the label does not pull it down
            if local > blood - 0.15 * contrast:
                continue                                       # not clearly fainter: the main edge applies
            z_mid = int(lo[0]) + (z0 + z1) // 2
            if local - tissue < min_contrast:
                recs.append({"slice": z_mid, "blood": round(local, 1), "used": False,
                             "why": "hardly brighter than tissue: dye too faint, or clot"})
                continue
            if len(table) >= max_zones:
                break
            t = tissue + 0.5 * (local - tissue)
            ids = np.unique(al[comp])
            reg = np.isin(al, ids[ids > 0])
            reg = ndi.binary_dilation(reg, structure=grow)
            reg &= ~excl[box][z0:z1]
            if organs is not None:
                reg &= ~organs[box][z0:z1]
            if veins is not None:
                reg &= ~veins[box][z0:z1]
            k = len(table) + 1
            zs = zones[z0:z1]
            zs[reg & (zs == 0)] = k
            table[k] = float(t)
            recs.append({"slice": z_mid, "blood": round(local, 1), "edge": round(t, 1), "used": True})
        # Split-channel pass: a dimmer patent lumen (e.g. dissection false lumen) sharing a slab with a bright channel
        bright_s = A[z0:z1] & (a_s >= thr)
        if bright_s.any() and len(table) < max_zones:
            away = cs & ~ndi.binary_dilation(bright_s, structure=blur_halo)
            if int(away.sum()) >= 25:
                sm_s = ndi.gaussian_filter(np.asarray(a_s, np.float32), sigma=sigma_vox)
                req_c = max(min_contrast, 3.5 * noise_sd)
                dim_core = away & (sm_s >= tissue + req_c) & (sm_s < thr - 0.08 * contrast)
                dl, dn = ndi.label(dim_core, structure=st26)
                if dn:
                    bright_wall = ndi.binary_dilation(bright_s, structure=st6)
                    for j_ in range(1, dn + 1):
                        dcomp = dl == j_
                        if int(dcomp.sum()) < min_split_vox:
                            continue
                        local = float(np.percentile(a_s[dcomp], 75))
                        if local > blood - 0.15 * contrast:
                            continue
                        z_mid = int(lo[0]) + (z0 + z1) // 2
                        if local - tissue < max(min_contrast, 4.0 * noise_sd):
                            recs.append({"slice": z_mid, "blood": round(local, 1), "used": False,
                                         "why": "hardly brighter than tissue: dye too faint, or clot"})
                            continue
                        if len(table) >= max_zones:
                            break
                        t = max(tissue + 0.5 * (local - tissue), tissue + 2.5 * noise_sd)
                        reg = ndi.binary_dilation(dcomp, structure=split_grow) & A[z0:z1] & ~bright_wall
                        reg &= ~excl[box][z0:z1]
                        if organs is not None:
                            reg &= ~organs[box][z0:z1]
                        if veins is not None:
                            reg &= ~veins[box][z0:z1]
                        if not reg.any():
                            continue
                        k = len(table) + 1
                        zs = zones[z0:z1]
                        zs[reg & (zs == 0)] = k
                        table[k] = float(t)
                        recs.append({"slice": z_mid, "blood": round(local, 1), "edge": round(t, 1),
                                     "used": True, "kind": "split_channel"})
    if not table:
        return None, {}, recs
    full = np.zeros(arr.shape, np.uint8)
    full[box] = zones
    return full, table, recs


def segment_vessels(img, modality: str = "CT", seeds: Optional[List[Sequence[float]]] = None,
                    masks: Optional[Dict[str, Optional[np.ndarray]]] = None, detail: str = "max",
                    keep: str = "connected", min_component_voxels: int = 20, use_bone_heuristic: bool = True,
                    bone_margin_mm: float = 1.0, calcium: str = "wall", separate_artery_vein: bool = True,
                    trace_faint: bool = True, progress: Optional[Callable[[str], None]] = None, **_ignored) -> SegmentationResult:
    """Segment the vessel lumen.

    masks (optional, from AI labels): 'blood' arteries (measure blood), 'tissue' muscle (measure tissue),
        'organs' organs whose tissue enhances (only tube-shaped voxels allowed inside),
        'exclude' bones (+heart), 'connect' all AI-labelled vessels, 'bone' bones only
    detail : 'max'  -> main threshold + thin vessels branching off them (tube-shaped, connected)
    trace_faint: follow vessels that fade (e.g. contrast thinning out) further, judged against their own
                 surroundings and never across a gap (see FAINT_RULE)
             'main' -> main (half-maximum) threshold only
    keep   : 'connected' -> pieces touching an AI-labelled vessel or a clicked point (default)
             'all'       -> also every separate elongated piece bigger than ``min_component_voxels``
    calcium: 'wall'   -> find calcium in vessel walls and keep it OUT of the lumen (CT; default)
             'report' -> find and report it, but leave the lumen as thresholded
             'off'    -> do not look for calcium
    """
    import SimpleITK as sitk
    from scipy import ndimage as ndi

    masks = masks or {}
    def say(m):
        heartbeat.tick()
        if progress:
            progress(m)
    arr = sitk.GetArrayFromImage(img).astype(np.float32)
    sp = np.array(img.GetSpacing())[::-1]
    warnings: List[str] = []
    if modality == "CT":
        shifted, _ft, _fs = ct_values_look_shifted(arr)
        if shifted:
            raise ScanNotSuitable(SHIFTED_MESSAGE)

    say("measuring blood and tissue brightness")
    blood, bsd, tissue, sources = estimate_intensities(img, arr, seeds, masks.get("blood"), modality, masks.get("tissue"))
    if sources.get("blood_warning"):
        warnings.append(sources["blood_warning"])
    contrast = blood - tissue
    # (not when blood could only be measured in a lone thin vessel: blur makes it look darker than its blood)
    if modality == "CT" and contrast < NO_CONTRAST_HU and not sources.get("blood_warning"):
        raise ScanNotSuitable(no_contrast_message(blood, tissue))
    if modality == "CT" and contrast < 100:
        warnings.append(f"Blood is only {contrast:.0f} HU brighter than tissue. This does not look like a contrast "
                        "(angiography) scan; vessel edges will be unreliable.")
    thr = tissue + 0.5 * contrast
    sources["threshold"] = (f"half-way between blood ({blood:.0f}) and tissue ({tissue:.0f}) = {thr:.0f}"
                            + (" HU" if modality == "CT" else ""))
    noise_sd = _estimate_noise_sd(arr, modality, tissue, contrast, max(bsd, 5.0 if modality == "CT" else 1e-3))
    sources["image_noise"] = (f"{noise_sd:.1f}" + (" HU" if modality == "CT" else "")
                              + " (from neighbouring soft-tissue voxels)")

    excl = np.zeros(arr.shape, bool)
    if masks.get("exclude") is not None:
        excl |= masks["exclude"]
        if masks.get("bone") is not None and modality == "CT":
            # bright bone rim just outside the AI bone label (partial-volume cortex); blood-range voxels are kept
            near = ndi.binary_dilation(masks["bone"], structure=_ball(2.0 / sp))
            excl |= near & (arr > blood + 3.0 * max(bsd, 10.0))
            if bone_margin_mm > 0:
                excl |= ndi.binary_dilation(masks["bone"], structure=_ball(bone_margin_mm / sp))
        sources["exclusion"] = (f"AI labels: bones (and heart chambers) removed, plus a {bone_margin_mm:g} mm safety margin "
                                "around bone; bright bone rims next to bone removed")
    elif modality == "CT" and use_bone_heuristic:
        say("removing bone (intensity rule)")
        excl |= heuristic_bone_mask(arr, sp, blood, bsd)
        sources["exclusion"] = "bone removed by an intensity rule (no AI labels): less reliable next to bone"
        warnings.append("No AI bone labels were used. Vessels running right next to bone (e.g. vertebral arteries, "
                        "skull base) may be cut or still touch bone. Run the AI labelling step for better results.")

    thin_floor = min(thr, tissue + 2.5 * noise_sd)
    sm_ge_thr, sm_ge_thin = _denoised_ge_slabs(arr, (thr, thin_floor), sp)

    organs = masks.get("organs")
    need_v = (detail == "max") or (organs is not None) or (contrast < 7.0 * noise_sd)
    V = None
    seed_box = sm_ge_thr & ~excl
    if not seed_box.any():
        seed_box = (arr >= thr) & ~excl
    zz, yy, xx = np.nonzero(seed_box)
    del seed_box
    if need_v and zz.size:
        pad = np.ceil(20.0 / sp).astype(int)
        lo = np.maximum([zz.min(), yy.min(), xx.min()] - pad, 0)
        hi = np.minimum([zz.max(), yy.max(), xx.max()] + pad + 1, arr.shape)
        sl = tuple(slice(lo[i], hi[i]) for i in range(3))
        sub = sitk.GetImageFromArray(arr[sl])
        sub.SetSpacing(img.GetSpacing())
        say("measuring how tube-shaped every bright spot is (vesselness)")
        V = np.zeros(arr.shape, np.float32)
        clamp_hi = (blood + 3.0 * max(bsd, 10.0)) if modality == "CT" else None
        V[sl] = vesselness(sub, None, progress=say, clamp_max=clamp_hi)
    strong = sm_ge_thr & ~excl
    if V is not None:
        strong |= (arr >= thr) & (V >= 0.12) & sm_ge_thin & ~excl
    if organs is not None and V is not None:
        before = int((strong & organs).sum())
        strong &= ~organs | (V >= 0.15)
        sources["organs"] = (f"inside enhancing organs, skeletal muscle and lung parenchyma: only clearly "
                             f"tube-shaped voxels kept ({int((strong & organs).sum())} of {before})")

    zones, zone_thr = None, {}
    if masks.get("blood") is not None:
        say("checking for parts of the arteries where the dye is fainter")
        min_c = NO_CONTRAST_HU if modality == "CT" else 0.25 * contrast
        zones, zone_thr, fade_recs = _fading_zones(arr, sp, masks["blood"], excl, organs, masks.get("vein"), tissue,
                                                   blood, thr, contrast, min_c, noise_sd=noise_sd)
        if zones is not None:
            lut = np.full(max(zone_thr) + 1, np.inf, np.float32)
            for k_, t_ in zone_thr.items():
                lut[k_] = t_
            zi = np.nonzero(zones)
            zlo = np.maximum(np.array([zi[0].min(), zi[1].min(), zi[2].min()]) - 2, 0)
            zhi = np.minimum(np.array([zi[0].max(), zi[1].max(), zi[2].max()]) + 3, arr.shape)
            del zi
            zbox = tuple(slice(int(zlo[k]), int(zhi[k])) for k in range(3))
            # the edge test uses the scan itself (no extra smoothing): smoothing would lift the thin dark wall
            # between two channels (e.g. the flap of a dissection) above the edge and merge the channels
            zsub = zones[zbox]
            add_z = (zsub > 0) & (arr[zbox] >= lut[zsub]) & ~excl[zbox]
            if organs is not None:
                add_z &= ~organs[zbox]
            before = int(strong.sum())
            strong[zbox] |= add_z
            del zsub, add_z
            used = [r_ for r_ in fade_recs if r_["used"]]
            sources["fainter_dye"] = (
                f"{len(used)} part(s) of the main arteries have fainter dye (blood "
                f"{min(r_['blood'] for r_ in used):.0f}-{max(r_['blood'] for r_ in used):.0f} instead of {blood:.0f}); "
                f"there the edge is half-way to their own blood ({min(zone_thr.values()):.0f}-"
                f"{max(zone_thr.values()):.0f}), adding {int(strong.sum()) - before} voxels. " + FADING_RULE)
            warnings.append(f"The dye is fainter in {len(used)} part(s) of the main arteries (blood down to "
                            f"{min(r_['blood'] for r_ in used):.0f} instead of {blood:.0f}); their walls were placed "
                            "half-way to their own blood brightness (listed in case_info.json under fainter_dye).")
        skipped = [r_ for r_ in fade_recs if not r_["used"]]
        if skipped:
            warnings.append(f"In {len(skipped)} part(s) of what the AI labels as main arteries the inside is hardly "
                            f"brighter than tissue (down to {min(r_['blood'] for r_ in skipped):.0f}, tissue "
                            f"{tissue:.0f}): the dye is too faint there, or it is clot. No wall was placed from those "
                            "parts; check them (slices listed in case_info.json under fainter_dye_skipped).")
            sources["fainter_dye_skipped"] = "; ".join(f"slice {r_['slice']}: {r_['blood']:.0f}" for r_ in skipped[:40])
    low = None
    if detail == "max" and V is not None:
        low = tissue + 0.4 * contrast
        low_eff = min(thr, max(low, tissue + 2.5 * noise_sd))
        sources["low_threshold"] = (f"thin vessels: {low_eff:.0f} (40% of the way from tissue to blood, >= 2.5x noise), "
                                    "accepted only where tube-shaped, branching off the main vessels and reaching 2+ voxels away")
        say("finding thin vessels")
        weak = (arr >= low_eff) & sm_ge_thin & (V >= 0.12) & ~strong & ~excl
        if organs is not None:
            weak &= ~organs
        # "touches the main vessels" = some voxel within 1.75 voxels of them, "reaches 2+ voxels away" = some voxel
        # at least 2 voxels away. On the voxel grid both are decided by the 3x3x3 neighbourhood (distances 1, 1.41
        # and 1.73 are inside it, 2 and more outside), so one dilation gives exactly what a full distance map gave,
        # with a small fraction of the memory (a distance map of a whole-body scan took several GB)
        near1 = ndi.binary_dilation(strong, structure=np.ones((3, 3, 3), bool)).view(np.uint8)
        wl, wn = ndi.label(weak, structure=np.ones((3, 3, 3)))
        added = 0
        if wn:
            idx_ = np.arange(1, wn + 1)
            touch = ndi.maximum(near1, wl, index=idx_) > 0
            reach = ndi.minimum(near1, wl, index=idx_) == 0
            good = np.flatnonzero(reach & touch) + 1
            add = np.isin(wl, good)
            added = int(add.sum())
            strong |= add
            del add, touch, reach
        del weak, near1, wl                 # (whole-scan arrays: freed before the memory-heavy steps below)
        sources["thin_vessels"] = f"{added} voxels added as thin vessels branching off the main vessels"
    del sm_ge_thr, sm_ge_thin
    traced_pieces: List[Dict] = []
    faint_zyx = np.zeros((0, 3), np.int32)
    if detail == "max" and V is not None and trace_faint:
        say("following faint vessel ends (judged against their own surroundings)")
        strong, traced_pieces, traced_vox = _trace_faint(arr, V, strong, excl, organs, masks.get("vein"), sp, img, tissue,
                                                         contrast, noise_sd, modality)
        faint_zyx = traced_pieces[0].pop("_voxels_zyx") if traced_pieces else np.zeros((0, 3), np.int32)
        sources["faint_tracing"] = (f"{len(traced_pieces)} faint vessel continuation(s) added ({traced_vox} voxels). "
                                    + FAINT_RULE)
        if traced_pieces:
            warnings.append(f"{len(traced_pieces)} faint vessel continuation(s) were followed beyond where the vessel "
                            "drops below the normal brightness limit (listed in case_info.json under faint_tracing). "
                            "Their walls are less certain; switch off 'Follow faint vessel ends' to compare.")
    elif not trace_faint:
        sources["faint_tracing"] = "switched off"

    V = None                                # vesselness is not needed below: free it (whole scan, 4 bytes a voxel)
    lung = masks.get("lung")
    if lung is not None and modality == "CT" and (strong & lung).any():
        say("checking bright spots inside the lungs (vessels there run through air)")
        before = int((strong & lung).sum())
        strong = _lung_air_rule(arr, strong, lung, sp)
        sources["lungs"] = f"{int((strong & lung).sum())} of {before} bright voxels inside the lungs kept. " + LUNG_RULE
    say("cleaning up")
    seed_zyx = [np.clip(np.round(_phys_to_index(img, s_)).astype(int), 0, np.array(arr.shape) - 1)
                for s_ in (seeds or [])]
    strong = _prune_corner_whiskers(strong, seed_zyx)
    strong = ndi.binary_fill_holes(strong)  # enclosed cavities only (e.g. a calcium spot inside the lumen)
    av_cuts: List[Dict] = []
    if separate_artery_vein and masks.get("artery") is not None and masks.get("vein") is not None:
        say("separating arteries and veins that only touch")
        strong, av_cut, av_cuts = _cut_artery_vein_bridges(
            strong, arr, sp, thr, low, masks.get("artery"), masks.get("vein"), img)
        sources["artery_vein_contacts"] = (
            (f"{len(av_cuts)} thin artery-vein contact(s) cut ({av_cut} voxels) - each is listed under the "
             "abnormal-looking places to check. " if av_cuts else "no thin artery-vein contacts found. ") + AV_RULE)
        if av_cuts:
            warnings.append(f"{len(av_cuts)} place(s) where an artery and a vein only touched were separated (AI "
                            "labels + the rule in 'sources'). Check them in step 4; if one is a real connection "
                            "(e.g. a fistula), switch off 'Separate touching arteries and veins' and find the "
                            "vessels again.")
    elif not separate_artery_vein:
        sources["artery_vein_contacts"] = "not separated (switched off)"
    lab, n = ndi.label(strong, structure=np.ones((3, 3, 3)))
    sizes = ndi.sum(strong, lab, index=np.arange(1, n + 1)) if n else np.array([])
    big = set(int(i) + 1 for i in np.flatnonzero(sizes >= min_component_voxels))
    conn = set()
    if masks.get("connect") is not None:
        conn |= set(int(i) for i in np.unique(lab[masks["connect"] & strong]) if i > 0)
    if masks.get("blood") is not None:
        conn |= set(int(i) for i in np.unique(lab[masks["blood"] & strong]) if i > 0)
    for s_ in seeds or []:
        c = np.clip(np.round(_phys_to_index(img, s_)).astype(int), 0, np.array(arr.shape) - 1)
        if lab[tuple(c)] > 0:
            conn.add(int(lab[tuple(c)]))
    keep_ids = set(conn)
    extra = 0
    if keep == "all" or not conn:
        objs = ndi.find_objects(lab)
        for i in big - conn:
            sl_ = objs[i - 1]
            coords = np.argwhere(lab[sl_] == i)
            if _elongated(coords, sp):
                keep_ids.add(i)
                extra += 1
        if not conn:
            warnings.append("No piece touches a clicked point or an AI-labelled vessel: kept all elongated pieces.")
    mask = np.isin(lab, sorted(keep_ids))
    vox_ml = float(np.prod(sp)) / 1000.0
    found_ml = float(mask.sum()) * vox_ml
    if found_ml > MAX_PLAUSIBLE_VESSEL_ML:
        raise ScanNotSuitable(
            f"The vessel search spread into {found_ml / 1000:.1f} litres - more than all the blood vessels of a body "
            "hold - so it leaked into the tissue around the vessels. Usual causes: no or very weak contrast in the "
            "blood, or CT numbers that are not true Hounsfield units. VesselPath stopped instead of building a wrong "
            "model. Check the scan in the viewer; if it is a contrast scan, click inside a well-filled vessel and try "
            "again.")
    # separate tube-shaped pieces that were NOT kept (a blocked vessel's continuation can be among them)
    unkept = []
    if keep != "all" and n:
        objs = ndi.find_objects(lab)
        cand_ids = [i for i in np.argsort(-sizes)[:200] + 1 if i not in keep_ids and sizes[i - 1] >= max(min_component_voxels, 60)]
        for i in cand_ids:
            sl_ = objs[i - 1]
            coords = np.argwhere(lab[sl_] == i) + [s_.start for s_ in sl_]
            if not _elongated(coords, sp):
                continue
            X = coords * sp
            c0 = X.mean(0)
            w, vv = np.linalg.eigh(np.cov((X - c0).T))
            ax_ = vv[:, -1]
            t = (X - c0) @ ax_
            L = float(t.max() - t.min())
            if L < 15.0:
                continue
            ends = []
            for tt in (t.min(), t.max()):
                kji = (c0 + tt * ax_) / sp
                ends.append([round(float(v), 2) for v in img.TransformContinuousIndexToPhysicalPoint(
                    [float(kji[2]), float(kji[1]), float(kji[0])])])
            unkept.append({"length_mm": round(L, 1), "volume_mm3": round(float(sizes[i - 1]) * vox_ml * 1000, 1),
                           "ends_lps": ends})
            if len(unkept) >= 30:
                break
    calc_img, spots, cinfo = None, [], {}
    if modality == "CT" and calcium in ("wall", "report"):
        say("looking for calcium in the vessel walls")
        bone_like = masks.get("bone") if masks.get("bone") is not None else (excl if excl.any() else None)
        wall_reg = None
        if masks.get("blood") is not None:
            wall_reg = ndi.binary_dilation(masks["blood"], structure=_ball(2.0 / sp))
        mask, calc, spots, cinfo = find_calcium(img, arr, mask, blood, bsd, sp, bone_like, wall_reg,
                                                remove=(calcium == "wall"), min_piece_voxels=min_component_voxels)
        calc_img = sitk.GetImageFromArray(calc.astype(np.uint8))
        calc_img.CopyInformation(img)
        sources["calcium"] = (f"{cinfo['spots']} calcium spot(s), {cinfo['calcium_volume_mm3']} mm3"
                              + (f"; kept OUT of the lumen ({cinfo['lumen_voxels_reassigned']} bright voxels were not "
                                 f"blood, {cinfo['halo_voxels_trimmed']} halo voxels trimmed)" if calcium == "wall"
                                 else "; reported only (left in the lumen)")
                              + f". Rule: {CALCIUM_RULE}")
        if spots and calcium == "wall":
            warnings.append(f"{len(spots)} calcium spot(s) in vessel walls were kept out of the lumen. Next to them the "
                            "lumen edge is less certain (CT blooming).")
    elif modality != "CT":
        sources["calcium"] = "not checked: calcium is only visible as bright spots on CT"
    # pieces and sizes of the FINAL mask (after calcium was taken out), so they add up with volume_ml
    lab_f, n_f = ndi.label(mask, structure=np.ones((3, 3, 3), bool))
    kept_sizes = sorted((float(v) for v in np.bincount(lab_f.ravel())[1:]), reverse=True) if n_f else []
    del lab_f
    stats = {"voxels": int(mask.sum()), "volume_ml": round(float(mask.sum()) * vox_ml, 2), "pieces": int(n_f),
             "calcium_spots": len(spots), "calcium_volume_mm3": cinfo.get("calcium_volume_mm3", 0.0),
             "separate_tube_pieces_not_kept": len(unkept),
             "largest_piece_ml": round(kept_sizes[0] * vox_ml, 2) if kept_sizes else 0.0,
             "pieces_connected_to_known_vessels": len(conn), "separate_elongated_pieces_kept": extra,
             "artery_vein_contacts_cut": len(av_cuts), "faint_continuations_added": len(traced_pieces),
             "pieces_not_kept": int(n - len(keep_ids))}
    sources["kept"] = ("pieces connected to AI-labelled vessels or clicked points"
                       + (" + separate elongated pieces" if keep == "all" else "")
                       + f"; {stats['pieces_not_kept']} other bright pieces (organs, bone bits, noise) not kept")
    out = sitk.GetImageFromArray(mask.astype(np.uint8))
    out.CopyInformation(img)
    avoid = excl.copy()
    if calc_img is not None:
        avoid |= sitk.GetArrayViewFromImage(calc_img) > 0
    avoid_img = sitk.GetImageFromArray(avoid.astype(np.uint8))
    avoid_img.CopyInformation(img)
    del avoid
    res_ = SegmentationResult(out, blood, bsd, tissue, thr, low, sources, warnings, stats, calc_img, spots, cinfo,
                              unkept, av_cuts, traced_pieces)
    res_.wall_avoid_mask = avoid_img
    if zones is not None:
        zimg = sitk.GetImageFromArray(zones)
        zimg.CopyInformation(img)
        res_.edge_zones, res_.edge_zone_thresholds = zimg, dict(zone_thr)
    if len(faint_zyx):
        D_ = np.array(img.GetDirection(), float).reshape(3, 3)
        res_.faint_voxels_lps = (faint_zyx[:, ::-1] * np.array(img.GetSpacing())) @ D_.T + np.array(img.GetOrigin())
    return res_
