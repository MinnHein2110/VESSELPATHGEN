"""Scan check: can this scan actually show the vessels, and how small?

Every statement in the report says what it is based on.  Rules of thumb used
(stated in the report too):
  * a vessel must be at least ~2 voxels across to be found reliably;
  * below ~4 voxels across, a diameter measurement is rough (about +-1 voxel).
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

REGION_HINTS = {
    "head": ("brain", "skull"),
    "neck": ("thyroid_gland", "vertebrae_C"),
    "chest": ("lung_", "heart", "esophagus", "trachea"),
    "abdomen": ("liver", "spleen", "kidney", "pancreas", "stomach"),
    "pelvis": ("hip_", "sacrum", "urinary_bladder", "prostate"),
    "legs": ("femur",),
    "arms": ("humerus",),
}


def guess_modality(arr: np.ndarray) -> str:
    lo = float(np.percentile(arr, 0.5))
    hi = float(np.percentile(arr, 99.5))
    return "CT" if lo < -500 and hi < 4000 else "MR"


def scan_check(img, modality: Optional[str] = None, series=None, label_arr: Optional[np.ndarray] = None,
               class_map: Optional[Dict[int, str]] = None) -> Dict:
    import SimpleITK as sitk

    arr = sitk.GetArrayViewFromImage(img)
    sp = np.array(img.GetSpacing(), float)
    rep: Dict = {"items": [], "verdict": "", "verdict_reasons": []}
    add = lambda k, v, src: rep["items"].append({"what": k, "value": v, "based_on": src})

    mod_src = "DICOM header" if series is not None and getattr(series, "modality", "") else "intensity range"
    modality = modality or (series.modality if series is not None and series.modality in ("CT", "MR") else guess_modality(arr))
    rep["modality"] = modality
    add("Scan type", modality, mod_src)
    add("Voxel size", f"{sp[0]:.2f} x {sp[1]:.2f} x {sp[2]:.2f} mm", "image geometry")
    ext = sp * np.array(img.GetSize())
    add("Scanned box", f"{ext[0]:.0f} x {ext[1]:.0f} x {ext[2]:.0f} mm", "image geometry")
    vmax = float(sp.max())
    vmin = float(sp.min())
    detect = 2 * vmax
    measure = 3 * vmax
    rep["smallest_findable_diameter_mm"] = round(detect, 2)
    rep["reliable_diameter_from_mm"] = round(measure, 2)
    rep["reliable_diameter_from_mm_by_direction"] = {"running_along_the_thickest_voxel_side": round(3 * vmin, 2),
                                                     "running_across_it": round(3 * vmax, 2)}
    add("Smallest vessel it can find", f"about {detect:.1f} mm wide", "rule of thumb: ~2 voxels across (largest voxel side)")
    add("Diameters reliable from", (f"about {3 * vmin:.1f} mm for vessels running along the {vmax:.1f} mm voxel side, "
                                    f"{3 * vmax:.1f} mm for vessels crossing it" if vmax > 1.2 * vmin
                                    else f"about {3 * vmax:.1f} mm"),
        "3 voxels across the vessel (each vessel's own value and +/- are in the network and the export)")
    if series is not None:
        if getattr(series, "contrast_agent", ""):
            add("Contrast agent (DICOM)", series.contrast_agent, "DICOM tag (0018,0010)")
        if not getattr(series, "slice_spacing_uniform", True):
            rep["verdict_reasons"].append("uneven slice spacing (missing slices?)")
        if abs(getattr(series, "gantry_tilt", 0.0)) > 0.01:
            rep["verdict_reasons"].append(f"gantry tilt {series.gantry_tilt:.1f} deg")

    if modality == "CT":
        from .segment import ct_values_look_shifted
        shifted, fat_true, fat_shifted = ct_values_look_shifted(arr)
        if shifted:
            add("CT numbers", "look shifted by +1024 (not true Hounsfield units)",
                f"fat-range voxels: {100 * fat_shifted:.1f}% near +920, {100 * fat_true:.1f}% near -100 (fat is about -100 HU)")
            rep["verdict_reasons"].append("CT numbers look shifted by +1024: load the scan in true Hounsfield units")
    contrast = None
    if modality == "CT" and label_arr is not None and class_map:
        inv = {v: k for k, v in class_map.items()}
        for cls in ("aorta", "iliac_artery_left", "common_carotid_artery_left", "pulmonary_artery"):
            if cls in inv and np.any(label_arr == inv[cls]):
                hu = float(np.median(arr[label_arr == inv[cls]]))
                contrast = hu
                add(f"Blood brightness in the {cls.replace('_', ' ')}", f"{hu:.0f} HU",
                    "median inside the AI-labelled vessel (non-contrast blood is ~30-60 HU)")
                break
        if "inferior_vena_cava" in inv and np.any(label_arr == inv["inferior_vena_cava"]):
            hu = float(np.median(arr[label_arr == inv["inferior_vena_cava"]]))
            add("Blood brightness in the inferior vena cava", f"{hu:.0f} HU",
                "median inside the AI-labelled vein - tells whether veins are filled with contrast too")
        regions = []
        present = set(class_map[int(k)] for k in np.unique(label_arr) if int(k) in class_map)
        for reg, hints in REGION_HINTS.items():
            if any(any(h in p for p in present) for h in hints):
                regions.append(reg)
        if regions:
            add("Body regions in the scan", ", ".join(regions), "organs and bones recognised by the AI labels")
    elif modality == "CT":
        p999 = float(np.percentile(arr, 99.9))
        add("Brightest 0.1% of voxels", f"above {p999:.0f} HU", "image histogram (bone and contrast blood are both bright)")
    else:
        add("Contrast", "MR brightness has no fixed units", "judged from the points you click inside vessels")

    if modality == "CT" and contrast is not None:
        if contrast >= 200:
            add("Contrast in arteries", "yes", f"{contrast:.0f} HU >= 200 HU")
        elif contrast >= 130:
            add("Contrast in arteries", "weak", f"{contrast:.0f} HU (130-200 HU)")
            rep["verdict_reasons"].append("weak contrast: vessel edges less certain")
        else:
            add("Contrast in arteries", "no", f"{contrast:.0f} HU < 130 HU")
            rep["verdict_reasons"].append("no contrast in the arteries: vessels cannot be separated from tissue")
    if vmax > 2.5:
        rep["verdict_reasons"].append(f"thick slices/voxels ({vmax:.1f} mm): small vessels and accurate diameters not possible")
    elif vmax > 1.0:
        rep["verdict_reasons"].append(f"voxels up to {vmax:.2f} mm: vessels under ~{detect:.1f} mm are missed")
    bad = any(("no contrast" in r) or ("thick" in r) or ("shifted" in r) for r in rep["verdict_reasons"])
    rep["verdict"] = "not suitable" if bad else ("usable with limits" if rep["verdict_reasons"] else "good")
    return rep
