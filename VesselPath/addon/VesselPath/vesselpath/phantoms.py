"""Known test shapes, used ONLY by the automated tests and the self-test.

These shapes exist to prove that the measurements are exact (the true length,
radius and topology are known in advance).  They are never mixed into a
patient's data and never written into any export or dataset.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np


@dataclass
class Tube:
    a: Tuple[float, float, float]
    b: Tuple[float, float, float]
    ra: float
    rb: float
    name: str = ""
    ca: float = 1.0      # contrast filling at a and at b (1 = full blood brightness, 0 = like tissue);
    cb: float = 1.0      # linear in between - e.g. contrast fading towards a vessel's far end


@dataclass
class Phantom:
    tubes: List[Tube]
    spacing: Tuple[float, float, float] = (0.5, 0.5, 0.5)
    margin: float = 6.0
    blood: float = 400.0
    tissue: float = 50.0
    noise: float = 0.0
    psf_sigma_mm: float = 0.0
    info: Dict = field(default_factory=dict)
    blobs: List[Tuple[Tuple[float, float, float], float, float]] = field(default_factory=list)  # (centre, radius, value)


def _sd_tubes(P: np.ndarray, tubes: List[Tube]) -> np.ndarray:
    """Signed distance (approximate for tapered tubes) to the union of capsules."""
    sd = np.full(P.shape[0], np.inf, dtype=np.float64)
    for t in tubes:
        a = np.asarray(t.a, float)
        b = np.asarray(t.b, float)
        ab = b - a
        L2 = max(float(ab @ ab), 1e-12)
        tt = np.clip(((P - a) @ ab) / L2, 0.0, 1.0)
        q = a + tt[:, None] * ab
        r = t.ra + tt * (t.rb - t.ra)
        d = np.linalg.norm(P - q, axis=1) - r
        sd = np.minimum(sd, d)
    return sd


def _contrast_tubes(P: np.ndarray, tubes: List[Tube]) -> np.ndarray:
    """Contrast filling (0..1) at points P: the highest of the tubes that contain the point, 0 outside."""
    out = np.zeros(P.shape[0], dtype=np.float64)
    for t in tubes:
        a = np.asarray(t.a, float)
        b = np.asarray(t.b, float)
        ab = b - a
        L2 = max(float(ab @ ab), 1e-12)
        tt = np.clip(((P - a) @ ab) / L2, 0.0, 1.0)
        inside = np.linalg.norm(P - (a + tt[:, None] * ab), axis=1) <= t.ra + tt * (t.rb - t.ra)
        out = np.maximum(out, np.where(inside, t.ca + tt * (t.cb - t.ca), 0.0))
    return out


def rasterize(ph: Phantom, supersample: int = 3, seed: int = 0):
    """Return (image_sitk, truth) - a CT-like volume with partial-volume edges."""
    import SimpleITK as sitk

    pts = np.array([t.a for t in ph.tubes] + [t.b for t in ph.tubes], float)
    rmax = max(max(t.ra, t.rb) for t in ph.tubes)
    lo = pts.min(0) - rmax - ph.margin
    hi = pts.max(0) + rmax + ph.margin
    sp = np.asarray(ph.spacing, float)
    n = np.ceil((hi - lo) / sp).astype(int) + 1
    # voxel centres (x fastest); supersample each voxel for partial-volume coverage
    offs = (np.arange(supersample) + 0.5) / supersample - 0.5
    fading = any(t.ca != 1.0 or t.cb != 1.0 for t in ph.tubes)
    cov = np.zeros((n[2], n[1], n[0]), np.float32)
    zz, yy, xx = np.meshgrid(np.arange(n[2]), np.arange(n[1]), np.arange(n[0]), indexing="ij")
    base = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], 1).astype(np.float64)
    for ox in offs:
        for oy in offs:
            for oz in offs:
                P = lo + (base + [ox, oy, oz]) * sp
                if fading:
                    cov += _contrast_tubes(P, ph.tubes).reshape(cov.shape)
                else:
                    cov += (_sd_tubes(P, ph.tubes) <= 0).reshape(cov.shape)
    cov /= supersample ** 3
    arr = ph.tissue + (ph.blood - ph.tissue) * cov
    for c, rb, val in ph.blobs:            # bright spots (e.g. calcium) painted over, with partial volume
        cb = np.zeros_like(cov)
        for ox in offs:
            for oy in offs:
                for oz in offs:
                    P = lo + (base + [ox, oy, oz]) * sp
                    cb += (np.linalg.norm(P - np.asarray(c, float), axis=1) <= rb).reshape(cov.shape)
        cb /= supersample ** 3
        arr = arr * (1 - cb) + val * cb
    if ph.psf_sigma_mm > 0:
        from scipy.ndimage import gaussian_filter

        arr = gaussian_filter(arr, sigma=(ph.psf_sigma_mm / sp[2], ph.psf_sigma_mm / sp[1], ph.psf_sigma_mm / sp[0]))
    if ph.noise > 0:
        arr = arr + np.random.default_rng(seed).normal(0, ph.noise, arr.shape)
    img = sitk.GetImageFromArray(arr.astype(np.float32))
    img.SetSpacing(tuple(float(s) for s in sp))
    img.SetOrigin(tuple(float(v) for v in lo))
    truth = {"tubes": ph.tubes, "info": ph.info}
    return img, truth


# ---------------------------------------------------------------------------
# Standard test shapes
# ---------------------------------------------------------------------------
def y_bifurcation(spacing=(0.5, 0.5, 0.5)) -> Phantom:
    """Parent r=4 mm up the z axis, splits at z=40 into r=3 and r=2.5 daughters,
    plus a small r=1.5 side branch leaving the parent at z=20 at 90 degrees."""
    tubes = [
        Tube((0, 0, 0), (0, 0, 40), 4.0, 4.0, "parent"),
        Tube((0, 0, 40), (15, 0, 70), 3.0, 3.0, "daughter_big"),
        Tube((0, 0, 40), (-12, 0, 68), 2.5, 2.5, "daughter_small"),
        Tube((0, 0, 20), (0, 16, 20), 1.5, 1.5, "side_branch"),
    ]
    return Phantom(tubes, spacing=spacing, info={"junctions": 2, "ends": 4})


def loop(spacing=(0.5, 0.5, 0.5)) -> Phantom:
    """Inflow tube, splits into two parallel routes that join again (a ring), then an outflow tube."""
    tubes = [
        Tube((0, 0, -20), (0, 0, 0), 3.0, 3.0, "in"),
        Tube((0, 0, 0), (12, 0, 15), 2.0, 2.0, "left_1"),
        Tube((12, 0, 15), (0, 0, 30), 2.0, 2.0, "left_2"),
        Tube((0, 0, 0), (-12, 0, 15), 2.0, 2.0, "right_1"),
        Tube((-12, 0, 15), (0, 0, 30), 2.0, 2.0, "right_2"),
        Tube((0, 0, 30), (0, 0, 50), 3.0, 3.0, "out"),
    ]
    return Phantom(tubes, spacing=spacing, info={"routes_between_ends": 2})


def two_pieces(spacing=(0.5, 0.5, 0.5)) -> Phantom:
    """Two separate straight tubes with a 6 mm gap between their walls."""
    tubes = [
        Tube((0, 0, 0), (0, 0, 30), 2.5, 2.5, "A"),
        Tube((11, 0, 0), (11, 0, 30), 2.5, 2.5, "B"),
    ]
    return Phantom(tubes, spacing=spacing, info={"gap_mm": 11 - 2.5 - 2.5})


def shallow_branch(spacing=(0.5, 0.5, 0.5)) -> Phantom:
    """Main r=4 tube with a r=2 branch leaving at only ~20 degrees (hard case for flat stub cuts)."""
    ang = np.deg2rad(20.0)
    L = 35.0
    tubes = [
        Tube((0, 0, 0), (0, 0, 60), 4.0, 4.0, "main"),
        Tube((0, 0, 15), (L * np.sin(ang), 0, 15 + L * np.cos(ang)), 2.0, 2.0, "shallow"),
    ]
    return Phantom(tubes, spacing=spacing, info={"branch_angle_deg": 20.0})


def bulge(spacing=(0.5, 0.5, 0.5)) -> Phantom:
    """Straight r=3 tube with a smooth r=6 bulge (true ratio 2.0) between z=30 and z=50."""
    tubes = [Tube((0, 0, 0), (0, 0, 25), 3.0, 3.0, "in"), Tube((0, 0, 25), (0, 0, 30), 3.0, 6.0, "up"),
             Tube((0, 0, 30), (0, 0, 50), 6.0, 6.0, "bulge"), Tube((0, 0, 50), (0, 0, 55), 6.0, 3.0, "down"),
             Tube((0, 0, 55), (0, 0, 85), 3.0, 3.0, "out")]
    return Phantom(tubes, spacing=spacing, info={"bulge_ratio": 2.0, "bulge_z": 40.0})


def narrowing(spacing=(0.5, 0.5, 0.5)) -> Phantom:
    """r=3 tube narrowing to r=1.2 (60% diameter reduction) around z=40."""
    tubes = [Tube((0, 0, 0), (0, 0, 30), 3.0, 3.0, "in"), Tube((0, 0, 30), (0, 0, 37), 3.0, 1.2, "taper_in"),
             Tube((0, 0, 37), (0, 0, 43), 1.2, 1.2, "narrow"), Tube((0, 0, 43), (0, 0, 50), 1.2, 3.0, "taper_out"),
             Tube((0, 0, 50), (0, 0, 80), 3.0, 3.0, "out")]
    return Phantom(tubes, spacing=spacing, info={"reduction_percent": 60.0, "z": 40.0})


def wall_calcium(spacing=(0.5, 0.5, 0.5)) -> Phantom:
    """r=4 tube with one 1.5 mm-radius calcium spot (1000) sitting on its wall at z=30."""
    ph = Phantom([Tube((0, 0, 0), (0, 0, 60), 4.0, 4.0, "tube")], spacing=spacing,
                 info={"calcium_centre": (4.0, 0.0, 30.0), "calcium_radius": 1.5})
    ph.blobs = [((4.0, 0.0, 30.0), 1.5, 1000.0)]
    return ph


def collinear_gap(spacing=(0.5, 0.5, 0.5)) -> Phantom:
    """One r=2.5 vessel along z with a 6 mm blocked stretch (two tubes whose tips are 6 mm apart)."""
    tubes = [Tube((0, 0, 0), (0, 0, 27.5), 2.5, 2.5, "before"), Tube((0, 0, 38.5), (0, 0, 66), 2.5, 2.5, "after")]
    return Phantom(tubes, spacing=spacing, info={"gap_mm": 6.0})


def side_pouch(spacing=(0.5, 0.5, 0.5)) -> Phantom:
    """r=2 tube with a 6 mm round pouch on its side at z=30 (saccular-aneurysm-like)."""
    tubes = [Tube((0, 0, 0), (0, 0, 60), 2.0, 2.0, "tube"), Tube((4.5, 0, 30), (4.5, 0, 30), 3.0, 3.0, "pouch")]
    return Phantom(tubes, spacing=spacing, info={"pouch_centre": (4.5, 0.0, 30.0), "pouch_radius": 3.0})


def kissing_artery_vein(spacing=(0.74, 0.74, 1.50)) -> Phantom:
    """Two r=3 tubes with a 0.1 mm wall gap at z=20 so PSF blurs them into a partial-volume bridge."""
    tubes = [
        Tube((0, 0, 0), (0, 0, 40), 3.0, 3.0, "artery"),
        Tube((6.1, 0, 15), (6.1, 4, 25), 3.0, 3.0, "vein"),
    ]
    return Phantom(tubes, spacing=spacing, info={"pieces": 2})


def diagonal_thin_branch(spacing=(0.74, 0.74, 1.50)) -> Phantom:
    """r=3.5 trunk with an oblique r=1.1 branch stepping diagonally across thick slices."""
    tubes = [
        Tube((0, 0, 0), (0, 0, 40), 3.5, 3.5, "trunk"),
        Tube((0, 0, 15), (14, 14, 29), 1.1, 1.1, "diag_branch"),
    ]
    return Phantom(tubes, spacing=spacing, info={"ends": 3})
