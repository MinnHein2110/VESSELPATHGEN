"""Places in the reconstructed vessels that look abnormal - so you can check them in the scan.

  bulge (aneurysm)   a stretch whose lumen diameter is >= 1.5 x the expected normal diameter of the same vessel;
                     for the abdominal aorta also any lumen diameter >= 30 mm (the usual AAA definition)
  side pouch         a blind pouch sticking out of a vessel wall, wide compared with the vessel
                     (possible saccular aneurysm)
  narrowing          lumen diameter below the expected normal diameter, graded in the usual bins
                     (25-49 %, 50-69 %, 70-99 %)
  calcium            very bright spots in the vessel wall (found while finding the vessels)
  possible clot      non-enhancing tissue inside the AI outline of a big artery, next to the lumen
  split lumen        two separate contrast channels inside one aorta outline (possible dissection)
  interruption       a vessel stops and another vessel end continues in line a short distance away
                     (possible blockage, or a stretch too thin / faint to see)

These are MEASUREMENTS of the lumen the program reconstructed, not a diagnosis.  Every finding lists the rule, where
the rule comes from, the numbers it is based on, how sure the program is and what to check in the image.
Nothing here changes the scan or the 3D model.
"""
from __future__ import annotations

from . import heartbeat
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .graph import VesselGraph

SOURCES = {
    "aneurysm": [
        ("USPSTF evidence review: AAA most commonly defined as aortic diameter >= 3.0 cm; less often as >= 1.5 x the "
         "expected diameter", "https://www.ncbi.nlm.nih.gov/books/NBK551974/"),
        ("Cleveland Clinic J Med 72(10): true aneurysm = permanent dilatation with >= 50% increase in diameter vs the "
         "expected normal (or proximal) segment", "https://www.ccjm.org/content/72/10/877.full.pdf"),
    ],
    "narrowing": [
        ("CAD-RADS 2.0 stenosis bins (coronary CTA): 1-24% minimal, 25-49% mild, 50-69% moderate, 70-99% severe, "
         "100% occlusion - used here as a general guide for any artery", "https://radiopaedia.org/articles/cad-rads"),
    ],
    "calcium": [],          # filled from segment.CALCIUM_SOURCES
    "dissection": [
        ("Type-B aortic dissection: blood enters the wall through an intimal tear and forms a false lumen beside the "
         "true lumen (ImageTBAD dataset paper)", "https://www.frontiersin.org/articles/10.3389/fphys.2021.732711/full"),
    ],
    "program": [("Rule of this program (see the text of the finding); thresholds are stated with every finding", "")],
}

GRADES = ((25, 49, "mild (25-49%)"), (50, 69, "moderate (50-69%)"), (70, 99, "severe (70-99%)"))


@dataclass
class Finding:
    id: int
    kind: str                    # aneurysm | side_pouch | narrowing | calcium | metal | possible_clot | split_lumen | interruption
                                 # | artery_vein_cut (a place to check, not an abnormality)
    title: str
    where_lps: List[float]
    vessel: str
    edges: List[int]
    size: Dict
    rule: str
    sources: List[Tuple[str, str]]
    confidence: str              # high | medium | low
    check: str
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["sources"] = [{"what": a, "url": b} for a, b in self.sources]
        return d


# ----------------------------------------------------------------------------------------------- helpers
def _tangent_away(e, nid: int, L: float = 3.0) -> np.ndarray:
    P = e.pts if e.a == nid else e.pts[::-1]
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    k = int(min(len(P) - 1, max(1, np.searchsorted(s, L))))
    v = P[k] - P[0]
    n = np.linalg.norm(v)
    return v / n if n > 0 else np.array([0.0, 0.0, 1.0])


def _radius_near(e, nid: int, skip: float = 0.0, L: float = 4.0) -> float:
    R = e.radius if e.a == nid else e.radius[::-1]
    P = e.pts if e.a == nid else e.pts[::-1]
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    sel = (s >= skip) & (s <= skip + L)
    return float(np.median(R[sel])) if sel.any() else float(np.median(R))


def _radius_outside(g: VesselGraph, e, nid: int) -> float:
    """Radius of a side vessel once it is out of the junction's sphere (inside a wide sac the first part of a side
    vessel's centreline measures the sac, not the vessel)."""
    nd = g.nodes[nid]
    P = e.pts if e.a == nid else e.pts[::-1]
    R = e.radius if e.a == nid else e.radius[::-1]
    far = np.linalg.norm(P - nd.pos, axis=1) > nd.radius
    # a segment that never leaves the junction's sphere is a skeleton strand inside a wide lumen (aneurysm sac),
    # not a vessel of its own: it neither continues a vessel nor explains a change in size
    return float(np.median(R[far])) if far.sum() >= 2 else 0.0


def vessel_chains(g: VesselGraph, max_angle_deg: float = 60.0) -> List[List[Tuple[int, int]]]:
    """Follow each vessel through its branch points: at every branch point the two segments that continue each other
    best (straightest, most similar size) are joined.  Returns chains of (edge id, +1 a->b / -1 b->a)."""
    pair: Dict[Tuple[int, int], int] = {}
    cmin = np.cos(np.radians(max_angle_deg))
    for nid in g.nodes:
        inc = [i for i in g.incident(nid) if g.edges[i].a != g.edges[i].b]
        if len(inc) < 2:
            continue
        tang = {i: _tangent_away(g.edges[i], nid) for i in inc}
        rad = {i: _radius_outside(g, g.edges[i], nid) for i in inc}
        cands = []
        for x in range(len(inc)):
            for y in range(x + 1, len(inc)):
                i, j = inc[x], inc[y]
                c = -float(tang[i] @ tang[j])
                if c < cmin:
                    continue
                q = min(rad[i], rad[j]) / max(rad[i], rad[j], 1e-6)
                if q < 0.5:                      # a vessel does not 'continue' into one twice its size or more
                    continue
                cands.append((c + 0.5 * q, i, j))
        used = set()
        for _, i, j in sorted(cands, reverse=True):
            if i in used or j in used:
                continue
            used |= {i, j}
            pair[(nid, i)], pair[(nid, j)] = j, i
    seen, chains = set(), []
    for eid in sorted(g.edges, key=lambda k: -g.edges[k].length):
        if eid in seen:
            continue
        e = g.edges[eid]
        cur, node, visited = eid, e.a, {eid}
        while (node, cur) in pair and pair[(node, cur)] not in visited:
            nxt = pair[(node, cur)]
            visited.add(nxt)
            node = g.edges[nxt].other(node)
            cur = nxt
        start = node
        chain, n_, c_ = [], start, cur
        while True:
            ee = g.edges[c_]
            d = 1 if ee.a == n_ else -1
            chain.append((c_, d))
            seen.add(c_)
            n2 = ee.other(n_)
            nx_ = pair.get((n2, c_))
            if nx_ is None or nx_ in seen:
                break
            n_, c_ = n2, nx_
        chains.append(chain)
    return chains


@dataclass
class Profile:
    P: np.ndarray
    s: np.ndarray
    D: np.ndarray          # area-equivalent diameter
    DM: np.ndarray         # inscribed diameter
    edge: np.ndarray
    plain: np.ndarray      # usable for size comparisons (not a branch opening / tip / outside point)
    nodes: List[Tuple[float, int]]
    flow_sign: int         # +1 chain runs with the blood, -1 against, 0 unknown
    never: np.ndarray      # inside the bigger vessel this chain branches from (never counted)
    runs: List[Tuple[int, int]]   # index ranges fitted separately (split where a real branching changes the size)


def chain_profile(g: VesselGraph, chain, iso: float) -> Profile:
    Ps, Ds, DMs, Cs, Es, Os = [], [], [], [], [], []
    nodes = []
    fl = 0.0
    for k, (eid, d) in enumerate(chain):
        e = g.edges[eid]
        sl = slice(None, None, d)
        P = e.pts[sl]
        R = e.radius[sl]
        M = (e.radius_mis if e.radius_mis is not None else e.radius)[sl]
        C = (e.wall_coverage if e.wall_coverage is not None else np.ones(len(R)))[sl]
        O = (e.outside if e.outside is not None else np.zeros(len(R), bool))[sl]
        if k > 0:
            P, R, M, C, O = P[1:], R[1:], M[1:], C[1:], O[1:]
        Ps.append(P)
        Ds.append(2 * R)
        DMs.append(2 * M)
        Cs.append(C)
        Os.append(O)
        Es.append(np.full(len(P), eid))
        fl += e.flow * d * e.length
    P = np.vstack(Ps)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    D, DM, C, O, E = (np.concatenate(x) for x in (Ds, DMs, Cs, Os, Es))
    plain = (C >= 0.9) & ~O
    never = O.copy()
    zone_of: Dict[int, float] = {}
    # chain nodes (start, inner, end) and their branch-opening zones
    nids = []
    n0 = g.edges[chain[0][0]].a if chain[0][1] == 1 else g.edges[chain[0][0]].b
    nids.append(n0)
    for eid, d in chain:
        e = g.edges[eid]
        nids.append(e.b if d == 1 else e.a)
    chain_edges = {eid for eid, _ in chain}
    for nid in nids:
        nd = g.nodes[nid]
        k = int(np.argmin(np.linalg.norm(P - nd.pos, axis=1)))
        nodes.append((float(s[k]), nid))
        side = [g.edges[i] for i in g.incident(nid) if i not in chain_edges]
        if g.degree(nid) == 1:                         # vessel end: tip fades out / scan border cuts it
            r_end = float(D[k] / 2)
            L = 2.0 if nd.at_scan_edge else max(2.0 * r_end, 3.0)
            plain &= np.abs(s - s[k]) > L
            continue
        if not side:
            continue
        rb = max(_radius_outside(g, x, nid) for x in side)
        is_end = nid == nids[0] or nid == nids[-1]
        if is_end:
            # this vessel starts/ends on another vessel: its first stretch lies INSIDE that vessel
            inside = np.linalg.norm(P - nd.pos, axis=1) <= max(rb, nd.radius) + iso
            never |= inside
            plain &= ~inside
            continue
        r_here = float(np.median(D[max(0, k - 3):k + 4]) / 2)
        if rb >= 0.25 * r_here:                         # big side vessels make the cross-section flare
            plain &= np.abs(s - s[k]) > rb + iso
            zone_of[k] = rb
    # split into runs where a REAL branching changes the size (a big side vessel explains a step in diameter);
    # a step that no big side vessel explains (e.g. into an aneurysm sac) is NOT split, so it stays visible
    cuts_at = []
    for k, rb in sorted(zone_of.items()):
        r_z = rb + iso
        before = plain & (s < s[k] - r_z) & (s > s[k] - r_z - 4 * max(rb, 1.0))
        after = plain & (s > s[k] + r_z) & (s < s[k] + r_z + 4 * max(rb, 1.0))
        if before.sum() < 3 or after.sum() < 3:
            continue
        d1, d2 = float(np.median(D[before])), float(np.median(D[after]))
        if max(d1, d2) >= 1.4 * min(d1, d2) and rb >= 0.5 * min(d1, d2) / 2:
            cuts_at.append(k)
    bounds = [0] + cuts_at + [len(P) - 1]
    runs = [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]
    sign = int(np.sign(fl)) if abs(fl) > 0.5 * float(s[-1]) else 0
    return Profile(P, s, D, DM, E, plain, nodes, sign, never, runs)


def reference_diameter(s: np.ndarray, D: np.ndarray, ok: np.ndarray, start_quantile: float = 0.3):
    """Expected NORMAL diameter along a vessel: a robust straight-line fit of log(diameter) over the parts that look
    normal (outliers - bulges and narrowings - are left out step by step).  The fit starts from the lower part of the
    values so a long bulge cannot become 'normal'.  Returns (reference array, normal-point mask, spread) or None."""
    x, y = s[ok], np.log(np.maximum(D[ok], 1e-3))
    if len(x) < 6:
        return None
    y0 = float(np.quantile(y, start_quantile))
    w = np.abs(y - y0) <= np.log(1.25)
    if w.sum() < 4:
        w = y <= np.quantile(y, 0.5)
    a, b, sd = y0, 0.0, 0.05
    for _ in range(8):
        span = float(x[w].max() - x[w].min()) if w.any() else 0.0
        if span > max(20.0, 4.0 * float(np.exp(np.median(y[w])))):
            b = float(np.polyfit(x[w], y[w], 1)[0])
            b = float(np.clip(b, -0.02, 0.01))            # gentle taper / widening only (per mm)
        else:
            b = 0.0
        a = float(np.median(y[w] - b * x[w]))
        r = y - (a + b * x)
        sd = float(1.4826 * np.median(np.abs(r[w]))) + 1e-3
        lim = max(np.log(1.2), 3.0 * sd)
        w_new = np.abs(r) <= lim
        if w_new.sum() < max(4, int(0.25 * len(x))) or np.array_equal(w_new, w):
            break
        w = w_new
    ref = np.exp(a + b * s)
    normal = np.zeros(len(s), bool)
    normal[np.flatnonzero(ok)[w]] = True
    return ref, normal, sd


def _runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


def _names(g: VesselGraph, eids) -> str:
    out = []
    for eid in eids:
        e = g.edges.get(int(eid))
        if e is not None and e.name and e.name not in out:
            out.append(e.name)
    return " > ".join(out[:3]) + (" ..." if len(out) > 3 else "")


def _is_artery_like(g: VesselGraph, chain) -> bool:
    L = {"artery": 0.0, "vein": 0.0, "other": 0.0}
    for eid, _ in chain:
        e = g.edges[eid]
        k = "artery" if "artery" in e.system else ("vein" if "vein" in e.system else "other")
        L[k] += e.length
    return L["vein"] <= max(L["artery"], 0.5 * L["other"])


def _max_width(surface, p, t, near_r: float) -> Optional[float]:
    """Largest width of the lumen cross-section through p (plane normal t), from the 3D surface."""
    try:
        import vtk
        from vtk.util import numpy_support as ns

        pl = vtk.vtkPlane()
        pl.SetOrigin(*p)
        pl.SetNormal(*t)
        cu = vtk.vtkCutter()
        cu.SetCutFunction(pl)
        cu.SetInputData(surface)
        cn = vtk.vtkPolyDataConnectivityFilter()
        cn.SetInputConnection(cu.GetOutputPort())
        cn.SetExtractionModeToClosestPointRegion()
        cn.SetClosestPoint(*p)
        cn.Update()
        X = ns.vtk_to_numpy(cn.GetOutput().GetPoints().GetData()) if cn.GetOutput().GetNumberOfPoints() else None
        if X is None or len(X) < 6:
            return None
        X = X[np.linalg.norm(X - p, axis=1) <= 3.0 * near_r + 5.0]
        if len(X) < 6:
            return None
        if len(X) > 600:
            X = X[np.linspace(0, len(X) - 1, 600).astype(int)]
        dd = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=2)
        return float(dd.max())
    except Exception:
        return None


# ----------------------------------------------------------------------------------------------- main
def find_all(g: VesselGraph, surface=None, seg=None, image=None, labels=None, class_map: Optional[Dict[int, str]] = None,
             labels_fast: bool = False, spacing: Optional[Sequence[float]] = None) -> Dict:
    """Run every check.  Returns {'findings': [...dicts...], 'summary': {...}, 'notes': [...]}."""
    iso = float(g.meta.get("iso_spacing_mm", 0.5))
    vox = float(np.mean(spacing)) if spacing is not None else iso
    F: List[Finding] = []
    notes: List[str] = []

    def add(**kw):
        F.append(Finding(id=len(F) + 1, **kw))

    abdomen_top_z = None
    if labels is not None and class_map:
        import SimpleITK as sitk

        lab = sitk.GetArrayViewFromImage(labels)
        kid = [k for k, v in class_map.items() if v.startswith("kidney")]
        if kid:
            zz = np.flatnonzero(np.isin(lab, kid).any(axis=(1, 2)))
            if zz.size:   # top of the kidneys ~ where the aorta passes the diaphragm (LPS: +z = toward the head)
                z1 = float(labels.TransformIndexToPhysicalPoint((0, 0, int(zz.max())))[2])
                z0 = float(labels.TransformIndexToPhysicalPoint((0, 0, int(zz.min())))[2])
                abdomen_top_z = max(z0, z1) + 10.0

    # ---- 1. bulges and narrowings along every vessel ---------------------------------------------------------
    chains = vessel_chains(g)
    skipped_small = skipped_vein = 0
    for ch in chains:
        heartbeat.tick()
        if not _is_artery_like(g, ch):
            skipped_vein += 1
            continue
        pr = chain_profile(g, ch, iso)
        if pr.s[-1] < 6.0 or pr.plain.sum() < 6:
            continue
        ref = np.full(len(pr.s), np.nan)
        normal = np.zeros(len(pr.s), bool)
        for r0, r1 in pr.runs:
            sl_ = slice(r0, r1 + 1)
            rr_ = reference_diameter(pr.s[sl_], pr.D[sl_], pr.plain[sl_])
            if rr_ is not None:
                ref[sl_], normal[sl_] = rr_[0], rr_[1]
        if not np.isfinite(ref).any():
            continue
        ratio = np.where(np.isfinite(ref), pr.D / np.where(np.isfinite(ref), ref, 1.0), 1.0)
        # --- bulges
        is_aorta = np.array([("aorta" in (g.edges[int(x)].name or "").lower()
                              and g.edges[int(x)].name_source in ("AI label", "user")) for x in pr.edge])
        abd = np.ones(len(pr.P), bool) if abdomen_top_z is None else pr.P[:, 2] <= abdomen_top_z
        aaa_abs = is_aorta & abd & (pr.D >= 30.0) & (abdomen_top_z is not None)
        big = (ratio >= 1.5) | aaa_abs
        big &= (pr.plain | (ratio >= 1.8) | aaa_abs)    # very wide stretches count even next to branch openings
        big &= ~pr.never
        for i0, i1 in _runs(big):
            length = float(pr.s[i1] - pr.s[i0])
            rr = float(np.nanmedian(ref[i0:i1 + 1])) / 2 if np.isfinite(ref[i0:i1 + 1]).any() else 0.0
            if length < max(2.0, 0.5 * rr) and not aaa_abs[i0:i1 + 1].any():
                continue
            k = i0 + int(np.argmax(pr.D[i0:i1 + 1]))
            if not np.isfinite(ref[k]):
                continue
            t = pr.P[min(k + 2, len(pr.P) - 1)] - pr.P[max(k - 2, 0)]
            t = t / max(np.linalg.norm(t), 1e-9)
            width = _max_width(surface, pr.P[k], t, pr.D[k] / 2) if surface is not None else None
            eids = sorted(set(int(x) for x in pr.edge[i0:i1 + 1]))
            rules = []
            if ratio[k] >= 1.5:
                rules.append(f"lumen {pr.D[k]:.1f} mm is {ratio[k]:.2f} x the expected normal diameter "
                             f"({ref[k]:.1f} mm) of this vessel (rule: >= 1.5 x)")
            if aaa_abs[k]:
                rules.append(f"abdominal aorta lumen {pr.D[k]:.1f} mm (rule: >= 30 mm)")
            conf = "high" if (ratio[k] >= 1.8 and normal.sum() >= 10) or aaa_abs[k] else "medium"
            if rr < 2 * vox:
                conf = "low"
            add(kind="aneurysm", title=f"Bulge (possible aneurysm): lumen {pr.D[k]:.1f} mm, {ratio[k]:.1f} x normal",
                where_lps=pr.P[k].round(2).tolist(), vessel=_names(g, eids), edges=eids,
                size={"lumen_diameter_equivalent_mm": round(float(pr.D[k]), 2),
                      "lumen_max_width_mm": None if width is None else round(width, 1),
                      "expected_normal_diameter_mm": round(float(ref[k]), 2), "ratio": round(float(ratio[k]), 2),
                      "bulge_length_mm": round(length, 1)},
                rule="; ".join(rules) + ". Expected normal diameter = robust fit of the normal-looking parts of the "
                     "same vessel.", sources=SOURCES["aneurysm"], confidence=conf,
                check="Look at the cross-sections here. The size is the CONTRAST LUMEN only; clinical aneurysm size is "
                      "measured outer wall to outer wall (wall and any clot add to it - see 'possible clot').",
                notes=[f"normal reference from {int(normal.sum())} points of this vessel"])
        # --- narrowings
        small = (ratio <= 0.75) & pr.plain & np.isfinite(ref)
        merged = []
        for i0, i1 in _runs(small):
            if merged and pr.s[i0] - pr.s[merged[-1][1]] <= max(5.0, 2.0 * float(np.nanmedian(ref[i0:i1 + 1]))):
                merged[-1] = (merged[-1][0], i1)
            else:
                merged.append((i0, i1))
        for i0, i1 in merged:
            seg_ = np.arange(i0, i1 + 1)
            seg_ = seg_[small[seg_]]
            k = int(seg_[np.argmin(ratio[seg_])])
            rr = float(ref[k]) / 2
            pct = 100.0 * (1.0 - ratio[k])
            if rr < 2.0 * vox:
                skipped_small += 1
                continue
            if float(pr.s[i1] - pr.s[i0]) < 0.5 * vox and pct < 50:
                continue
            grade = next((gname for lo, hi, gname in GRADES if lo <= round(pct) <= hi), "mild (25-49%)")
            conf = "high" if rr >= 3.5 * vox else ("medium" if rr >= 2.5 * vox else "low")
            eids = sorted(set(int(x) for x in pr.edge[i0:i1 + 1]))
            note = []
            if seg is not None and seg.calcium_spots:
                C = np.array([sp_["lps"] for sp_ in seg.calcium_spots])
                dmin = float(np.min(np.linalg.norm(C - pr.P[k], axis=1)))
                if dmin <= rr + 4.0:
                    note.append("calcium right here: CT blooming can make a narrowing look worse than it is")
                    conf = "low" if conf != "high" else "medium"
            if image is not None and len(pr.P) >= 2:
                from .centerline import cross_voxel_size
                t_ = pr.P[min(k + 1, len(pr.P) - 1)] - pr.P[max(k - 1, 0)]
                s_x = float(cross_voxel_size(t_[None], image.GetSpacing(), image.GetDirection())[0])
                if s_x > 0 and pr.D[k] < 3.0 * s_x:
                    conf = "low"
                    note.append(f"the narrowest part is only {pr.D[k] / s_x:.1f} voxels across in the directions across "
                                "the vessel (under 3): scanner blur decides much of its apparent size")
            add(kind="narrowing", title=f"Narrowing {pct:.0f}% ({grade}): lumen {pr.D[k]:.1f} mm vs {ref[k]:.1f} mm",
                where_lps=pr.P[k].round(2).tolist(), vessel=_names(g, eids), edges=eids,
                size={"lumen_diameter_equivalent_mm": round(float(pr.D[k]), 2),
                      "lumen_diameter_inscribed_mm": round(float(pr.DM[k]), 2),
                      "expected_normal_diameter_mm": round(float(ref[k]), 2), "diameter_reduction_percent": round(pct, 1),
                      "length_mm": round(float(pr.s[i1] - pr.s[i0]), 1)},
                rule="diameter reduction = 1 - lumen / expected normal diameter of the same vessel; flagged from 25%",
                sources=SOURCES["narrowing"], confidence=conf,
                check="Check the cross-sections: a narrowing can also be a measuring artefact where two vessels touch, "
                      "at a sharp bend, or where contrast is thin.", notes=note)
    if skipped_vein:
        notes.append(f"{skipped_vein} vein-like vessel(s) not checked for bulges/narrowings (contrast mixing in veins "
                     "makes narrowings unreliable)")
    if skipped_small:
        notes.append(f"{skipped_small} possible narrowing(s) in vessels thinner than 4 voxels were not graded "
                     f"(voxel {vox:.2f} mm: too small to measure reliably)")

    # ---- 2. side pouches (possible saccular aneurysms) ------------------------------------------------------
    for st in g.meta.get("removed_stubs", []):
        Rp = float(st.get("parent_radius_mm") or 0)
        if Rp <= 0:
            continue
        rs, prot = float(st["max_inscribed_radius_mm"]), float(st["protrusion_mm"])
        if rs >= 0.6 * Rp and 2 * rs >= 3.0 * vox and prot >= max(1.0, 2.0 * vox, 0.5 * Rp):
            add(kind="side_pouch", title=f"Side pouch {2 * rs:.1f} mm wide on a {2 * Rp:.1f} mm vessel (possible saccular aneurysm)",
                where_lps=[round(float(v), 2) for v in st["tip_lps"]], vessel=st.get("parent_name", ""),
                edges=[int(x) for x in st.get("parent_edges", [])],
                size={"pouch_width_mm": round(2 * rs, 2), "sticks_out_mm": round(prot, 2),
                      "parent_diameter_mm": round(2 * Rp, 2)},
                rule="a blind, non-tube-shaped pouch at least 0.6 x as wide as its vessel, at least 3 voxels wide, and "
                     "sticking out at least half its vessel's radius beyond the wall (rule of this program; aneurysm "
                     "definition above)",
                sources=SOURCES["program"] + SOURCES["aneurysm"], confidence="medium" if rs >= 2 * vox else "low",
                check="Look for a rounded outpouching at this spot. It stays in the 3D model and in any CFD domain "
                      "through this vessel.")

    # ---- 3. calcium -----------------------------------------------------------------------------------------
    if seg is not None and seg.calcium_spots:
        from . import segment as segmod

        by_edge: Dict[int, List[Dict]] = {}
        for sp_ in seg.calcium_spots:
            try:
                eid, k, d = g.nearest(sp_["lps"])
            except Exception:
                eid = -1
            by_edge.setdefault(eid, []).append(sp_)
        for eid, spots in sorted(by_edge.items(), key=lambda kv: -sum(x["volume_mm3"] for x in kv[1])):
            vol = sum(x["volume_mm3"] for x in spots)
            big = max(spots, key=lambda x: x["volume_mm3"])
            metal = [x for x in spots if x["kind"].startswith("very bright")]
            e = g.edges.get(eid)
            add(kind="metal" if metal else "calcium",
                title=(f"{'Very bright material (metal?)' if metal else 'Calcium'} in the wall: {len(spots)} spot(s), "
                       f"{vol:.0f} mm3"), where_lps=big["lps"], vessel=e.name if e else "",
                edges=[eid] if e else [],
                size={"spots": len(spots), "total_volume_mm3": round(vol, 1), "largest_mm3": big["volume_mm3"],
                      "brightest_hu": max(x["peak_hu"] for x in spots)},
                rule=segmod.CALCIUM_RULE, sources=list(segmod.CALCIUM_SOURCES), confidence="high" if vol >= 5 else "medium",
                check=("Calcium is vessel WALL, so it is kept out of the blood lumen (CFD domain). Next to it the lumen "
                       "edge is less certain because calcium 'blooms' on CT.") if seg.calcium_info.get("removed_from_lumen")
                else "Calcium was left inside the lumen (setting 'report only').")

    # ---- 4. possible clot / thick wall inside AI outlines; 5. split lumen ------------------------------------
    if labels is not None and class_map and image is not None and seg is not None:
        try:
            _clot_and_split(F, add, g, seg, image, labels, class_map, labels_fast)
        except Exception as ex:   # never block the rest
            notes.append(f"clot / split-lumen check skipped: {type(ex).__name__}: {ex}")
    elif labels is None:
        notes.append("possible clot and split lumen need the AI labels (step 2) - not checked")

    # ---- 6. interruptions -------------------------------------------------------------------------------------
    depth = None
    if surface is not None:
        try:
            from .centerline import _SurfaceDepth

            depth = _SurfaceDepth(surface, iso)
        except Exception:
            depth = None
    _interruptions(F, add, g, seg, depth, vox, notes)

    # ---- 7. places where a thin artery-vein contact was separated (to check, not an abnormality) ---------------
    for c in (getattr(seg, "artery_vein_cuts", None) or []):
        if not c.get("lps"):
            continue
        try:
            eid, _, d = g.nearest(c["lps"])
            eids = [int(eid)] if eid is not None and d <= 10.0 else []
        except Exception:
            eids = []
        from .segment import AV_RULE

        add(kind="artery_vein_cut", title="Artery and vein separated here - check", where_lps=list(c["lps"]),
            vessel=_names(g, eids) if eids else "(between an artery and a vein)", edges=eids,
            size={k: c[k] for k in ("neck_radius_mm", "artery_radius_mm", "vein_radius_mm", "neck_to_vessel_ratio",
                                    "neck_darker_by") if k in c},
            rule=AV_RULE, sources=SOURCES["program"], confidence="low",
            check="Look at this place in the scan. If the artery and the vein are really connected here (e.g. a "
                  "fistula), switch off 'Separate touching arteries and veins' and find the vessels again.")

    order = {"aneurysm": 0, "side_pouch": 1, "split_lumen": 2, "interruption": 3, "narrowing": 4, "possible_clot": 5,
             "metal": 6, "calcium": 7, "artery_vein_cut": 8}
    F.sort(key=lambda f: (order.get(f.kind, 9), {"high": 0, "medium": 1, "low": 2}[f.confidence]))
    for i, f in enumerate(F, start=1):
        f.id = i
    summary = {}
    for f in F:
        summary[f.kind] = summary.get(f.kind, 0) + 1
    notes.append("These are measurements of the reconstructed lumen, not a diagnosis. Check every finding in the scan.")
    return {"findings": [f.to_dict() for f in F], "summary": summary, "notes": notes}


def _clot_and_split(F, add, g, seg, image, labels, class_map, labels_fast):
    import SimpleITK as sitk
    from scipy import ndimage as ndi

    lab = sitk.GetArrayViewFromImage(labels)
    arr = sitk.GetArrayViewFromImage(image)
    lum = sitk.GetArrayViewFromImage(seg.mask) > 0
    calc = sitk.GetArrayViewFromImage(seg.calcium_mask) > 0 if seg.calcium_mask is not None else np.zeros(lum.shape, bool)
    sp = np.array(image.GetSpacing())[::-1]
    shape = np.array(lum.shape)
    edge_mm = 5.0
    big_arteries = ("aorta", "iliac_artery_left", "iliac_artery_right", "common_carotid_artery_left",
                    "common_carotid_artery_right", "brachiocephalic_trunk", "subclavian_artery_left",
                    "subclavian_artery_right")
    inv = {v: k for k, v in class_map.items()}
    conf_lab = "low" if labels_fast else "medium"
    for cls in big_arteries:
        if cls not in inv:
            continue
        A = np.asarray(lab == inv[cls])
        if A.sum() < 200:
            continue
        zz, yy, xx = np.nonzero(A)
        pad = np.ceil(6.0 / sp).astype(int)
        lo = np.maximum([zz.min(), yy.min(), xx.min()] - pad, 0)
        hi = np.minimum([zz.max() + 1, yy.max() + 1, xx.max() + 1] + pad, shape)
        box = tuple(slice(lo[i], hi[i]) for i in range(3))
        a, L, Cb, I = A[box], lum[box], calc[box], np.asarray(arr[box], np.float32)
        # keep away from the scan border (AI outlines are least reliable there)
        inner = np.zeros(a.shape, bool)
        m_ = np.ceil(edge_mm / sp).astype(int)
        sl_in = []
        for ax in range(3):
            s0 = m_[ax] if lo[ax] == 0 else 0
            s1 = a.shape[ax] - (m_[ax] if hi[ax] == shape[ax] else 0)
            sl_in.append(slice(s0, max(s0, s1)))
        inner[tuple(sl_in)] = True
        # ---- possible clot: non-enhancing tissue inside the outline, attached to the lumen
        soft = a & ~L & ~Cb & inner & (I > -30) & (I < seg.threshold)
        if soft.any() and (L & a).any():
            dist = ndi.distance_transform_edt(~(L & a), sampling=sp)
            cl, n = ndi.label(soft, structure=np.ones((3, 3, 3)))
            if n:
                sizes = ndi.sum(soft, cl, index=np.arange(1, n + 1))
                thick = ndi.maximum(dist, cl, index=np.arange(1, n + 1))
                touch = ndi.minimum(dist, cl, index=np.arange(1, n + 1))
                vox_mm3 = float(np.prod(sp))
                for i in np.flatnonzero((thick >= 3.0) & (touch <= 1.5 * sp.max()) & (sizes * vox_mm3 >= 300)):
                    comp = cl == (i + 1)
                    kji = np.argwhere(comp)[np.argmax(dist[comp])] + lo
                    p = image.TransformIndexToPhysicalPoint([int(kji[2]), int(kji[1]), int(kji[0])])
                    hu = float(np.median(I[comp]))
                    vname = cls.replace("_", " ")
                    try:
                        eid, _, _ = g.nearest(p)
                        eids = [eid]
                    except Exception:
                        eids = []
                    add(kind="possible_clot",
                        title=f"Possible clot or thick wall in the {cls.replace('_', ' ')}: up to {float(thick[i]):.1f} mm thick",
                        where_lps=[round(float(v), 2) for v in p], vessel=vname, edges=eids,
                        size={"max_thickness_mm": round(float(thick[i]), 1),
                              "volume_ml": round(float(sizes[i]) * vox_mm3 / 1000.0, 2), "median_hu": round(hu, 0)},
                        rule=("tissue darker than the lumen threshold (and not fat, not calcium) inside the AI outline of "
                              "this artery, attached to the contrast lumen, >= 3 mm thick and >= 0.3 mL (rule of this "
                              "program)"), sources=SOURCES["program"], confidence=conf_lab,
                        check=("If real, this is clot (thrombus) or a thick wall: NOT part of the blood lumen / CFD domain. "
                               "The AI outline can also simply be too generous (fast 3 mm labels are coarse)."))
        # ---- split lumen: two contrast channels inside one aorta outline in the same slice
        if cls != "aorta":
            continue
        zs = np.flatnonzero(a.any(axis=(1, 2)))
        if zs.size < 5:
            continue
        # stay 15 mm away from the aortic bifurcation (the inferior end of the outline)
        up = image.TransformIndexToPhysicalPoint((0, 0, 1))[2] > image.TransformIndexToPhysicalPoint((0, 0, 0))[2]
        n15 = int(np.ceil(15.0 / sp[0]))
        z_lo, z_hi = (zs.min() + n15, zs.max()) if up else (zs.min(), zs.max() - n15)
        hits = []
        px = float(sp[1] * sp[2])
        for z in zs:
            if z < z_lo or z > z_hi or not inner[z].any():
                continue
            al, an = ndi.label(a[z])
            for c in range(1, an + 1):
                reg = al == c
                lm = L[z] & ndi.binary_dilation(reg, iterations=2)
                ll, ln = ndi.label(lm)
                if ln < 2:
                    continue
                areas = ndi.sum(lm, ll, index=np.arange(1, ln + 1)) * px
                big2 = np.argsort(-areas)[:2]
                if areas[big2[1]] < max(30.0, 0.15 * float(reg.sum()) * px):
                    continue
                c1, c2 = ll == (big2[0] + 1), ll == (big2[1] + 1)
                dd = ndi.distance_transform_edt(~c1, sampling=sp[1:])
                gap = float(dd[c2].min())
                if gap <= 5.0:
                    hits.append((z, c, gap, float(areas[big2[0]]), float(areas[big2[1]])))
        for i0, i1 in _runs(np.isin(np.arange(zs.min(), zs.max() + 1), [h[0] for h in hits])):
            zr = np.arange(zs.min(), zs.max() + 1)[i0:i1 + 1]
            if len(zr) < 3:
                continue
            hz = [h for h in hits if zr[0] <= h[0] <= zr[-1]]
            zm = int(zr[len(zr) // 2]) + lo[0]
            ys, xs = np.nonzero(a[zm - lo[0]])
            p = image.TransformIndexToPhysicalPoint([int(np.median(xs)) + int(lo[2]), int(np.median(ys)) + int(lo[1]), zm])
            add(kind="split_lumen", title=f"Two contrast channels inside the aorta over {len(zr) * sp[0]:.0f} mm (possible dissection)",
                where_lps=[round(float(v), 2) for v in p], vessel="aorta", edges=[],
                size={"length_mm": round(len(zr) * float(sp[0]), 1),
                      "smallest_gap_between_channels_mm": round(min(h[2] for h in hz), 2),
                      "channel_areas_mm2": [round(hz[0][3], 0), round(hz[0][4], 0)]},
                rule=("in >= 3 consecutive slices two separate contrast channels, each >= 15% of the aorta outline and "
                      ">= 30 mm2, lie <= 5 mm apart inside one AI aorta outline (rule of this program)"),
                sources=SOURCES["program"] + SOURCES["dissection"], confidence="low" if labels_fast else "medium",
                check=("Look for a thin dark line (intimal flap) between the channels. If it is a dissection, both "
                       "channels are real blood spaces; the route search will show two routes through them."))


def _tip(depth, p, t, r):
    """Where the lumen really ends: march from the centreline end along its direction until leaving the surface."""
    if depth is None:
        return p + r * t
    lam = np.arange(0.0, 3.0 * r + 3.0, 0.1)
    X = p[None, :] + lam[:, None] * t[None, :]
    d = depth(X)
    out = np.flatnonzero(d < 0)
    return X[out[0]] if out.size else X[-1]


def _interruptions(F, add, g: VesselGraph, seg, depth=None, vox: float = 0.5, notes: Optional[List[str]] = None):
    import networkx as nx

    ends = [nd for nd in g.nodes.values() if g.degree(nd.id) == 1 and not nd.at_scan_edge]
    if len(ends) < 2:
        return
    info = {}
    for nd in ends:
        e = g.edges[g.incident(nd.id)[0]]
        t = -_tangent_away(e, nd.id)          # pointing out of the vessel end
        info[nd.id] = (nd.pos, t, _radius_near(e, nd.id, 0.0, 4.0), e)
    P = np.array([info[n.id][0] for n in ends])
    from scipy.spatial import cKDTree

    tree = cKDTree(P)
    G = nx.Graph()
    for e in g.edges.values():
        G.add_edge(e.a, e.b, weight=e.length)
    comp = {}
    for i, c in enumerate(nx.connected_components(G)):
        for n in c:
            comp[n] = i
    done = set()
    small_gaps = 0
    calc = np.array([sp_["lps"] for sp_ in seg.calcium_spots]) if seg is not None and seg.calcium_spots else None
    for i, nd in enumerate(ends):
        p, t, r, e = info[nd.id]
        for j in tree.query_ball_point(p, max(20.0, 6.0 * r)):
            if j == i:
                continue
            nd2 = ends[j]
            key = tuple(sorted((nd.id, nd2.id)))
            if key in done:
                continue
            q, t2, r2, e2 = info[nd2.id]
            v = q - p
            dist = float(np.linalg.norm(v))
            if dist < 1e-6:
                continue
            u = v / dist
            if t @ u < np.cos(np.radians(35)) or t2 @ (-u) < np.cos(np.radians(35)):
                continue
            if min(r, r2) < 0.4 * max(r, r2):
                continue
            if 2 * min(r, r2) < 3.0 * vox:          # gaps in vessels under 3 voxels wide are mostly faint vessels
                small_gaps += 1
                continue
            if comp.get(nd.id) == comp.get(nd2.id):
                try:
                    gl = nx.shortest_path_length(G, nd.id, nd2.id, weight="weight")
                except Exception:
                    gl = np.inf
                if gl < 3.0 * dist:
                    continue
            done.add(key)
            tp, tq = _tip(depth, p, t, r), _tip(depth, q, t2, r2)
            gap = float(np.linalg.norm(tq - tp)) if (tq - tp) @ u > 0 else 0.0
            mid = 0.5 * (p + q)
            note = []
            if calc is not None and np.min(np.linalg.norm(calc - mid, axis=1)) <= 0.5 * dist + max(r, r2) + 3.0:
                note.append("calcium in the gap: calcium can hide the lumen on CT")
            add(kind="interruption", title=f"Vessel interrupted for about {gap:.1f} mm (possible blockage)",
                where_lps=mid.round(2).tolist(), vessel=f"{e.name} / {e2.name}", edges=[e.id, e2.id],
                size={"gap_mm": round(gap, 1), "end_to_end_mm": round(dist, 1),
                      "diameters_mm": [round(2 * r, 2), round(2 * r2, 2)]},
                rule=("two vessel ends of similar size point at each other (within 35 degrees) across a gap, and the "
                      "network does not connect them nearby (rule of this program)"), sources=SOURCES["program"],
                confidence="medium" if min(r, r2) >= 1.0 else "low",
                check=("In the scan: a real blockage (occlusion) shows a dark stretch inside the vessel; a vessel that is "
                       "just too thin or faint shows a faint line. If the vessel really continues, you can paint the "
                       "link in the Segment Editor - only if the scan shows it."), notes=note)
    if small_gaps and notes is not None:
        notes.append(f"{small_gaps} gap(s) between ends of vessels narrower than 3 voxels ({3 * vox:.1f} mm) not listed: "
                     "too thin to tell a blockage from a faint vessel")
    unk = getattr(seg, "unkept_tubes", None) if seg is not None else None
    if unk:
        for nd in ends:
            p, t, r, e = info[nd.id]
            if 2 * r < 3.0 * vox:
                continue
            for piece in unk:
                for q in piece["ends_lps"]:
                    q = np.asarray(q, float)
                    v = q - p
                    dist = float(np.linalg.norm(v))
                    if 0 < dist <= max(20.0, 6 * r) and t @ (v / dist) >= np.cos(np.radians(35)):
                        add(kind="interruption",
                            title=f"Vessel may continue {dist:.0f} mm further as a separate piece that was not kept",
                            where_lps=q.round(2).tolist(), vessel=e.name, edges=[e.id],
                            size={"distance_mm": round(dist, 1), "piece_length_mm": piece["length_mm"]},
                            rule="a separate tube-shaped piece (not connected, so not kept) starts in line with this "
                                 "vessel end (rule of this program)", sources=SOURCES["program"], confidence="low",
                            check="Choose 'Also separate elongated pieces' in step 3 to include it, then rebuild.")
                        break


def findings_on_route(result: Optional[Dict], route, g: VesselGraph, margin_mm: float = 3.0) -> List[Dict]:
    """The findings that lie on (or touch) a route: same segment, or within the local radius + margin of it."""
    if not result or route is None:
        return []
    eids = {int(e) for e, _ in route.edges}
    out = []
    for f in result.get("findings", []):
        hit = bool(set(f.get("edges") or []) & eids)
        if not hit and len(route.pts):
            d = np.linalg.norm(route.pts - np.asarray(f["where_lps"], float), axis=1)
            k = int(np.argmin(d))
            hit = d[k] <= float(route.radius[k]) + margin_mm
            if hit:
                f = dict(f)
                f["at_mm_from_route_start"] = round(float(route.s[k]), 1)
        if hit:
            out.append(f)
    return out


CHECK_ONLY_KINDS = {"artery_vein_cut"}       # places to check, not abnormal-looking anatomy


def route_abnormality_summary(found: List[Dict]) -> Dict:
    checks = [f for f in found if f["kind"] in CHECK_ONLY_KINDS]
    found = [f for f in found if f["kind"] not in CHECK_ONLY_KINDS]
    s = {"abnormal_findings": len(found), "bulge_max_ratio": None, "narrowing_max_percent": None,
         "calcium_spots": 0, "kinds": sorted(set(f["kind"] for f in found)), "places_to_check": len(checks)}
    for f in found:
        if f["kind"] == "aneurysm":
            s["bulge_max_ratio"] = max(s["bulge_max_ratio"] or 0, f["size"].get("ratio") or 0)
        if f["kind"] == "narrowing":
            s["narrowing_max_percent"] = max(s["narrowing_max_percent"] or 0, f["size"].get("diameter_reduction_percent") or 0)
        if f["kind"] in ("calcium", "metal"):
            s["calcium_spots"] += int(f["size"].get("spots", 0))
    return s
