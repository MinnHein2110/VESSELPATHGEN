"""Vessel names - every name says where it came from so you can check it.

Sources, most to least reliable:
  'AI label'     : the centreline lies inside a structure recognised by TotalSegmentator
  'connected to' : no AI label, but the segment is reached from an AI-named vessel without
                   passing another named vessel (gives the SYSTEM, e.g. artery, not a name)
  'ID'           : no reliable name; an ID tied to the nearest named vessel
  'user'         : typed or confirmed by you (always wins)
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from .graph import VesselGraph

# TotalSegmentator class -> (readable name, vessel system)
TS_VESSELS: Dict[str, tuple] = {
    "aorta": ("aorta", "systemic artery"),
    "brachiocephalic_trunk": ("brachiocephalic trunk", "systemic artery"),
    "subclavian_artery_right": ("right subclavian artery", "systemic artery"),
    "subclavian_artery_left": ("left subclavian artery", "systemic artery"),
    "common_carotid_artery_right": ("right common carotid artery", "systemic artery"),
    "common_carotid_artery_left": ("left common carotid artery", "systemic artery"),
    "internal_carotid_artery_right": ("right internal carotid artery", "systemic artery"),
    "internal_carotid_artery_left": ("left internal carotid artery", "systemic artery"),
    "iliac_artery_left": ("left iliac artery", "systemic artery"),
    "iliac_artery_right": ("right iliac artery", "systemic artery"),
    "coronary_arteries": ("coronary artery", "systemic artery"),
    "brachiocephalic_vein_left": ("left brachiocephalic vein", "systemic vein"),
    "brachiocephalic_vein_right": ("right brachiocephalic vein", "systemic vein"),
    "superior_vena_cava": ("superior vena cava", "systemic vein"),
    "inferior_vena_cava": ("inferior vena cava", "systemic vein"),
    "iliac_vena_left": ("left iliac vein", "systemic vein"),
    "iliac_vena_right": ("right iliac vein", "systemic vein"),
    "internal_jugular_vein_right": ("right internal jugular vein", "systemic vein"),
    "internal_jugular_vein_left": ("left internal jugular vein", "systemic vein"),
    "portal_vein_and_splenic_vein": ("portal / splenic vein", "portal vein"),
    "pulmonary_vein": ("pulmonary vein", "pulmonary vein"),
    "pulmonary_artery": ("pulmonary artery", "pulmonary artery"),
    "lung_arteries": ("lung artery branch", "pulmonary artery"),
    "lung_veins": ("lung vein branch", "pulmonary vein"),
    "heart": ("heart", "heart"),
    "atrial_appendage_left": ("left atrial appendage", "heart"),
    "atrium_left": ("left atrium", "heart"), "atrium_right": ("right atrium", "heart"),
    "ventricle_left": ("left ventricle", "heart"), "ventricle_right": ("right ventricle", "heart"),
    "liver_vessels": ("liver vessel", "unknown"),
}

BONE_WORDS = ("bone_union", "vertebrae", "rib_", "skull", "sacrum", "hip_", "femur", "humerus", "scapula", "clavicula", "sternum",
              "costal_cartilages", "tibia", "fibula", "patella", "ulna", "radius", "carpal", "tarsal", "phalanges",
              "mandible", "teeth", "hyoid")


def is_bone(cls: str) -> bool:
    return any(w in cls for w in BONE_WORDS)


MUSCLE_CLASSES = ("muscle_union", "autochthon_left", "autochthon_right", "iliopsoas_left", "iliopsoas_right", "gluteus_maximus_left",
                  "gluteus_maximus_right", "gluteus_medius_left", "gluteus_medius_right")
# organs whose tissue itself lights up with contrast: inside them only clearly tube-shaped bright voxels are vessels
ENHANCING_ORGANS = ("organ_union", "spleen", "kidney_right", "kidney_left", "liver", "pancreas", "stomach", "small_bowel", "duodenum",
                    "colon", "adrenal_gland_right", "adrenal_gland_left", "thyroid_gland", "urinary_bladder",
                    "prostate", "gallbladder", "esophagus", "kidney_cyst_left", "kidney_cyst_right")


def is_lung_parenchyma(cls: str) -> bool:
    """True for AI lung lobe/union parenchyma labels, never for lung_arteries / lung_veins."""
    return cls.startswith("lung_") and cls not in TS_VESSELS
HEART_CLASSES = ("heart", "atrial_appendage_left", "atrium_left", "atrium_right", "ventricle_left", "ventricle_right",
                 "myocardium")
ARTERY_BLOOD_CLASSES = ("aorta", "iliac_artery_left", "iliac_artery_right", "common_carotid_artery_left",
                        "common_carotid_artery_right", "subclavian_artery_left", "subclavian_artery_right",
                        "brachiocephalic_trunk", "internal_carotid_artery_left", "internal_carotid_artery_right",
                        "pulmonary_artery")


def masks_from_labels(label_arr: np.ndarray, class_map: Dict[int, str], exclude_heart: bool = True,
                      image_arr: Optional[np.ndarray] = None):
    """Masks used by the vessel finder, all from the AI labels:
    blood (arteries, to measure blood brightness), tissue (muscle, to measure tissue brightness),
    organs (enhancing organs - only tube-shaped voxels allowed), exclude (bones [+ heart]),
    connect (every AI vessel - pieces touching these are kept), artery / vein (to cut thin kissing bridges)."""
    ids = lambda names: [k for k, v in class_map.items() if v in names]
    isin = lambda names: (np.isin(label_arr, ids(names)) if ids(names) else None)
    bone_ids = [k for k, v in class_map.items() if is_bone(v)]
    excl = np.isin(label_arr, bone_ids) if bone_ids else np.zeros(label_arr.shape, bool)
    if exclude_heart:
        h = isin(HEART_CLASSES)
        if h is not None:
            excl |= h
    vessel_names = [k for k in TS_VESSELS if TS_VESSELS[k][1] != "heart"]
    artery_names = [k for k in vessel_names if TS_VESSELS[k][1] in ("systemic artery", "pulmonary artery")]
    vein_names = [k for k in vessel_names if TS_VESSELS[k][1] in ("systemic vein", "pulmonary vein", "portal vein")]
    blood_m = isin(ARTERY_BLOOD_CLASSES)
    tissue_m = isin(MUSCLE_CLASSES)
    vein_ids = ids(vein_names)
    if image_arr is not None and blood_m is not None and blood_m.any() and vein_ids:
        art_med = float(np.median(image_arr[blood_m]))
        tis_med = float(np.median(image_arr[tissue_m])) if (tissue_m is not None and tissue_m.any()) else float(np.percentile(image_arr, 50))
        if art_med > tis_med:
            vein_cut = tis_med + 0.35 * (art_med - tis_med)
            sel = np.isin(label_arr, vein_ids)                    # one pass; then group the few vein voxels
            lv, iv = label_arr[sel], np.asarray(image_arr[sel], np.float32)
            order = np.argsort(lv, kind="stable")
            lv, iv = lv[order], iv[order]
            keys, starts = np.unique(lv, return_index=True)
            ends = list(starts[1:]) + [lv.size]
            p75 = {int(k): float(np.percentile(iv[a:b], 75)) for k, a, b in zip(keys, starts, ends)}
            vein_ids = [k for k in vein_ids if k in p75 and p75[k] >= vein_cut]
    # muscle is treated like an enhancing organ (only tube-shaped voxels kept); the lungs get their own rule
    # (see segment.LUNG_RULE): a vessel in the lung runs through air, so "tube-shaped" is not asked there
    organ_ids = [k for k, v in class_map.items() if (v in ENHANCING_ORGANS or v in MUSCLE_CLASSES)]
    lung_ids = [k for k, v in class_map.items() if is_lung_parenchyma(v)]
    connect_m = isin(vessel_names)
    organs_m = np.isin(label_arr, organ_ids) if organ_ids else None
    lung_m = np.isin(label_arr, lung_ids) if lung_ids else None
    if connect_m is not None:
        if organs_m is not None:
            organs_m &= ~connect_m
        if lung_m is not None:
            lung_m &= ~connect_m
    masks = {"blood": blood_m, "tissue": tissue_m, "organs": organs_m, "lung": lung_m,
             "exclude": excl, "connect": connect_m, "bone": np.isin(label_arr, bone_ids) if bone_ids else None,
             "artery": isin(artery_names), "vein": np.isin(label_arr, vein_ids) if vein_ids else None}
    for k in ("blood", "tissue", "organs", "lung", "connect", "artery", "vein"):
        if masks[k] is not None and not masks[k].any():
            masks[k] = None
    info = {"bone_classes": len(bone_ids), "heart_excluded": exclude_heart,
            "blood_measured_in": [class_map[k] for k in ids(ARTERY_BLOOD_CLASSES) if np.any(label_arr == k)],
            "tissue_measured_in": [class_map[k] for k in ids(MUSCLE_CLASSES) if np.any(label_arr == k)]}
    return masks, info


def vessel_class_brightness(image, label_img, class_map: Dict[int, str]) -> Dict[str, float]:
    """Median scan brightness inside every AI-labelled vessel (tells which vessels hold contrast)."""
    import SimpleITK as sitk

    img = sitk.GetArrayViewFromImage(image)
    lab = sitk.GetArrayViewFromImage(label_img)
    out = {}
    for k, v in class_map.items():
        if v in TS_VESSELS and TS_VESSELS[v][1] != "heart":
            m = lab == k
            if m.any():
                out[v] = float(np.median(img[m]))
    return out


def label_edges(g: VesselGraph, label_img, class_map: Dict[int, str], min_fraction: float = 0.5,
                class_brightness: Optional[Dict[str, float]] = None, lumen_threshold: Optional[float] = None):
    """Attach AI-label fractions, names and systems to every segment.

    A label is NOT used as a name when that vessel holds no contrast in this scan (its median brightness is
    below the lumen threshold): an enhanced segment cannot be an un-enhanced vessel, it is only lying next to it."""
    import SimpleITK as sitk

    dark = set()
    if class_brightness and lumen_threshold is not None:
        dark = {c for c, hu in class_brightness.items() if hu < lumen_threshold}
    g.meta["vessels_without_contrast"] = sorted(dark)
    arr = sitk.GetArrayViewFromImage(label_img)
    shape = np.array(arr.shape)
    best_of: Dict[int, tuple] = {}
    for e in g.edges.values():
        idx = np.array([label_img.TransformPhysicalPointToIndex(tuple(map(float, p))) for p in e.pts])[:, ::-1]
        ok = np.all((idx >= 0) & (idx < shape), axis=1)
        vals = np.zeros(len(idx), int)
        vals[ok] = arr[tuple(idx[ok].T)]
        fr: Dict[str, float] = {}
        for v in np.unique(vals):
            if v == 0:
                continue
            fr[class_map.get(int(v), f"label_{int(v)}")] = round(float(np.mean(vals == v)), 3)
        e.labels = fr
        vessel_fr = {k: f for k, f in fr.items() if k in TS_VESSELS and k not in dark}
        if vessel_fr:
            best = max(vessel_fr, key=vessel_fr.get)
            if vessel_fr[best] >= min_fraction:
                best_of[e.id] = (best, vessel_fr[best])
        bone_fr = sum(f for k, f in fr.items() if is_bone(k))
        if bone_fr > 0.3 and "touches bone" not in e.flags:
            e.flags.append("touches bone")
    # size check: a segment inside an AI vessel outline is only THAT vessel if it is not far thinner than the vessel's
    # main segments (coarse AI outlines also contain small branches running along the big vessel)
    trunk_r: Dict[str, float] = {}
    for cls in set(b for b, _ in best_of.values()):
        ee = [g.edges[i] for i, (b, f) in best_of.items() if b == cls and f >= 0.8]
        if not ee:
            continue
        rr = np.array([float(np.median(x.radius)) for x in ee])
        ll = np.array([x.length for x in ee])
        top = rr >= 0.5 * rr.max()
        order = np.argsort(rr[top])
        cum = np.cumsum(ll[top][order])
        trunk_r[cls] = float(rr[top][order][np.searchsorted(cum, 0.5 * cum[-1])])
    g.meta["ai_vessel_trunk_radius_mm"] = {k: round(v, 2) for k, v in trunk_r.items()}
    for e in g.edges.values():
        if e.name_source == "user" or e.id not in best_of:
            continue
        best, f = best_of[e.id]
        r_e = float(np.median(e.radius))
        R_c = trunk_r.get(best)
        nm, system = TS_VESSELS[best]
        if R_c is not None and r_e < 0.35 * R_c:
            msg = (f"lies inside the AI outline '{best}' but is far too thin to be the {nm} "
                   f"(d {2 * r_e:.1f} mm vs {2 * R_c:.1f} mm): probably a branch running next to it")
            if not any(x.startswith("inside AI outline") for x in e.flags):
                e.flags.append(f"inside AI outline '{best}' but too thin to be it")
            if e.name_source == "AI label":
                e.name, e.name_source, e.name_reason = "", "", msg
                e.system, e.system_source = "unknown", ""
            else:
                e.name_reason = e.name_reason or msg
            continue
        e.name, e.name_source = nm, "AI label"
        e.name_reason = (f"{100 * f:.0f}% of this segment's centreline lies inside the region "
                         f"TotalSegmentator labelled '{best}'")
        e.system, e.system_source = system, "AI label"
        if system == "heart" and "heart" not in e.flags:
            e.flags.append("heart")


def propagate_systems(g: VesselGraph):
    """Give unlabelled segments the system (artery/vein/...) of the labelled vessels they connect to.
    Where an artery-labelled and a vein-labelled region meet outside the heart, flag possible contact."""
    import networkx as nx

    G = nx.Graph()
    for e in g.edges.values():
        G.add_node(("e", e.id))
    for nd in g.nodes.values():
        inc = g.incident(nd.id)
        for i in range(len(inc)):
            for j in range(i + 1, len(inc)):
                G.add_edge(("e", inc[i]), ("e", inc[j]))
    labelled = {e.id: e.system for e in g.edges.values() if e.system not in ("unknown", "", "heart")}
    # multi-source BFS: nearest labelled segment decides
    owner: Dict[int, tuple] = {}
    frontier = [(eid, eid) for eid in labelled]
    for eid in labelled:
        owner[eid] = (eid, 0)
    depth = 0
    while frontier:
        depth += 1
        nxt = []
        for eid, src in frontier:
            for nb in G.neighbors(("e", eid)):
                k = nb[1]
                if "heart" in g.edges[k].flags:
                    continue
                if k not in owner:
                    owner[k] = (src, depth)
                    nxt.append((k, src))
                elif labelled.get(owner[k][0]) != labelled[src] and owner[k][1] >= depth - 1 and k not in labelled:
                    if "artery-vein contact?" not in g.edges[k].flags:
                        g.edges[k].flags.append("artery-vein contact?")
        frontier = nxt
    for eid, (src, d) in owner.items():
        e = g.edges[eid]
        if eid in labelled or e.system_source == "user":
            continue
        e.system = labelled[src]
        e.system_source = f"connected to {g.edges[src].name or 'a labelled vessel'} ({d} segment(s) away)"


def assign_ids(g: VesselGraph):
    """Every unnamed segment gets a stable, checkable ID tied to the nearest named vessel."""
    import networkx as nx

    G = nx.Graph()
    for nd in g.nodes.values():
        inc = g.incident(nd.id)
        for i in range(len(inc)):
            for j in range(i + 1, len(inc)):
                G.add_edge(inc[i], inc[j])
    named = [e.id for e in g.edges.values() if e.name and e.name_source in ("AI label", "user", "anatomy rule")]
    closest: Dict[int, tuple] = {}
    if named:
        frontier = sorted(n for n in named if n in G)
        for n in frontier:
            closest[n] = (0, n)
        for depth in range(1, 51):
            if not frontier:
                break
            nxt = []
            for u in frontier:
                src = closest[u][1]
                for w in G.neighbors(u):
                    if w not in closest:
                        closest[w] = (depth, src)
                        nxt.append(w)
            nxt.sort(key=lambda w: closest[w][1])
            frontier = nxt
    for e in g.edges.values():
        if e.name and e.name_source in ("AI label", "user", "anatomy rule"):
            continue
        best, near = closest.get(e.id, (None, None))
        d = 2 * float(np.median(e.radius))
        if near is not None:
            e.name = f"branch #{e.id} (d {d:.1f} mm, {best} segment(s) from {g.edges[near].name})"
        else:
            e.name = f"vessel #{e.id} (d {d:.1f} mm)"
        e.name_source = "ID"
        why = "no reliable anatomical name: ID with size and the nearest named vessel"
        thin = [f for f in e.flags if f.startswith("inside AI outline")]
        e.name_reason = why + (f" ({thin[0]})" if thin else "")


def apply_user_names(g: VesselGraph, saved: List[Dict], tol_mm: float = 3.0):
    """Re-apply names the user typed/confirmed earlier (matched by segment middle point)."""
    for s in saved:
        mid = np.asarray(s["mid"], float)
        best, bd = None, np.inf
        for e in g.edges.values():
            d = float(np.linalg.norm(e.pts[len(e.pts) // 2] - mid))
            if d < bd:
                best, bd = e, d
        if best is not None and bd <= tol_mm:
            best.name, best.name_source, best.name_confirmed = s["name"], "user", True
            best.name_reason = "named / confirmed by you"
            if s.get("system"):
                best.system, best.system_source = s["system"], "user"


# --------------------------------------------------------------------------------------------------------------
# Anatomy rules: names from WHERE a branch goes (organ it reaches) and WHAT it comes from (AI-named parent).
# Every name states the rule and the evidence, so it can be checked.
# --------------------------------------------------------------------------------------------------------------
ORGAN_TARGETS = {
    "kidney_left": "left renal artery", "kidney_right": "right renal artery",
    "spleen": "splenic artery", "liver": "hepatic artery",
}


def _downstream(g: VesselGraph, eid: int, start_node: int, limit: int = 400):
    """Segments reached from edge `eid` going away from `start_node` along the estimated flow."""
    out, stack, seen_n = [], [(eid, start_node)], {start_node}
    while stack and len(out) < limit:
        e_id, frm = stack.pop()
        e = g.edges[e_id]
        out.append(e_id)
        nxt = e.b if e.a == frm else e.a
        if nxt in seen_n:
            continue
        seen_n.add(nxt)
        for k in g.incident(nxt):
            if k == e_id:
                continue
            f = g.edges[k]
            # follow only segments whose flow leaves `nxt` (or unknown flow)
            away = (f.flow == 1 and f.a == nxt) or (f.flow == -1 and f.b == nxt) or f.flow == 0
            if away:
                stack.append((k, nxt))
    return out


def anatomy_rules(g: VesselGraph, label_img, class_map: Dict[int, str]) -> int:
    """Name first-generation branches of the aorta by the organ their downstream vessels end in.

    Rule: a branch leaving an AI-labelled aorta segment, whose downstream vessel ENDS lie mostly (>= 60%) inside
    one organ (AI label), is named after that organ's artery (renal, splenic, hepatic).  Two branches to the same
    kidney: the bigger is 'renal artery', the other 'accessory renal artery'.  Branches that already have an
    AI name or a user name are left alone.  Returns the number of segments named."""
    import SimpleITK as sitk

    lab = sitk.GetArrayViewFromImage(label_img)
    shape = np.array(lab.shape)
    inv = {v: k for k, v in class_map.items()}
    organ_vals = {inv[o]: o for o in ORGAN_TARGETS if o in inv}
    if not organ_vals:
        return 0

    from scipy import ndimage as ndi

    sp = np.array(label_img.GetSpacing())[::-1]
    reach_mm = 10.0  # a vessel end within 10 mm of an organ counts as reaching it (vessels inside organs are
    #                  often not visible, so arteries stop at the organ's doorway, the hilum)
    dist_maps = {}
    for val, organ in organ_vals.items():
        m = lab == val
        if not m.any():
            continue
        zz, yy, xx = np.nonzero(m)
        pad = np.ceil(reach_mm / sp).astype(int) + 1
        lo = np.maximum([zz.min(), yy.min(), xx.min()] - pad, 0)
        hi = np.minimum([zz.max(), yy.max(), xx.max()] + pad + 1, shape)
        sl = tuple(slice(lo[i], hi[i]) for i in range(3))
        dist_maps[organ] = (lo, hi, ndi.distance_transform_edt(~m[sl], sampling=sp))

    def organ_at(p):
        idx = np.array(label_img.TransformPhysicalPointToIndex(tuple(map(float, p))))[::-1]
        best, bd = None, reach_mm
        for organ, (lo, hi, dm) in dist_maps.items():
            if np.all(idx >= lo) and np.all(idx < hi):
                d = float(dm[tuple(idx - lo)])
                if d <= bd:
                    best, bd = organ, d
        return best

    aorta_nodes = set()
    for e in g.edges.values():
        if e.name == "aorta" and e.name_source in ("AI label", "user"):
            aorta_nodes.update((e.a, e.b))
    cands = []
    for nid in aorta_nodes:
        for eid in g.incident(nid):
            e = g.edges[eid]
            if e.name_source in ("AI label", "user") or e.system not in ("systemic artery", "unknown"):
                continue
            sub = _downstream(g, eid, nid)
            ends = []
            for k in sub:
                f = g.edges[k]
                for n_ in (f.a, f.b):
                    if g.nodes[n_].kind == "end":
                        ends.append(g.nodes[n_].pos)
            # also sample the distal half of every downstream segment (ends can stop just short of the organ)
            pts = ends + [g.edges[k].pts[-1] for k in sub]
            hits = [organ_at(p) for p in pts]
            if not hits:
                continue
            counts = {}
            for h in hits:
                if h:
                    counts[h] = counts.get(h, 0) + 1
            if not counts:
                continue
            organ, n_hit = max(counts.items(), key=lambda kv: kv[1])
            frac = n_hit / len(hits)
            if frac >= 0.6 and n_hit >= 1:
                cands.append((organ, eid, frac, float(np.median(e.radius)), len(sub)))
    named = 0
    by_organ: Dict[str, list] = {}
    for c in cands:
        by_organ.setdefault(c[0], []).append(c)
    for organ, lst in by_organ.items():
        lst.sort(key=lambda c: -c[3])
        for rank, (o, eid, frac, r, nsub) in enumerate(lst):
            e = g.edges[eid]
            base = ORGAN_TARGETS[o]
            e.name = base if rank == 0 else f"accessory {base}"
            e.name_source = "anatomy rule"
            e.name_reason = (f"branch of the AI-labelled aorta; {100 * frac:.0f}% of the vessel ends downstream of it lie "
                             f"inside or within 10 mm of the AI-labelled {o.replace('_', ' ')}"
                             + ("" if rank == 0 else f"; smaller than the main one ({2 * r:.1f} mm)"))
            e.system, e.system_source = "systemic artery", "anatomy rule"
            named += 1
    return named
