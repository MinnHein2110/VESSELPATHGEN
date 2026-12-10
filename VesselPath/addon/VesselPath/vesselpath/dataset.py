"""Random REAL path dataset: many vessel paths of a length you choose, all cut
from the patient's own vessel model.  Nothing synthetic: every sample is an
unmodified piece of the real geometry, cut exactly like a manual path.

Ways to vary the sampling (all reproducible with the random seed):
  direction   : 'follow_flow' (start upstream, end downstream - default),
                'against_flow', 'any'
  at branches : 'equal' chance, 'by_size' (bigger branch more likely, ~d^2), 'main' (always the bigger one)
  length      : fixed +- tolerance, or a random length in [min, max]
  filters     : diameter range, vessel system (e.g. arteries only), names to include / exclude,
                skip heart chambers and suspected artery-vein contacts
  diversity   : maximum overlap between any two samples

Every sample folder gets the full export (STL in mm and m, centreline with the
diameter profile, info.json with smallest diameter + location, branches, flow,
names with sources, quality checks) and one row in manifest.csv.
"""
from __future__ import annotations

from . import heartbeat

import csv
import json
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from .graph import VesselGraph


@dataclass
class DatasetSettings:
    n_samples: int = 20
    length_mm: float = 40.0
    length_tolerance_mm: float = 2.0
    length_range_mm: Optional[Sequence[float]] = None   # (min, max) -> random length per sample
    direction: str = "follow_flow"                        # 'follow_flow' | 'against_flow' | 'any'
    branch_choice: str = "equal"                          # 'equal' | 'by_size' | 'main'
    min_diameter_mm: float = 0.0
    max_diameter_mm: float = 1e9
    systems: Optional[Sequence[str]] = None               # e.g. ['systemic artery']
    include_names: Optional[Sequence[str]] = None         # sample only paths that touch these names (substring)
    exclude_flags: Sequence[str] = ("heart", "artery-vein contact?")
    end_clearance_factor: float = 1.0                     # path ends must be this many (junction r + vessel r) from branch points
    max_overlap: float = 0.5                              # 0..1 share of a path that may repeat another sample
    stub_mm: float = 1.0
    stub_boundary: str = "wall"
    seed: int = 1
    max_attempts_per_sample: int = 400
    abnormal: str = "any"                                 # 'any' | 'only_abnormal' | 'only_normal' (needs findings)


@dataclass
class SampleResult:
    index: int
    folder: str
    ok: bool
    info: Dict = field(default_factory=dict)
    reason: str = ""


def _edge_ok(e, st: DatasetSettings) -> bool:
    d = 2 * float(np.median(e.radius))
    if d < st.min_diameter_mm or d > st.max_diameter_mm:
        return False
    if any(f in e.flags for f in st.exclude_flags):
        return False
    if st.systems and e.system not in st.systems:
        return False
    return True


def _clear_of_junctions(g: VesselGraph, eid: int, k: int, factor: float) -> bool:
    e = g.edges[eid]
    s = e.arclength
    r = float(e.radius[k])
    for nid, sk in ((e.a, 0.0), (e.b, s[-1])):
        nd = g.nodes[nid]
        if nd.kind == "junction" and abs(s[k] - sk) < factor * (nd.radius + r):
            return False
        if nd.kind == "end" and abs(s[k] - sk) < r:   # not inside the rounded tip of a vessel end
            return False
    return True


def _walk(g: VesselGraph, rng, st: DatasetSettings, target: float):
    """One random walk of `target` mm. Returns (segments, node_ids) or (None, reason)."""
    edges = [e for e in g.edges.values() if _edge_ok(e, st) and len(e.pts) > 2]
    if not edges:
        return None, "no vessel segment matches the filters"
    L = np.array([e.length for e in edges])
    e = edges[rng.choice(len(edges), p=L / L.sum())]
    s = e.arclength
    k = int(np.searchsorted(s, rng.uniform(0, s[-1])))
    k = min(max(k, 1), len(s) - 2)
    if not _clear_of_junctions(g, e.id, k, st.end_clearance_factor):
        return None, "start too close to a branch point"
    if st.direction == "follow_flow":
        d = e.flow if e.flow != 0 else 0
        if d == 0:
            return None, "start segment has no flow direction"
    elif st.direction == "against_flow":
        d = -e.flow if e.flow != 0 else 0
        if d == 0:
            return None, "start segment has no flow direction"
    else:
        d = rng.choice([-1, 1])
    segs, nodes, visited = [], [], set()
    remaining = target
    cur_e, cur_k, cur_d = e, k, d
    while True:
        s = cur_e.arclength
        end_idx = len(s) - 1 if cur_d > 0 else 0
        avail = abs(s[end_idx] - s[cur_k])
        if avail >= remaining:
            goal = s[cur_k] + cur_d * remaining
            j = int(np.argmin(np.abs(s - goal)))
            segs.append((cur_e.id, cur_k, j))
            return (segs, nodes), "ok"
        segs.append((cur_e.id, cur_k, end_idx))
        remaining -= avail
        node = cur_e.b if cur_d > 0 else cur_e.a
        if node in visited or g.nodes[node].kind != "junction":
            return None, "reached a vessel end before the length was reached"
        visited.add(node)
        nodes.append(node)
        cands = []
        for eid in g.incident(node):
            if eid == cur_e.id:
                continue
            ne = g.edges[eid]
            if not _edge_ok(ne, st) or ne.a == ne.b:
                continue
            nd = 1 if ne.a == node else -1
            if st.direction == "follow_flow" and ne.flow * nd != 1:
                continue
            if st.direction == "against_flow" and ne.flow * nd != -1:
                continue
            far = ne.b if nd > 0 else ne.a
            if far in visited:
                continue
            cands.append((ne, nd))
        if not cands:
            return None, "no allowed branch to continue at a branch point"
        if st.branch_choice == "main":
            ne, nd = max(cands, key=lambda c: float(np.median(c[0].radius)))
        else:
            w = np.array([float(np.median(c[0].radius)) ** 2 if st.branch_choice == "by_size" else 1.0 for c in cands])
            ne, nd = cands[rng.choice(len(cands), p=w / w.sum())]
        cur_e, cur_k, cur_d = ne, (0 if nd > 0 else len(ne.pts) - 1), nd


def _footprint(segs, bucket_mm: float = 1.0, g: Optional[VesselGraph] = None):
    fp = set()
    for eid, i0, i1 in segs:
        s = g.edges[eid].arclength
        a, b = sorted((s[i0], s[i1]))
        for q in np.arange(np.floor(a / bucket_mm), np.ceil(b / bucket_mm) + 1):
            fp.add((eid, int(q)))
    return fp


def generate(g: VesselGraph, surface, out_dir: str, st: DatasetSettings, scan_meta: Optional[Dict] = None,
             progress: Optional[Callable[[str], None]] = None, findings: Optional[Dict] = None) -> Dict:
    from . import cut, export
    from . import findings as fnd

    say = progress or (lambda m: None)
    rng = np.random.default_rng(st.seed)
    os.makedirs(out_dir, exist_ok=True)
    accepted: List[SampleResult] = []
    footprints = []
    seen = set()
    rejects: Dict[str, int] = {}
    t0 = time.time()
    idx = 0
    attempts_total = 0
    while len(accepted) < st.n_samples:
        tries = 0
        ok_sample = None
        while tries < st.max_attempts_per_sample:
            tries += 1
            heartbeat.tick()
            attempts_total += 1
            target = float(rng.uniform(*st.length_range_mm)) if st.length_range_mm else float(st.length_mm)
            # the end cuts sit about one centreline step inside each end of the walk: walk that much further
            step = float(g.meta.get("iso_spacing_mm", 0.5)) * 0.5
            res, why = _walk(g, rng, st, target + 2.0 * max(step, 0.25))
            if res is None:
                rejects[why] = rejects.get(why, 0) + 1
                continue
            segs, nodes = res
            eid_end, _, k_end = segs[-1]
            if not _clear_of_junctions(g, eid_end, k_end, st.end_clearance_factor):
                rejects["end too close to a branch point"] = rejects.get("end too close to a branch point", 0) + 1
                continue
            key = tuple(segs)
            if key in seen:
                rejects["duplicate"] = rejects.get("duplicate", 0) + 1
                continue
            fp = _footprint(segs, 1.0, g)
            if footprints and max(len(fp & f) / max(1, min(len(fp), len(f))) for f in footprints) > st.max_overlap:
                rejects["overlaps an earlier sample too much"] = rejects.get("overlaps an earlier sample too much", 0) + 1
                continue
            route = g.route_from_walk(segs)
            route.node_ids = list(nodes)
            if st.include_names and not any(any(w.lower() in (g.edges[e].name or "").lower() for w in st.include_names)
                                            for e, _ in route.edges):
                rejects["does not touch the requested vessels"] = rejects.get("does not touch the requested vessels", 0) + 1
                continue
            if abs(route.length - target) > st.length_tolerance_mm + 3.0 * max(step, 0.25):
                rejects["length off target"] = rejects.get("length off target", 0) + 1
                continue
            try:
                dom = cut.extract_domain(g, surface, route, st.stub_mm, st.stub_boundary)
            except Exception as ex:  # keep going; record why
                rejects[f"cutting failed: {type(ex).__name__}"] = rejects.get(f"cutting failed: {type(ex).__name__}", 0) + 1
                continue
            if not dom.checks.get("ok"):
                rejects["quality check failed (not watertight / self-intersecting)"] = rejects.get(
                    "quality check failed (not watertight / self-intersecting)", 0) + 1
                continue
            on = fnd.findings_on_route(findings, route, g) if findings else []
            on_abn = [f for f in on if f["kind"] not in fnd.CHECK_ONLY_KINDS]
            if st.abnormal == "only_abnormal" and not on_abn:
                rejects["no abnormal-looking place on it"] = rejects.get("no abnormal-looking place on it", 0) + 1
                continue
            if st.abnormal == "only_normal" and on_abn:
                rejects["has an abnormal-looking place"] = rejects.get("has an abnormal-looking place", 0) + 1
                continue
            # the tolerance applies to the length of the FINISHED domain (between the two end cuts)
            L_cut = export.path_metrics(dom, g)["path_length_mm"]
            if abs(L_cut - target) > st.length_tolerance_mm:
                rejects["length off target after the end cuts"] = rejects.get("length off target after the end cuts", 0) + 1
                continue
            ok_sample = (route, dom, segs, fp, target, tries, on)
            break
        if ok_sample is None:
            say(f"stopped: could not find another valid path after {st.max_attempts_per_sample} attempts")
            break
        route, dom, segs, fp, target, tries, on = ok_sample
        idx += 1
        seen.add(tuple(segs))
        footprints.append(fp)
        folder = os.path.join(out_dir, f"sample_{idx:04d}")
        sampling = {"dataset_sample": idx, "seed": st.seed, "settings": asdict(st), "target_length_mm": round(target, 3),
                    "attempts_for_this_sample": tries,
                    "start_lps_mm": next(c for c in dom.cuts if c.key == "start").origin.round(3).tolist(),
                    "end_lps_mm": next(c for c in dom.cuts if c.key == "end").origin.round(3).tolist(),
                    "walk_start_lps_mm": route.pts[0].round(3).tolist(), "walk_end_lps_mm": route.pts[-1].round(3).tolist(),
                    "segments_walked": [{"segment_id": int(e), "from_index": int(a), "to_index": int(b)} for e, a, b in segs]}
        res = export.export_domain(dom, g, folder, f"sample_{idx:04d}", scan_meta,
                                   extra={"sampling": sampling, "abnormal_findings_on_this_path": on,
                                          "abnormality_summary": fnd.route_abnormality_summary(on),
                                          "abnormal_findings_checked": bool(findings)})
        accepted.append(SampleResult(idx, folder, True, res["info"]))
        say(f"sample {idx}/{st.n_samples}: {route.length:.1f} mm, min d {res['info']['path']['diameter_equivalent_mm']['min']:.2f} mm")
    manifest = os.path.join(out_dir, "manifest.csv")
    cols = ["sample", "folder", "length_mm", "min_diameter_mm", "min_diameter_at_mm", "max_diameter_mm", "mean_diameter_mm",
            "min_inscribed_diameter_mm", "inlet_diameters_mm", "outlet_diameters_mm", "side_branches", "branch_points",
            "tortuosity", "max_curvature_1_per_mm", "vessels", "volume_mm3", "watertight", "warnings",
            "abnormal_findings", "abnormal_kinds", "bulge_max_ratio", "narrowing_max_percent", "calcium_spots"]
    with open(manifest, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for a in accepted:
            p = a.info["path"]
            b = a.info["boundaries"]
            w.writerow([a.index, os.path.basename(a.folder), p["path_length_mm"], p["diameter_equivalent_mm"]["min"],
                        p["diameter_equivalent_mm"]["min_at_mm_from_start"], p["diameter_equivalent_mm"]["max"],
                        p["diameter_equivalent_mm"]["mean"], p["diameter_inscribed_mm"]["min"],
                        ";".join(f"{x['diameter_equivalent_mm']:.3f}" for x in b if x.get("role") == "inlet"),
                        ";".join(f"{x['diameter_equivalent_mm']:.3f}" for x in b if x.get("role") == "outlet"),
                        p["side_branches"], p["branch_points_on_path"], p["tortuosity"],
                        p["curvature_1_per_mm"]["max"], " > ".join(v["name"] for v in p["vessels_along_path"]),
                        a.info["quality_checks"].get("volume_mm3"), a.info["quality_checks"].get("watertight"),
                        len(a.info["warnings"]),
                        *(lambda s_: [s_["abnormal_findings"] if a.info.get("abnormal_findings_checked") else "not checked",
                                      " ".join(s_["kinds"]), s_["bulge_max_ratio"], s_["narrowing_max_percent"],
                                      s_["calcium_spots"]])(a.info.get("abnormality_summary") or
                                                            fnd.route_abnormality_summary([]))])
    summary = {"samples_made": len(accepted), "requested": st.n_samples, "attempts": attempts_total,
               "rejected_by_reason": rejects, "seconds": round(time.time() - t0, 1), "manifest": manifest,
               "settings": asdict(st), "real_data_only": True,
               "note": ("Paths from one patient overlap and are strongly correlated. For machine learning, split "
                        "training and test data by PATIENT, not by path.")}
    with open(os.path.join(out_dir, "dataset_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=str)
    return summary
