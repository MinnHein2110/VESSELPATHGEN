"""Export a CFD domain with everything needed to check and use it.

Files (all in one folder per path):
  <name>_patches_mm.stl / _patches_m.stl   one ASCII STL, one named solid per boundary (OpenFOAM style)
  <name>_<patch>_mm.stl / _m.stl           one binary STL per boundary (Fluent / COMSOL / STAR-CCM+ style)
  <name>_domain.vtp                        whole closed surface, cell array PatchId (ParaView / Slicer)
  <name>_centerline.vtp / .csv             path centreline with diameter at every point
  <name>_info.json                         every measurement, with how it was obtained
  <name>_summary.txt                       the same in plain words
Coordinates: DICOM patient coordinates (LPS).  No patient identifiers are written.
"""
from __future__ import annotations

import csv
import json
import os
import re
import time
from typing import Dict, List, Optional

import numpy as np

from . import __version__
from .flow import MU_BLOOD, RHO_BLOOD


def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", s).strip("_") or "patch"


def opening_flow(domain, g) -> None:
    """Decide inlet / outlet / closed for every patch, from the estimated flow on the cut segment."""
    route = domain.route
    route_dir = {eid: d for eid, d in route.edges}
    for p in domain.patches:
        if p["id"] == 0:
            p["role"] = "wall"
            continue
        c = next(c for c in domain.cuts if c.key == p["cut"])
        e = g.edges.get(c.edge_id)
        p["vessel_name"] = e.name if e else ""
        p["vessel_name_source"] = e.name_source if e else ""
        if c.boundary == "wall":
            p["role"] = "wall"
        direction = 0
        if e is not None and e.flow != 0:
            if c.kind == "path_end":
                along = e.flow * route_dir.get(e.id, 1)  # +1: blood moves from path start towards path end
                direction = along if c.key == "start" else -along   # +1 = into the domain
            else:
                nid = int(c.key.split("_at_")[1])
                away = e.flow if e.a == nid else -e.flow          # +1: blood flows from the junction into the branch
                direction = -away
        p["blood_flow"] = {1: "into the domain", -1: "out of the domain", 0: "unknown"}[int(np.sign(direction))]
        p["blood_flow_source"] = e.flow_source if e else ""
        p["flow_fraction_of_inflow"] = None if e is None or e.flow_fraction is None else round(e.flow_fraction, 5)
        p["flow_rate_ml_s"] = None if e is None or e.flow_rate is None else round(e.flow_rate, 4)
        rng_ = None if e is None else getattr(e, "flow_fraction_range", None)
        p["flow_fraction_range_5_95"] = None if not rng_ else [round(float(rng_[0]), 5), round(float(rng_[1]), 5)]
        if rng_ and p["flow_rate_ml_s"] and e.flow_fraction:
            tot = e.flow_rate / e.flow_fraction
            p["flow_rate_ml_s_range_5_95"] = [round(float(rng_[0]) * tot, 4), round(float(rng_[1]) * tot, 4)]
        if e is not None and getattr(e, "radius_uncertainty_mm", None) is not None:
            p["vessel_voxels_across"] = e.voxels_across
            p["vessel_resolved"] = e.resolved
            p["radius_uncertainty_mm"] = e.radius_uncertainty_mm
        if p.get("flow_rate_ml_s"):
            d = p["diameter_equivalent_mm"] * 1e-3
            q = p["flow_rate_ml_s"] * 1e-6
            p["mean_velocity_m_s"] = round(q / (np.pi * d * d / 4), 4)
            p["reynolds_number"] = round(4 * RHO_BLOOD * q / (np.pi * MU_BLOOD * d), 1)
        if c.boundary != "wall":
            p["role"] = {1: "inlet", -1: "outlet", 0: "opening"}[int(np.sign(direction))]
    k = {"inlet": 0, "outlet": 0, "opening": 0, "wall": 0}
    for p in domain.patches:
        if p["id"] == 0:
            p["cfd_name"] = "wall"
            continue
        r = p["role"]
        k[r] += 1
        p["cfd_name"] = f"{r}_{k[r]}" if r != "wall" else f"wall_stub_{k[r]}"


def _curvature(P: np.ndarray, s: np.ndarray):
    if len(P) < 5:
        return np.zeros(len(P))
    from scipy.ndimage import gaussian_filter1d

    ds = np.gradient(s)
    ds[ds == 0] = 1e-9
    step = float(np.median(ds)) or 0.25
    T = np.gradient(gaussian_filter1d(P, max(1.0, 1.0 / step), axis=0, mode="nearest"), axis=0) / ds[:, None]
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12)
    dT = np.gradient(T, axis=0) / ds[:, None]
    return np.linalg.norm(dT, axis=1)


def path_metrics(domain, g, scan_meta: Optional[Dict] = None) -> Dict:
    r = domain.route
    # route section actually inside the domain (between the two end cuts)
    cs = next(c for c in domain.cuts if c.key == "start")
    ce = next(c for c in domain.cuts if c.key == "end")
    i0 = int(np.argmin(np.linalg.norm(r.pts - cs.origin, axis=1)))
    i1 = int(np.argmin(np.linalg.norm(r.pts - ce.origin, axis=1)))
    sl = slice(min(i0, i1), max(i0, i1) + 1)
    P, s = r.pts[sl], r.s[sl] - r.s[sl][0]
    D = 2 * r.radius[sl]
    DM = 2 * (r.radius_mis[sl] if r.radius_mis is not None else r.radius[sl])
    cov = r.wall_coverage[sl] if r.wall_coverage is not None else np.ones(len(P))
    own = r.point_edge[sl] if r.point_edge is not None else np.full(len(P), -1)
    outside = r.outside[sl] if r.outside is not None else np.zeros(len(P), bool)
    valid = ~outside                         # centreline inside the surface: radius really measured here
    if valid.sum() < 1:
        valid = np.ones(len(P), bool)
    from .findings import _radius_outside

    cov_ok = cov >= 0.9
    typical = float(np.median(D[cov_ok & valid])) if (cov_ok & valid).any() else float(np.median(D))
    # away from branch openings (low wall coverage) - except stretches much wider than the vessel, e.g. an aneurysm
    # sac, whose irregular wall lowers the coverage but which must show up in the largest diameter
    plain = cov_ok | (D > 1.3 * typical)
    route_eids = {eid for eid, _ in r.edges}
    for nid in r.node_ids:                   # and away from branch points (cross-section flares there)
        nd = g.nodes.get(nid)
        if nd is None:
            continue
        k = int(np.argmin(np.linalg.norm(P - nd.pos, axis=1)))
        rb = max([_radius_outside(g, g.edges[e], nid) for e in g.incident(nid) if e not in route_eids] or [0.0])
        if rb > 0:   # side vessels that never leave a wide lumen (strands inside a sac) do not flare anything
            plain &= np.abs(s - s[k]) > (rb + 0.5)
    plain &= valid
    if plain.sum() < 3:
        plain = (cov >= 0.9) & valid
    if plain.sum() < 3:
        plain = valid.copy()
    j = np.flatnonzero(plain)
    kmin_plain = j[np.argmin(D[plain])]
    kmax = j[np.argmax(D[plain])]
    # the SMALLEST values are taken over the whole path (branch points included): a narrowing right next to a
    # branch is real.  Only the largest / mean values leave out branch openings, where the cross-section flares.
    jv = np.flatnonzero(valid)
    kmin = jv[np.argmin(D[valid])]
    kmm = jv[np.argmin(DM[valid])]
    kappa = _curvature(P, s)
    chord = float(np.linalg.norm(P[-1] - P[0]))
    length = float(s[-1]) if len(s) else 0.0
    vox = (scan_meta or {}).get("spacing_mm")
    u_e = [g.edges[eid].radius_uncertainty_mm for eid in own
           if eid >= 0 and eid in g.edges and g.edges[eid].radius_uncertainty_mm is not None]
    unc = max(u_e) if u_e else (0.5 * max(vox) if vox else None)
    unc_note = ("largest of the path's segments, from how many voxels each spans across it and whether the blur "
                "correction was applied (see 'resolution')" if u_e else
                "about half a voxel on the radius; test tubes showed -0.02 to -0.12 mm on the radius")
    names = []
    for eid in own:
        if eid >= 0:
            e = g.edges[int(eid)]
            item = {"name": e.name, "source": e.name_source, "reason": e.name_reason, "system": e.system}
            if not names or names[-1]["name"] != item["name"]:
                names.append(item)
    m = {
        "path_length_mm": round(length, 3),
        "straight_distance_mm": round(chord, 3),
        "tortuosity": round(length / chord, 4) if chord > 0 else None,
        "diameter_equivalent_mm": {
            "min": round(float(D[kmin]), 3), "min_at_mm_from_start": round(float(s[kmin]), 2),
            "min_at_lps_mm": P[kmin].round(2).tolist(),
            "min_away_from_branch_points": round(float(D[kmin_plain]), 3),
            "min_away_from_branch_points_at_mm": round(float(s[kmin_plain]), 2),
            "max": round(float(D[kmax]), 3), "max_at_mm_from_start": round(float(s[kmax]), 2),
            "mean": round(float(D[plain].mean()), 3), "median": round(float(np.median(D[plain])), 3),
            "at_start": round(float(D[0]), 3), "at_end": round(float(D[-1]), 3),
            "branch_zones_excluded_points": int((~plain).sum()),
            "how": ("area-equivalent diameter of the cross-section from the 3D surface. 'min' is the smallest value "
                    "over the WHOLE path (branch points included); max / mean / median leave out branch-opening "
                    "zones, where the cross-section flares"),
        },
        "diameter_inscribed_mm": {
            "min": round(float(DM[kmm]), 3), "min_at_mm_from_start": round(float(s[kmm]), 2),
            "how": "largest sphere that fits inside the lumen (always <= the equivalent diameter); whole path",
        },
        "centreline_points_outside_surface": {
            "points": int(outside.sum()), "of": int(len(P)),
            "note": "radius unknown there (taken from neighbours) and left out of min/max",
        },
        "curvature_1_per_mm": {"mean": round(float(kappa.mean()), 5), "max": round(float(kappa.max()), 5),
                               "smallest_bend_radius_mm": round(float(1 / max(kappa.max(), 1e-9)), 2)},
        "branch_points_on_path": len(r.node_ids),
        "side_branches": len([b for b in domain.side_branches if not b.get("inside_parent")]),
        "vessels_along_path": names,
        "measurement_uncertainty": {
            "radius_mm_approx": None if unc is None else round(unc, 3),
            "note": unc_note,
        },
        "profile": {"s_mm": s.round(3).tolist(), "diameter_equivalent_mm": D.round(3).tolist(),
                    "diameter_inscribed_mm": DM.round(3).tolist(), "wall_coverage": np.round(cov, 3).tolist(),
                    "edge_id": [int(x) for x in own]},
    }
    return m


def _write_stl(pd, path, ascii=False, scale=1.0, solid_name=None):
    import vtk

    src = pd
    if scale != 1.0:
        tf = vtk.vtkTransform()
        tf.Scale(scale, scale, scale)
        f = vtk.vtkTransformPolyDataFilter()
        f.SetInputData(pd)
        f.SetTransform(tf)
        f.Update()
        src = f.GetOutput()
    if not ascii:
        w = vtk.vtkSTLWriter()
        w.SetFileName(path)
        w.SetInputData(src)
        w.SetFileTypeToBinary()
        w.Write()
        return
    from vtk.util import numpy_support as ns

    V = ns.vtk_to_numpy(src.GetPoints().GetData())
    F = ns.vtk_to_numpy(src.GetPolys().GetData()).reshape(-1, 4)[:, 1:]
    with open(path, "a", encoding="ascii") as fh:
        fh.write(f"solid {solid_name}\n")
        for a, b, c in F:
            n = np.cross(V[b] - V[a], V[c] - V[a])
            nn = np.linalg.norm(n)
            n = n / nn if nn > 0 else n
            fh.write(f"  facet normal {n[0]:.6e} {n[1]:.6e} {n[2]:.6e}\n    outer loop\n")
            for v in (a, b, c):
                fh.write(f"      vertex {V[v][0]:.9e} {V[v][1]:.9e} {V[v][2]:.9e}\n")
            fh.write("    endloop\n  endfacet\n")
        fh.write(f"endsolid {solid_name}\n")


def _patch_polydata(pd, pid):
    import vtk

    th = vtk.vtkThreshold()
    th.SetInputData(pd)
    th.SetInputArrayToProcess(0, 0, 0, vtk.vtkDataObject.FIELD_ASSOCIATION_CELLS, "PatchId")
    th.SetLowerThreshold(pid - 0.5)
    th.SetUpperThreshold(pid + 0.5)
    th.SetThresholdFunction(vtk.vtkThreshold.THRESHOLD_BETWEEN)
    th.Update()
    gf = vtk.vtkGeometryFilter()
    gf.SetInputData(th.GetOutput())
    gf.Update()
    out = vtk.vtkPolyData()
    out.DeepCopy(gf.GetOutput())
    return out


def export_domain(domain, g, out_dir: str, name: str, scan_meta: Optional[Dict] = None,
                  extra: Optional[Dict] = None) -> Dict:
    import vtk

    os.makedirs(out_dir, exist_ok=True)
    opening_flow(domain, g)
    metrics = path_metrics(domain, g, scan_meta)
    base = os.path.join(out_dir, _safe(name))
    files = []
    pd = domain.surface
    # one STL per boundary, mm and m
    for p in domain.patches:
        sub = _patch_polydata(pd, p["id"])
        for unit, sc in (("mm", 1.0), ("m", 1e-3)):
            fn = f"{base}_{p['cfd_name']}_{unit}.stl"
            _write_stl(sub, fn, ascii=False, scale=sc)
            files.append(fn)
    # one multi-solid ASCII STL (OpenFOAM snappyHexMesh style)
    for unit, sc in (("mm", 1.0), ("m", 1e-3)):
        fn = f"{base}_patches_{unit}.stl"
        if os.path.exists(fn):
            os.remove(fn)
        for p in domain.patches:
            _write_stl(_patch_polydata(pd, p["id"]), fn, ascii=True, scale=sc, solid_name=p["cfd_name"])
        files.append(fn)
    w = vtk.vtkXMLPolyDataWriter()
    w.SetFileName(base + "_domain.vtp")
    w.SetInputData(pd)
    w.Write()
    files.append(base + "_domain.vtp")
    # centreline
    prof = metrics["profile"]
    cs = next(c for c in domain.cuts if c.key == "start")
    ce = next(c for c in domain.cuts if c.key == "end")
    r = domain.route
    i0 = int(np.argmin(np.linalg.norm(r.pts - cs.origin, axis=1)))
    i1 = int(np.argmin(np.linalg.norm(r.pts - ce.origin, axis=1)))
    P = r.pts[min(i0, i1):max(i0, i1) + 1]
    with open(base + "_centerline.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["s_mm", "x_lps_mm", "y_lps_mm", "z_lps_mm", "diameter_equivalent_mm", "diameter_inscribed_mm",
                     "wall_coverage", "segment_id", "vessel_name", "name_source"])
        for k in range(len(P)):
            eid = prof["edge_id"][k]
            e = g.edges.get(eid)
            wr.writerow([prof["s_mm"][k], *np.round(P[k], 4), prof["diameter_equivalent_mm"][k],
                         prof["diameter_inscribed_mm"][k], prof["wall_coverage"][k], eid,
                         e.name if e else "", e.name_source if e else ""])
    files.append(base + "_centerline.csv")
    cl = vtk.vtkPolyData()
    pts = vtk.vtkPoints()
    pts.SetDataTypeToDouble()
    for p in P:
        pts.InsertNextPoint(*p)
    line = vtk.vtkPolyLine()
    line.GetPointIds().SetNumberOfIds(len(P))
    for k in range(len(P)):
        line.GetPointIds().SetId(k, k)
    ca = vtk.vtkCellArray()
    ca.InsertNextCell(line)
    cl.SetPoints(pts)
    cl.SetLines(ca)
    from vtk.util import numpy_support as ns

    for key, arrname in (("diameter_equivalent_mm", "DiameterEquivalent"), ("diameter_inscribed_mm", "DiameterInscribed")):
        a = ns.numpy_to_vtk(np.asarray(prof[key], float), deep=True)
        a.SetName(arrname)
        cl.GetPointData().AddArray(a)
    w = vtk.vtkXMLPolyDataWriter()
    w.SetFileName(base + "_centerline.vtp")
    w.SetInputData(cl)
    w.Write()
    files.append(base + "_centerline.vtp")

    # mass balance over open boundaries
    ins = sum((p.get("flow_fraction_of_inflow") or 0) for p in domain.patches if p.get("role") == "inlet")
    outs = sum((p.get("flow_fraction_of_inflow") or 0) for p in domain.patches if p.get("role") == "outlet")
    capped = sum((p.get("flow_fraction_of_inflow") or 0) for p in domain.patches
                 if p.get("role") == "wall" and p["id"] and p.get("blood_flow") != "unknown")
    info = {
        "program": f"VesselPath {__version__}", "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "real_data_only": "geometry comes only from the scan; nothing synthetic was added (no extension tubes)",
        "units": {"stl_mm": "millimetres", "stl_m": "metres (same geometry x 0.001)", "coordinates": "DICOM patient (LPS)"},
        "scan": scan_meta or {},
        "path": {k: v for k, v in metrics.items() if k != "profile"},
        "boundaries": [{k: v for k, v in p.items() if k not in ("cut",)} for p in domain.patches],
        "side_branches": domain.side_branches,
        "flow_balance_estimate": {
            "inflow_fraction": round(ins, 5), "outflow_fraction": round(outs, 5),
            "flow_of_capped_stubs_fraction": round(capped, 5),
            "note": ("Fractions are shares of the inflow of the whole scanned vessel tree (estimates). Capped stubs "
                     "carry no flow in the CFD model, so their real share stays in the main vessel."),
        },
        "quality_checks": domain.checks,
        "warnings": domain.warnings,
        "profile_file": os.path.basename(base + "_centerline.csv"),
        "files": [os.path.basename(f) for f in files] + [os.path.basename(base + "_info.json"),
                                                         os.path.basename(base + "_summary.txt")],
    }
    if extra:
        info.update(extra)
    for k in ("blur_correction", "resolution"):      # how the walls were measured (also for dataset samples)
        if info.get(k) is None and g.meta.get(k) is not None:
            info[k] = g.meta[k]
    with open(base + "_info.json", "w", encoding="utf-8") as fh:
        json.dump(info, fh, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    with open(base + "_summary.txt", "w", encoding="utf-8") as fh:
        fh.write(summary_text(info))
    files += [base + "_info.json", base + "_summary.txt"]
    return {"files": files, "info": info}


def summary_text(info: Dict) -> str:
    p = info["path"]
    d = p["diameter_equivalent_mm"]
    L = [f"VesselPath CFD domain - {info['created']}", "=" * 60,
         f"Path length along the centreline: {p['path_length_mm']:.1f} mm (straight distance {p['straight_distance_mm']:.1f} mm, tortuosity {p['tortuosity']})",
         f"Smallest diameter: {d['min']:.2f} mm at {d['min_at_mm_from_start']:.1f} mm from the start (whole path)",
         f"Smallest diameter away from branch points: {d.get('min_away_from_branch_points', d['min']):.2f} mm",
         f"Largest diameter:  {d['max']:.2f} mm at {d['max_at_mm_from_start']:.1f} mm from the start",
         f"Mean diameter: {d['mean']:.2f} mm   (start {d['at_start']:.2f} mm, end {d['at_end']:.2f} mm)",
         f"Smallest inscribed-sphere diameter: {p['diameter_inscribed_mm']['min']:.2f} mm",
         f"Sharpest bend radius: {p['curvature_1_per_mm']['smallest_bend_radius_mm']:.1f} mm",
         f"Branch points on the path: {p['branch_points_on_path']}, side branches cut: {p['side_branches']}", "",
         "Vessels along the path (name - source):"]
    for v in p["vessels_along_path"]:
        L.append(f"  {v['name']}  [{v['source']}]  {v['reason']}")
    L += ["", "Boundaries (CFD name, role, diameter, blood flow):"]
    for b in info["boundaries"]:
        if b["id"] == 0:
            continue
        unc = b.get("radius_uncertainty_mm")
        rng_ = b.get("flow_fraction_range_5_95")
        L.append(f"  {b['cfd_name']:14s} {b['role']:8s} d_eq {b['diameter_equivalent_mm']:.2f} mm"
                 + (f" (+/-{2 * unc:.2f})" if unc is not None else "") + f"  area {b['area_mm2']:.2f} mm2  "
                 f"flow {b.get('blood_flow', '?')}  share {b.get('flow_fraction_of_inflow')}"
                 + (f" (range {rng_[0]:.4f}-{rng_[1]:.4f})" if rng_ else "")
                 + ("" if b.get("vessel_resolved", True) else "  [under 3 voxels across: size less certain]")
                 + f"  vessel: {b.get('vessel_name', '')}")
    L += ["", "Side branches:"]
    for s in info["side_branches"]:
        L.append(f"  {s['name']}: stub {s.get('stub_actual_mm')} mm (asked {s['stub_requested_mm']}), "
                 f"d at cut {s.get('diameter_at_cut_mm')} mm, angle {s['angle_to_path_deg']} deg, end: {s['boundary']}"
                 + (f"  NOTE: {'; '.join(s['notes'])}" if s["notes"] else ""))
    q = info["quality_checks"]
    L += ["", f"Quality: watertight={q.get('watertight')}  one piece={q.get('pieces') == 1}  "
              f"normals outward={q.get('normals_outward')}  self-intersections={q.get('self_intersecting_pairs')}  "
              f"volume={q.get('volume_mm3')} mm3"]
    if info.get("abnormal_findings_checked"):
        on = info.get("abnormal_findings_on_this_path") or []
        L += ["", f"Abnormal-looking places on this path: {len(on) or 'none found'}"]
        for f in on:
            L.append(f"  - {f['title']}  [{f['confidence']} confidence]  at LPS {f['where_lps']}")
            L.append(f"      rule: {f['rule'][:220]}")
            if f.get("sources"):
                L.append("      source: " + "; ".join((s["url"] or s["what"][:60]) for s in f["sources"]))
        L.append("  (measurements of the reconstructed lumen, not a diagnosis - check them in the scan)")
    else:
        L += ["", "Abnormal-looking places: not checked (run 'Look for abnormal places' first)"]
    if info["warnings"]:
        L += ["", "Warnings:"] + [f"  - {w}" for w in info["warnings"]]
    bc = info.get("blur_correction") or {}
    if bc.get("applied"):
        bl = bc.get("blur", {})
        L += ["", f"Scanner blur measured in this scan: {bl.get('sigma_inplane_mm')} mm in-plane, "
                  f"{bl.get('sigma_slice_mm')} mm across slices; walls moved back out by median "
                  f"{(bc.get('wall_moved_outward_mm') or {}).get('median')} mm (max {(bc.get('wall_moved_outward_mm') or {}).get('max')} mm)."]
    elif bc:
        L += ["", f"Blur correction not applied: {bc.get('reason', '')}"]
    L += ["", "Flow directions and shares are ESTIMATES from anatomy (a CTA/MRA does not measure flow).",
          "Geometry is real scan data only - nothing synthetic was added."]
    return "\n".join(L) + "\n"
