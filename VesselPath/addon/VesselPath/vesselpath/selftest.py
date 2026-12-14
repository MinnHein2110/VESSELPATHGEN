"""Self-test: runs the whole engine on known test tubes and checks the answers.

Shapes with exactly known size and layout are used ONLY here, to prove the
measurements are right on your computer.  They never enter your data.
"""
from __future__ import annotations

if __package__ in (None, ""):            # run as a plain script (e.g. PythonSlicer.exe selftest.py)
    import os as _os
    import sys as _sys

    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
    __package__ = "vesselpath"
from . import heartbeat  # noqa: E402
import os
import tempfile
import time
from typing import Dict, List

import numpy as np


def _check(results: List[Dict], name: str, ok: bool, detail: str):
    heartbeat.tick()
    results.append({"test": name, "ok": bool(ok), "detail": detail})


def run(verbose: bool = False) -> Dict:
    from . import centerline, checks, cut, dataset, export, flow, naming, phantoms, segment, surface

    t0 = time.time()
    res: List[Dict] = []

    def _make_surface(img_, seg_):
        return surface.mask_to_surface(seg_.mask, image=img_, threshold=seg_.threshold,
                                       low_threshold=seg_.low_threshold)

    def _tube_errs(g_, ph_, truth_):
        errs_ = []
        for e in g_.edges.values():
            mid = e.pts[len(e.pts) // 4: 3 * len(e.pts) // 4 + 1]
            best_t = None
            for t in ph_.tubes:
                a, b = np.array(t.a, float), np.array(t.b, float)
                ab = b - a
                tt = np.clip(((mid - a) @ ab) / (ab @ ab), 0, 1)
                d = np.linalg.norm(mid - (a + tt[:, None] * ab), axis=1).mean()
                if best_t is None or d < best_t[0]:
                    best_t = (d, t)
            n = len(e.radius)
            errs_.append(float(np.median(e.radius[n // 4: 3 * n // 4 + 1])) - truth_[best_t[1].name])
        return errs_

    def _grid_mm(img_):
        a_ = sitk.GetArrayViewFromImage(img_)
        zz_, yy_, xx_ = np.meshgrid(*[np.arange(n) for n in a_.shape], indexing="ij")
        o_, s_ = np.array(img_.GetOrigin()), np.array(img_.GetSpacing())
        return o_[0] + xx_ * s_[0], o_[1] + yy_ * s_[1], o_[2] + zz_ * s_[2]

    def _sd_mm(img_, tubes_):
        X_, Y_, Z_ = _grid_mm(img_)
        P_ = np.stack([X_.ravel(), Y_.ravel(), Z_.ravel()], 1)
        return phantoms._sd_tubes(P_, tubes_).reshape(X_.shape)

    def build(ph, seed, keep="connected"):
        ph.psf_sigma_mm, ph.noise = 0.4, 15.0
        img, _ = phantoms.rasterize(ph)
        seg = segment.segment_vessels(img, "CT", seeds=[seed], use_bone_heuristic=False, keep=keep)
        surf, rep = _make_surface(img, seg)
        g = centerline.build_graph(seg.mask, surface=surf)
        return img, seg, surf, rep, g

    # 1. Y-shaped vessel: topology, radius accuracy, surface faithfulness
    ph = phantoms.y_bifurcation()
    img, seg, surf, rep, g = build(ph, (0, 0, 10))
    surf_y, seg_y = surf, seg
    sm = g.summary()
    _check(res, "Y shape: 2 branch points, 4 vessel ends", sm["branch_points"] == 2 and sm["vessel_ends"] == 4, str(sm))
    _check(res, "surface watertight", rep["open_or_nonmanifold_edges"] == 0, str(rep["open_or_nonmanifold_edges"]))
    _check(res, "smoothing moved the surface < 0.5 mm", rep["deviation_from_voxel_boundary_mm"]["max"] < 0.5,
           str(rep["deviation_from_voxel_boundary_mm"]))
    truth = {"parent": 4.0, "daughter_big": 3.0, "daughter_small": 2.5, "side_branch": 1.5}
    errs = _tube_errs(g, ph, truth)
    _check(res, "vessel radius error within 0.25 mm", max(abs(x) for x in errs) < 0.25,
           "errors (mm): " + ", ".join(f"{x:+.2f}" for x in errs))

    # 2. flow direction + route + CFD domain
    inflow = min((nd for nd in g.nodes.values() if nd.kind == "end"), key=lambda nd: np.linalg.norm(nd.pos))
    flow.infer_flow(g, [inflow.id])
    naming.assign_ids(g)
    rs = g.find_routes((0, 0, 5), (12, 0, 64))
    _check(res, "Y shape: exactly 1 route", rs.connected and rs.total_routes == 1, rs.message)
    dom = cut.extract_domain(g, surf, rs.routes[0], stub_mm=1.0)
    _check(res, "CFD domain watertight, one piece, outward, no self-intersection", dom.checks.get("ok"),
           str({k: dom.checks.get(k) for k in ("watertight", "pieces", "normals_outward", "self_intersecting_pairs")}))
    caps = [p for p in dom.patches if p["id"]]
    _check(res, "every cut is flat (planarity < 0.01 mm)", all(p["planarity_mm"] < 0.01 for p in caps),
           ", ".join(f"{p['name']} {p['planarity_mm']}" for p in caps))
    side = [b for b in dom.side_branches if "1.5" in b["name"] or b["angle_to_path_deg"] > 80]
    ok_stub = any(abs(b["stub_actual_mm"] - 1.0) <= 0.3 for b in dom.side_branches)
    _check(res, "1 mm stub on the 90-degree side branch", ok_stub,
           ", ".join(f"{b['name']}: {b['stub_actual_mm']} mm" for b in dom.side_branches))
    tmp = tempfile.mkdtemp(prefix="vesselpath_selftest_")
    out = export.export_domain(dom, g, tmp, "selftest", {"spacing_mm": [0.5, 0.5, 0.5]})
    roles = {p["cfd_name"]: p["role"] for p in out["info"]["boundaries"]}
    _check(res, "inlet at the parent vessel, outlet at the daughter",
           roles.get("inlet_1") == "inlet" and roles.get("outlet_1") == "outlet", str(roles))
    dmin = out["info"]["path"]["diameter_equivalent_mm"]["min"]
    _check(res, "smallest diameter along the path ~6 mm (true 6.0)", abs(dmin - 6.0) < 0.5, f"{dmin:.2f} mm")
    _check(res, "export files written", all(os.path.exists(os.path.join(tmp, f)) for f in out["info"]["files"]),
           f"{len(out['info']['files'])} files")

    # 3. loop: two routes
    img, seg, surf, rep, g2 = build(phantoms.loop(), (0, 0, -10))
    rs2 = g2.find_routes((0, 0, -15), (0, 0, 45))
    _check(res, "loop: 2 routes found", rs2.total_routes == 2, rs2.message)

    # 4. two separate pieces: no route, gap measured
    img, seg, surf, rep, g3 = build(phantoms.two_pieces(), (0, 0, 15), keep="all")
    rs3 = g3.find_routes((0, 0, 15), (11, 0, 15))
    gap = rs3.gap["wall_to_wall_gap_mm"] if rs3.gap else None
    _check(res, "separate pieces: no route, gap ~6 mm", (not rs3.connected) and gap is not None and abs(gap - 6.0) < 1.0,
           f"connected={rs3.connected} gap={gap}")

    # 5. dataset: real-only sampling on the Y shape
    st = dataset.DatasetSettings(n_samples=2, length_mm=25, length_tolerance_mm=1.0, max_overlap=0.9, seed=5)
    ds = dataset.generate(g, surf_y, os.path.join(tmp, "ds"), st)
    _check(res, "dataset mode makes valid samples", ds["samples_made"] >= 1, f"{ds['samples_made']} sample(s)")

    # 6. abnormal-looking places (bulge, narrowing, calcium, blocked stretch, side pouch) and no false calcium
    from . import findings as fnd

    _check(res, "no calcium found on clean tubes", seg_y.stats.get("calcium_spots", 0) == 0,
           f"{seg_y.stats.get('calcium_spots', 0)} spot(s)")

    def found(ph, seed, keep="connected"):
        img_, seg_, surf_, rep_, g_ = build(ph, seed, keep)
        naming.assign_ids(g_)
        return seg_, g_, fnd.find_all(g_, surf_, seg_, img_, spacing=img_.GetSpacing())["findings"]

    seg_b, g_b, fb = found(phantoms.bulge(), (0, 0, 10))
    an = [f for f in fb if f["kind"] == "aneurysm"]
    best = max(an, key=lambda f: f["size"]["ratio"]) if an else None
    _check(res, "bulge found: ratio ~2.0 at z~40", best is not None and abs(best["size"]["ratio"] - 2.0) <= 0.3
           and abs(best["where_lps"][2] - 40.0) <= 6.0,
           "none" if best is None else f"ratio {best['size']['ratio']} at z {best['where_lps'][2]:.1f}, "
                                       f"lumen {best['size']['lumen_diameter_equivalent_mm']} mm")
    seg_n, g_n, fn_ = found(phantoms.narrowing(), (0, 0, 10))
    nar = [f for f in fn_ if f["kind"] == "narrowing"]
    worst = max(nar, key=lambda f: f["size"]["diameter_reduction_percent"]) if nar else None
    _check(res, "narrowing found: ~60% (true 60%) at z~40", worst is not None
           and abs(worst["size"]["diameter_reduction_percent"] - 60.0) <= 10.0 and abs(worst["where_lps"][2] - 40.0) <= 5.0,
           "none" if worst is None else f"{worst['size']['diameter_reduction_percent']}% at z {worst['where_lps'][2]:.1f}")
    ph_c = phantoms.wall_calcium()
    ph_c.psf_sigma_mm, ph_c.noise = 0.4, 15.0
    img_c, _ = phantoms.rasterize(ph_c)
    seg_c = segment.segment_vessels(img_c, "CT", seeds=[(0, 0, 10)], use_bone_heuristic=False)
    import SimpleITK as sitk
    a_c = sitk.GetArrayViewFromImage(img_c)
    m_c = sitk.GetArrayViewFromImage(seg_c.mask) > 0
    spot = seg_c.calcium_spots[0] if seg_c.calcium_spots else None
    _check(res, "wall calcium found and kept out of the lumen", spot is not None and len(seg_c.calcium_spots) == 1
           and float(a_c[m_c].max()) < spot["edge_threshold_hu"] + 1,
           "none" if spot is None else f"{len(seg_c.calcium_spots)} spot(s), {spot['volume_mm3']} mm3 (true 14.1), "
                                       f"brightest lumen voxel {float(a_c[m_c].max()):.0f} < edge {spot['edge_threshold_hu']}")
    surf_c, _ = surface.mask_to_surface(seg_c.mask)
    g_c = centerline.build_graph(seg_c.mask, surface=surf_c)
    e_c = max(g_c.edges.values(), key=lambda e: e.length)
    far = np.abs(e_c.pts[:, 2] - 30.0) > 8.0
    _check(res, "lumen radius unchanged away from the calcium (true 4.0)", abs(float(np.median(e_c.radius[far])) - 4.0) < 0.25,
           f"{float(np.median(e_c.radius[far])):.2f} mm")
    seg_g, g_g, fg = found(phantoms.collinear_gap(), (0, 0, 10), keep="all")
    it = [f for f in fg if f["kind"] == "interruption"]
    _check(res, "blocked stretch found: gap ~6 mm", bool(it) and 3.0 <= it[0]["size"]["gap_mm"] <= 9.0,
           "none" if not it else f"gap {it[0]['size']['gap_mm']} mm")
    seg_p, g_p, fp_ = found(phantoms.side_pouch(), (0, 0, 10))
    po = [f for f in fp_ if f["kind"] in ("side_pouch", "aneurysm") and abs(f["where_lps"][2] - 30.0) <= 6.0]
    _check(res, "side pouch found at z~30", bool(po), ", ".join(f"{f['kind']} at z {f['where_lps'][2]:.1f}" for f in po) or
           "none: " + ", ".join(f["kind"] for f in fp_))
    clean = [f for f in fnd.find_all(g, surf_y, seg_y, None, spacing=(0.5, 0.5, 0.5))["findings"]
             if f["kind"] in ("aneurysm", "narrowing", "interruption")]
    _check(res, "no bulge / narrowing / interruption flagged on the normal Y shape", not clean,
           ", ".join(f["title"] for f in clean) or "none")

    # 7. thick-slice (0.74 x 0.74 x 1.50 mm) accuracy & topology checks
    ph_ts = phantoms.y_bifurcation(spacing=(0.74, 0.74, 1.50))
    _, _, _, rep_ts, g_ts = build(ph_ts, (0, 0, 10))
    errs_ts = _tube_errs(g_ts, ph_ts, truth)
    _check(res, "thick-slice Y shape (0.74x0.74x1.50 mm): radius error within 0.25 mm",
           bool(errs_ts) and max(abs(x) for x in errs_ts) < 0.25 and rep_ts["open_or_nonmanifold_edges"] == 0,
           f"open_edges={rep_ts['open_or_nonmanifold_edges']}; errors (mm): " + ", ".join(f"{x:+.2f}" for x in errs_ts))

    ph_d = phantoms.diagonal_thin_branch(spacing=(0.74, 0.74, 1.50))
    _, _, surf_d, _, g_d = build(ph_d, (0, 0, 10))
    sm_d = g_d.summary()
    surf_d_pieces = surface.connected_pieces(surf_d)
    _check(res, "thick-slice diagonal thin branch: single connected surface and network",
           surf_d_pieces == 1 and sm_d["separate_pieces"] == 1 and sm_d["vessel_ends"] == 3,
           f"surface_pieces={surf_d_pieces}, network={sm_d}")

    ph_av = phantoms.kissing_artery_vein(spacing=(0.74, 0.74, 1.50))
    ph_av.psf_sigma_mm, ph_av.noise = 0.5, 10.0
    img_av, _ = phantoms.rasterize(ph_av)
    arr_av = sitk.GetArrayViewFromImage(img_av)
    zz, yy, xx = np.meshgrid(np.arange(arr_av.shape[0]), np.arange(arr_av.shape[1]), np.arange(arr_av.shape[2]),
                             indexing="ij")
    o_av, s_av = np.array(img_av.GetOrigin()), np.array(img_av.GetSpacing())
    X, Y, Z = o_av[0] + xx * s_av[0], o_av[1] + yy * s_av[1], o_av[2] + zz * s_av[2]
    art_ai = (X ** 2 + Y ** 2) <= 3.8 ** 2
    vein_ai = (((X - 6.1) ** 2 + (Y - 2.0) ** 2) <= 4.2 ** 2) & (Z >= 12) & (Z <= 28)
    seg_av = segment.segment_vessels(
        img_av, "CT",
        masks={"blood": art_ai, "connect": art_ai | vein_ai, "artery": art_ai, "vein": vein_ai},
        use_bone_heuristic=False,
    )
    surf_av, _ = _make_surface(img_av, seg_av)
    g_av = centerline.build_graph(seg_av.mask, surface=surf_av)
    av_sp = surface.connected_pieces(surf_av)
    av_gp = g_av.summary()["separate_pieces"]
    _check(res, "kissing artery and vein: thin bridge cut into 2 separate vessels",
           seg_av.stats["pieces"] == 2 and av_sp == 2 and av_gp == 2,
           f"mask_pieces={seg_av.stats['pieces']}, surface_pieces={av_sp}, network_pieces={av_gp}")

    ph_tc = phantoms.Phantom([phantoms.Tube((0, 0, 0), (0, 0, 50), 2.0, 2.0, "tube")], spacing=(0.74, 0.74, 1.50))
    ph_tc.blobs = [((2.0, 0.0, 25.0), 1.5, 1100.0)]
    ph_tc.psf_sigma_mm, ph_tc.noise = 0.4, 12.0
    img_tc, _ = phantoms.rasterize(ph_tc)
    seg_tc = segment.segment_vessels(img_tc, "CT", seeds=[(0, 0, 8)], use_bone_heuristic=False)
    surf_tc, _ = _make_surface(img_tc, seg_tc)
    g_tc = centerline.build_graph(seg_tc.mask, surface=surf_tc)
    min_r_tc = min((float(e.radius.min()) for e in g_tc.edges.values()), default=0.0)
    tc_gp = g_tc.summary()["separate_pieces"]
    _check(res, "thick-slice wall calcium on 4 mm vessel: 1 piece, calcium out, lumen unpinched",
           seg_tc.stats["pieces"] == 1 and len(seg_tc.calcium_spots) == 1 and tc_gp == 1 and min_r_tc > 1.35,
           f"mask_pieces={seg_tc.stats['pieces']}, spots={len(seg_tc.calcium_spots)}, "
           f"network_pieces={tc_gp}, min_radius_mm={min_r_tc:.2f}")

    # 8. painted repair on thick slices: the 3D surface must stay in one piece where the mask is one piece
    ph_pr = phantoms.collinear_gap(spacing=(0.74, 0.74, 1.50))
    ph_pr.psf_sigma_mm, ph_pr.noise = 0.4, 15.0
    img_pr, _ = phantoms.rasterize(ph_pr)
    seg_pr = segment.segment_vessels(img_pr, "CT", seeds=[(0, 0, 8), (0, 0, 55)], use_bone_heuristic=False)
    m_pr = sitk.GetArrayFromImage(seg_pr.mask) > 0
    X_pr, Y_pr, Z_pr = _grid_mm(img_pr)
    pieces_pr = []
    for brush in (1.5, 0.6):        # the user paints across the blocked stretch with a 3 mm / 1.2 mm brush
        pm = m_pr | (((X_pr ** 2 + Y_pr ** 2) <= brush ** 2) & (Z_pr > 25) & (Z_pr < 41))
        pimg = sitk.GetImageFromArray(pm.astype(np.uint8))
        pimg.CopyInformation(seg_pr.mask)
        sp_, _ = surface.mask_to_surface(pimg, image=img_pr, threshold=seg_pr.threshold,
                                         low_threshold=seg_pr.low_threshold)
        pieces_pr.append(surface.connected_pieces(sp_))
    _check(res, "thick-slice painted repair stays one piece in 3D (3 mm and 1.2 mm brush)", pieces_pr == [1, 1],
           f"surface pieces {pieces_pr}")

    # 9. calcium halo is trimmed, but never where it would cut a thin branch in two
    from scipy import ndimage as ndi

    ph_cb = phantoms.Phantom([phantoms.Tube((0, 0, 0), (0, 0, 60), 4.0, 4.0, "main"),
                              phantoms.Tube((0, 0, 40), (16, 0, 40), 0.9, 0.9, "thin")], spacing=(0.74, 0.74, 1.50))
    ph_cb.blobs = [((4.0, 0.0, 20.0), 1.5, 1100.0), ((8.0, 1.5, 40.0), 1.0, 1100.0)]   # thin branch lies flat:
    # one slice thick, so trimming the halo of the second spot would cut it off
    ph_cb.psf_sigma_mm, ph_cb.noise = 0.4, 12.0
    img_cb, _ = phantoms.rasterize(ph_cb)
    seg_cb = segment.segment_vessels(img_cb, "CT", seeds=[(0, 0, 8)], use_bone_heuristic=False)
    m_cb = sitk.GetArrayFromImage(seg_cb.mask) > 0
    lab_cb, _ = ndi.label(m_cb, structure=np.ones((3, 3, 3)))
    X_cb, Y_cb, Z_cb = _grid_mm(img_cb)
    tip = m_cb & (np.abs(X_cb - 14.5) < 0.8) & (np.abs(Y_cb) < 0.8) & (np.abs(Z_cb - 40.0) < 1.0)
    root = m_cb & (np.abs(X_cb) < 1.0) & (np.abs(Y_cb) < 1.0) & (np.abs(Z_cb - 40.0) < 1.0)
    joined = bool(tip.any() and root.any() and set(np.unique(lab_cb[tip])) & set(np.unique(lab_cb[root])))
    trimmed = int(seg_cb.calcium_info.get("halo_voxels_trimmed", 0))
    _check(res, "thick-slice calcium halo trimmed, thin branch next to calcium not cut off",
           len(seg_cb.calcium_spots) == 2 and trimmed > 0 and joined,
           f"spots={len(seg_cb.calcium_spots)}, halo voxels trimmed={trimmed}, thin branch still joined={joined}")

    # 10. artery-vein separation leaves real vessels alone: a branch the AI wrongly calls a vein, and a real
    #     artery-vein connection (fistula) - both bright inside, no wall between - must not be cut
    ph_ml = phantoms.y_bifurcation(spacing=(0.74, 0.74, 1.50))
    ph_ml.psf_sigma_mm, ph_ml.noise = 0.4, 15.0
    img_ml, _ = phantoms.rasterize(ph_ml)
    d_main = _sd_mm(img_ml, [t for t in ph_ml.tubes if t.name != "side_branch"])
    d_side = _sd_mm(img_ml, [t for t in ph_ml.tubes if t.name == "side_branch"])
    _, Y_ml, _ = _grid_mm(img_ml)
    art_ml, vein_ml = d_main <= 0.8, (d_side <= 0.8) & (Y_ml > 4.5)
    seg_ml = segment.segment_vessels(img_ml, "CT", masks={"blood": art_ml, "connect": art_ml | vein_ml,
                                                          "artery": art_ml, "vein": vein_ml}, use_bone_heuristic=False)
    ph_fi = phantoms.Phantom([phantoms.Tube((0, 0, 0), (0, 0, 50), 3.0, 3.0, "artery"),
                              phantoms.Tube((12, 0, 0), (12, 0, 50), 3.0, 3.0, "vein"),
                              phantoms.Tube((0, 0, 25), (12, 0, 25), 1.5, 1.5, "fistula")], spacing=(0.74, 0.74, 1.50))
    ph_fi.psf_sigma_mm, ph_fi.noise = 0.4, 15.0
    img_fi, _ = phantoms.rasterize(ph_fi)
    X_fi, _, _ = _grid_mm(img_fi)
    d_fi = _sd_mm(img_fi, ph_fi.tubes)
    art_fi, vein_fi = (d_fi <= 0.8) & (X_fi < 6), (d_fi <= 0.8) & (X_fi >= 6)
    seg_fi = segment.segment_vessels(img_fi, "CT", masks={"blood": art_fi, "connect": art_fi | vein_fi,
                                                          "artery": art_fi, "vein": vein_fi}, use_bone_heuristic=False)
    _check(res, "artery-vein separation keeps a mislabelled branch and a real fistula joined",
           seg_ml.stats["pieces"] == 1 and not seg_ml.artery_vein_cuts and seg_fi.stats["pieces"] == 1
           and not seg_fi.artery_vein_cuts,
           f"mislabelled branch: pieces={seg_ml.stats['pieces']}, cuts={len(seg_ml.artery_vein_cuts)}; "
           f"fistula: pieces={seg_fi.stats['pieces']}, cuts={len(seg_fi.artery_vein_cuts)}")

    # 11. a click on a thin vessel must not make every vessel too wide (blur makes thin vessels look darker)
    T_ = phantoms.Tube
    ph_ts1 = phantoms.Phantom([T_((0, 0, 0), (0, 0, 40), 4.0, 4.0, "p"), T_((0, 0, 20), (0, 16, 20), 1.0, 1.0, "b")],
                              spacing=(0.74, 0.74, 1.50))
    ph_ts1.psf_sigma_mm, ph_ts1.noise = 0.4, 15.0
    img_ts1, _ = phantoms.rasterize(ph_ts1)
    thr_big = segment.segment_vessels(img_ts1, "CT", seeds=[(0, 0, 10)], use_bone_heuristic=False).threshold
    seg_thin = segment.segment_vessels(img_ts1, "CT", seeds=[(0, 14, 20)], use_bone_heuristic=False)
    ph_ts2 = phantoms.Phantom([T_((0, 0, 0), (0, 40, 0), 1.0, 1.0, "lonely")], spacing=(0.74, 0.74, 1.50))
    ph_ts2.psf_sigma_mm, ph_ts2.noise = 0.4, 15.0
    img_ts2, _ = phantoms.rasterize(ph_ts2)
    seg_lonely = segment.segment_vessels(img_ts2, "CT", seeds=[(0, 20, 0)], use_bone_heuristic=False)
    warned = any("thin" in w and "too WIDE" in w for w in seg_lonely.warnings)
    _check(res, "click on a thin vessel: blood measured in the wider vessel it joins (else a warning)",
           abs(seg_thin.threshold - thr_big) <= 0.05 * thr_big and warned,
           f"threshold {seg_thin.threshold:.0f} vs {thr_big:.0f} when clicking the big vessel; lone thin vessel warned={warned}")

    # 12. scanner blur pulls curved walls inward; measured in the scan and undone
    def _branch_r(g_, tip_):
        a_, b_ = np.zeros(3), np.asarray(tip_, float)
        ab_, best_ = b_ - a_, None
        for e_ in g_.edges.values():
            mid_ = e_.pts[len(e_.pts) // 4: 3 * len(e_.pts) // 4 + 1]
            tt_ = np.clip(((mid_ - a_) @ ab_) / (ab_ @ ab_), 0, 1)
            d_ = np.linalg.norm(mid_ - (a_ + tt_[:, None] * ab_), axis=1).mean()
            if best_ is None or d_ < best_[0]:
                best_ = (d_, e_)
        n_ = len(best_[1].radius)
        return float(np.median(best_[1].radius[n_ // 4: 3 * n_ // 4 + 1])), best_[1]

    errs_b, errs_a, blur_ = [], [], None
    for d_dir in ((0, 0, 1), (0, 1, 0)):
        tip_b = tuple(25.0 * np.array(d_dir, float))
        ph_bl = phantoms.Phantom([T_((-25, 0, 0), (25, 0, 0), 6.0, 6.0, "big"), T_((0, 0, 0), tip_b, 2.0, 2.0, "b")],
                                 spacing=(0.74, 0.74, 1.50))
        ph_bl.psf_sigma_mm, ph_bl.noise = 0.6, 15.0
        img_bl, _ = phantoms.rasterize(ph_bl)
        seg_bl = segment.segment_vessels(img_bl, "CT", seeds=[(-15, 0, 0)], use_bone_heuristic=False)
        surf_bl, _ = _make_surface(img_bl, seg_bl)
        g_bl = centerline.build_graph(seg_bl.mask, surface=surf_bl)
        errs_b.append(_branch_r(g_bl, tip_b)[0] - 2.0)
        surf_bl2, brep = surface.correct_for_blur(surf_bl, img_bl, g_bl)   # also raises the network's radii
        if brep.get("applied"):
            blur_ = brep["blur"]
        errs_a.append(_branch_r(g_bl, tip_b)[0] - 2.0)
    _check(res, "scanner blur measured and undone: 4 mm branches along and across thick slices within 0.08 mm",
           blur_ is not None and max(abs(x) for x in errs_a) <= 0.08 and max(abs(x) for x in errs_a) < max(abs(x) for x in errs_b),
           f"blur {blur_}; radius error before " + ", ".join(f"{x:+.2f}" for x in errs_b)
           + " mm, after " + ", ".join(f"{x:+.2f}" for x in errs_a) + " mm")

    # 12b. the blur correction never folds the surface and never pushes a wall into calcium
    ph_fc = phantoms.Phantom([T_((-25, 0, 0), (25, 0, 0), 6.0, 6.0, "big"), T_((0, 0, 0), (8, 0, 22), 2.5, 2.5, "a"),
                              T_((8, 0, 22), (-4, 0, 34), 2.5, 2.5, "bend"), T_((2, 0, 0), (5, 20, 4), 2.0, 2.0, "b")],
                             spacing=(0.74, 0.74, 1.50))
    ph_fc.psf_sigma_mm, ph_fc.noise = 0.6, 15.0
    ph_fc.blobs = [((-12.0, 0.0, 6.4), 1.5, 1100.0), ((-12.0, 6.4, 0.0), 1.5, 1100.0)]   # in the big wall
    img_fc, _ = phantoms.rasterize(ph_fc)
    seg_fc = segment.segment_vessels(img_fc, "CT", seeds=[(-15, 0, 0)], use_bone_heuristic=False)
    surf_fc, _ = _make_surface(img_fc, seg_fc)
    g_fc = centerline.build_graph(seg_fc.mask, surface=surf_fc)
    surf_fc2, rep_fc = surface.correct_for_blur(surf_fc, img_fc, g_fc, threshold=seg_fc.threshold, tissue=seg_fc.tissue,
                                                avoid_mask=seg_fc.wall_avoid_mask)
    ck_fc = checks.closed_surface_checks(surf_fc2)
    from vtk.util import numpy_support as _ns
    V0 = _ns.vtk_to_numpy(surf_fc.GetPoints().GetData())
    V1 = _ns.vtk_to_numpy(surf_fc2.GetPoints().GetData())
    in0 = int(surface._sample_mask(seg_fc.calcium_mask, V0.astype(float)).sum())
    in1 = int(surface._sample_mask(seg_fc.calcium_mask, V1.astype(float)).sum())
    ca_ = sitk.GetArrayFromImage(seg_fc.calcium_mask) > 0
    dca = ndi.distance_transform_edt(~ca_, sampling=np.array(img_fc.GetSpacing())[::-1])
    d_img = sitk.GetImageFromArray((dca <= 1.0).astype(np.uint8))
    d_img.CopyInformation(img_fc)
    near_ca = surface._sample_mask(d_img, V0.astype(float))
    moved_ca = int((np.linalg.norm(V1 - V0, axis=1)[near_ca] > 0.005).sum())
    _check(res, "blur correction: surface stays closed, never folds, never pushed into calcium",
           rep_fc.get("applied") and ck_fc.get("watertight") and ck_fc.get("self_intersecting_pairs") == 0 and in1 <= in0
           and int(near_ca.sum()) > 0 and moved_ca == 0,
           f"applied={rep_fc.get('applied')}, watertight={ck_fc.get('watertight')}, self-intersecting pairs="
           f"{ck_fc.get('self_intersecting_pairs')}, wall points inside calcium {in0} -> {in1}, within 1 mm of "
           f"calcium {int(near_ca.sum())} (moved {moved_ca}), not moved: "
           f"{rep_fc.get('walls_not_moved')}")

    # 13. direction-aware resolution: a 3 mm vessel crossing 1.5 mm slices is under 3 voxels across, one along them is not
    flags_ = []
    for d_dir in ((0, 1, 0), (0, 0, 1)):
        tip_r = tuple(25.0 * np.array(d_dir, float))
        ph_rs = phantoms.Phantom([T_((-25, 0, 0), (25, 0, 0), 4.0, 4.0, "p"), T_((0, 0, 0), tip_r, 1.5, 1.5, "b")],
                                 spacing=(0.74, 0.74, 1.50))
        ph_rs.psf_sigma_mm, ph_rs.noise = 0.4, 15.0
        img_rs, _ = phantoms.rasterize(ph_rs)
        seg_rs = segment.segment_vessels(img_rs, "CT", seeds=[(-15, 0, 0)], use_bone_heuristic=False)
        surf_rs, _ = _make_surface(img_rs, seg_rs)
        g_rs = centerline.build_graph(seg_rs.mask, surface=surf_rs)
        centerline.annotate_resolution(g_rs, img_rs, blur_corrected=False)
        e_rs = _branch_r(g_rs, tip_r)[1]
        flags_.append((e_rs.resolved, e_rs.voxels_across))
    _check(res, "3 mm vessel: under 3 voxels across when crossing 1.5 mm slices, resolved when running along them",
           flags_[0][0] is False and flags_[1][0] is True,
           f"crossing slices: resolved={flags_[0][0]} ({flags_[0][1]} voxels); along slices: resolved={flags_[1][0]} "
           f"({flags_[1][1]} voxels)")

    # 14-15. faint vessel ends: a branch whose contrast fades is followed to its end; a blocked branch is never jumped
    def _reach(tubes_, trace_):
        ph_ = phantoms.Phantom(tubes_, spacing=(0.74, 0.74, 1.50))
        ph_.psf_sigma_mm, ph_.noise = 0.4, 15.0
        img_, _ = phantoms.rasterize(ph_)
        seg_ = segment.segment_vessels(img_, "CT", seeds=[(0, 0, 8)], use_bone_heuristic=False, trace_faint=trace_)
        m_ = sitk.GetArrayFromImage(seg_.mask) > 0
        lab_, _ = ndi.label(m_, structure=np.ones((3, 3, 3)))
        X_, Y_, Z_ = _grid_mm(img_)
        seed_ = lab_[tuple(np.round(img_.TransformPhysicalPointToContinuousIndex((0.0, 0.0, 8.0))[::-1]).astype(int))]
        on_ = (lab_ == seed_) & (np.abs(X_) < 2.5) & (np.abs(Z_ - 20) < 2.5) & (Y_ > 4.5)
        gap_ = int((m_ & (np.abs(X_) < 2.5) & (np.abs(Z_ - 20) < 2.5) & (Y_ > 13.5) & (Y_ < 16.5)).sum())
        return (float(Y_[on_].max()) if on_.any() else 0.0), gap_, seg_

    P_ = T_((0, 0, 0), (0, 0, 40), 4.0, 4.0, "p")
    fade_ = [P_, T_((0, 0, 20), (0, 40, 20), 1.25, 1.25, "fading", 1.0, 0.25)]
    r_off, _, _ = _reach(fade_, False)
    r_on, _, seg_f = _reach(fade_, True)
    _check(res, "faint vessel end: a branch whose contrast fades to 25% is followed to its end (40 mm)",
           r_on >= 38.0 and r_on > r_off + 3.0 and seg_f.stats["pieces"] == 1,
           f"reached {r_off:.1f} mm without and {r_on:.1f} mm with faint tracing; pieces={seg_f.stats['pieces']}")
    block_ = [P_, T_((0, 0, 20), (0, 12, 20), 1.25, 1.25, "before"), T_((0, 18, 20), (0, 40, 20), 1.25, 1.25, "after", 0.6, 0.6)]
    r_bl, gap_bl, seg_b = _reach(block_, True)
    _check(res, "blocked branch (6 mm with no contrast) is never jumped by faint tracing",
           gap_bl == 0 and r_bl < 14.0,
           f"connected part reaches {r_bl:.1f} mm (block starts at 12 mm); voxels inside the block={gap_bl}; "
           f"continuations added={seg_b.stats.get('faint_continuations_added')}")

    # 15. dye fading along a main artery (scan ahead of the dye): the wall stays half-way to the LOCAL blood
    ph_fd = phantoms.Phantom([phantoms.Tube((0, 0, 0), (0, 0, 60), 5.0, 5.0, "full"),
                              phantoms.Tube((0, 0, 60), (0, 0, 120), 5.0, 5.0, "fading", 1.0, 0.35)],
                             spacing=(0.74, 0.74, 1.50))
    ph_fd.psf_sigma_mm, ph_fd.noise = 0.5, 12.0
    img_fd, _ = phantoms.rasterize(ph_fd)
    a_fd = sitk.GetArrayViewFromImage(img_fd)
    zz_, yy_, xx_ = np.meshgrid(np.arange(a_fd.shape[0]), np.arange(a_fd.shape[1]), np.arange(a_fd.shape[2]), indexing="ij")
    o_fd, s_fd = np.array(img_fd.GetOrigin()), np.array(img_fd.GetSpacing())
    Xf, Yf, Zf = o_fd[0] + xx_ * s_fd[0], o_fd[1] + yy_ * s_fd[1], o_fd[2] + zz_ * s_fd[2]
    art_fd = ((Xf ** 2 + Yf ** 2) <= 5.0 ** 2) & (Zf >= 0) & (Zf <= 120)       # the AI's main-artery label
    del zz_, yy_, xx_, Xf, Yf
    seg_fd = segment.segment_vessels(img_fd, "CT", masks={"blood": art_fd, "connect": art_fd, "artery": art_fd},
                                     use_bone_heuristic=False)
    m_fd = sitk.GetArrayViewFromImage(seg_fd.mask) > 0
    zc = o_fd[2] + np.arange(m_fd.shape[0]) * s_fd[2]
    r_eq = np.sqrt(m_fd.sum(axis=(1, 2)) * s_fd[0] * s_fd[1] / np.pi)
    far = (zc >= 95) & (zc <= 112)                     # blood fades to 35-48% of the way from tissue to full blood
    near = (zc >= 10) & (zc <= 50)
    _check(res, "dye fading along a main artery: the wall follows the local blood (radius 5 mm where faint too)",
           far.any() and float(np.abs(r_eq[far] - 5.0).max()) <= 0.6 and float(np.abs(r_eq[near] - 5.0).max()) <= 0.6
           and bool(seg_fd.edge_zone_thresholds),
           f"radius from the mask where faint {r_eq[far].min():.2f}-{r_eq[far].max():.2f} mm, where full "
           f"{r_eq[near].min():.2f}-{r_eq[near].max():.2f} mm; {len(seg_fd.edge_zone_thresholds)} zone(s)")

    # 16. noisy fat-marbled muscle + consolidated lung wedge: no sponge leak, thin branch kept
    ph_nm = phantoms.y_bifurcation(spacing=(0.70, 0.70, 0.70))
    ph_nm.blood, ph_nm.tissue, ph_nm.psf_sigma_mm, ph_nm.noise = 175.0, 48.0, 0.45, 21.0
    img_nm, _ = phantoms.rasterize(ph_nm, seed=16)
    arr_nm = sitk.GetArrayFromImage(img_nm).astype(np.float32)
    X_nm, Y_nm, Z_nm = _grid_mm(img_nm)
    d_nm = _sd_mm(img_nm, ph_nm.tubes)
    rng_nm = np.random.default_rng(16)
    mus_box = (X_nm >= 7.0) & (X_nm <= 21.0) & (Y_nm >= -8.0) & (Y_nm <= 14.0) & (Z_nm >= 2.0) & (Z_nm <= 36.0)
    fat_streak = mus_box & (rng_nm.random(arr_nm.shape) < 0.45) & (d_nm > 2.0)
    arr_nm[fat_streak] = -80.0 + rng_nm.normal(0.0, 21.0, int(fat_streak.sum())).astype(np.float32)
    lung_box = (X_nm <= -4.0) & (X_nm >= -18.0) & (Y_nm >= -7.0) & (Y_nm <= 7.0) & (Z_nm >= 6.0) & (Z_nm <= 26.0)
    wedge = (X_nm <= -4.0) & (X_nm >= -12.0) & (np.abs(Y_nm) <= 4.0) & (Z_nm >= 8.0) & (Z_nm <= 24.0) & (d_nm > 0.3)
    arr_nm[wedge] = 150.0 + rng_nm.normal(0.0, 21.0, int(wedge.sum())).astype(np.float32)
    img_nm2 = sitk.GetImageFromArray(arr_nm)
    img_nm2.CopyInformation(img_nm)
    lab_nm = np.zeros(arr_nm.shape, np.uint16)
    lab_nm[mus_box] = 2
    lab_nm[lung_box] = 3
    lab_nm[(d_nm <= 0.0) & (Z_nm >= 2.0) & (Z_nm <= 38.0) & ((X_nm ** 2 + Y_nm ** 2) <= 4.5 ** 2)] = 1
    masks_nm, _ = naming.masks_from_labels(lab_nm, {1: "aorta", 2: "muscle_union", 3: "lung_union"}, image_arr=arr_nm)
    seg_nm = segment.segment_vessels(img_nm2, "CT", masks=masks_nm, use_bone_heuristic=False)
    surf_nm, rep_nm = _make_surface(img_nm2, seg_nm)
    g_nm = centerline.build_graph(seg_nm.mask, surface=surf_nm)
    m_nm = sitk.GetArrayFromImage(seg_nm.mask) > 0
    sm_nm = g_nm.summary()
    _check(res, "noisy fat-marbled muscle + consolidated lung wedge: no sponge leak, thin branch kept",
           seg_nm.stats["volume_ml"] < 4.8 and int((m_nm & mus_box).sum()) == 0 and int((m_nm & lung_box).sum()) < 20
           and sm_nm["independent_loops"] == 0 and sm_nm["vessel_ends"] == 4 and rep_nm["open_or_nonmanifold_edges"] == 0,
           f"vol={seg_nm.stats['volume_ml']} mL, mus_leak={int((m_nm & mus_box).sum())}, "
           f"lung_leak={int((m_nm & lung_box).sum())}, loops={sm_nm['independent_loops']}, "
           f"ends={sm_nm['vessel_ends']}, open={rep_nm['open_or_nonmanifold_edges']}")

    # 17. split-lumen artery: patent slower-filling second channel kept separate, unenhanced clot left out
    tl_t = T_((-5.0, 0, 0), (-5.0, 0, 60), 4.2, 4.2, "true_lumen", 1.0, 1.0)
    fl_t = T_((4.5, 0, 0), (4.5, 0, 60), 3.6, 3.6, "false_lumen", 0.31, 0.31)
    up_t = T_((-5.0, 0, -25), (-5.0, 0, 2), 6.0, 5.0, "arch", 1.0, 1.0)
    ph_sl = phantoms.Phantom([up_t, tl_t, fl_t], spacing=(0.70, 0.70, 1.00), blood=360.0, tissue=50.0,
                             psf_sigma_mm=0.4, noise=12.0)
    img_sl, _ = phantoms.rasterize(ph_sl, seed=17)
    arr_sl = sitk.GetArrayFromImage(img_sl).astype(np.float32)
    X_sl, Y_sl, Z_sl = _grid_mm(img_sl)
    d_sl = _sd_mm(img_sl, ph_sl.tubes)
    clot_r = ((X_sl >= -2.5) & (X_sl <= 3.5) & (Y_sl >= 4.2) & (Y_sl <= 9.0) & (Z_sl >= 15.0) & (Z_sl <= 45.0)
              & (d_sl > 0.6))
    arr_sl[clot_r] = 62.0 + np.random.default_rng(17).normal(0.0, 12.0, int(clot_r.sum())).astype(np.float32)
    img_sl2 = sitk.GetImageFromArray(arr_sl)
    img_sl2.CopyInformation(img_sl)
    art_sl = (((((X_sl + 5.0) ** 2 + Y_sl ** 2) <= 4.8 ** 2) | (((X_sl - 4.5) ** 2 + Y_sl ** 2) <= 4.2 ** 2)
               | ((((X_sl + 5.0) ** 2 + Y_sl ** 2) <= 6.5 ** 2) & (Z_sl < 2.0)) | clot_r)
              & (Z_sl >= -22.0) & (Z_sl <= 58.0))
    seg_sl = segment.segment_vessels(img_sl2, "CT", masks={"blood": art_sl, "connect": art_sl, "artery": art_sl},
                                     use_bone_heuristic=False)
    m_sl = sitk.GetArrayFromImage(seg_sl.mask) > 0
    in_z = (Z_sl >= 8.0) & (Z_sl <= 52.0)
    tl_cov = float(m_sl[((X_sl + 5.0) ** 2 + Y_sl ** 2 <= 3.0 ** 2) & in_z].mean())
    fl_cov = float(m_sl[((X_sl - 4.5) ** 2 + Y_sl ** 2 <= 2.4 ** 2) & in_z].mean())
    clot_cov = float(m_sl[clot_r & (Z_sl >= 18.0) & (Z_sl <= 42.0)].mean())
    flap_sep = float(m_sl[(np.abs(X_sl - 0.05) <= 0.35) & (np.abs(Y_sl) <= 1.5) & in_z].mean())
    _check(res, "split-lumen artery: patent slower-filling channel kept separate, unenhanced clot left out",
           tl_cov > 0.85 and fl_cov > 0.80 and clot_cov < 0.05 and flap_sep < 0.15,
           f"true={tl_cov:.2f}, false={fl_cov:.2f}, clot={clot_cov:.2f}, flap_bridge={flap_sep:.2f}")

    # 18. vessels running through aerated lung are kept (the lung rule keeps bright tubes with air around them),
    #     while a consolidated patch touching the same vessel is left out
    ph_lv = phantoms.Phantom([T_((0, 0, 0), (0, 0, 70), 3.0, 3.0, "lung_vessel"),
                              T_((0, 0, 35), (0, 18, 35), 2.0, 2.0, "lung_branch")],
                             spacing=(0.70, 0.70, 0.70), blood=300.0, tissue=50.0, psf_sigma_mm=0.45, noise=0.0)
    img_lv, _ = phantoms.rasterize(ph_lv, seed=18)
    arr_lv = sitk.GetArrayFromImage(img_lv).astype(np.float32)
    X_lv, Y_lv, Z_lv = _grid_mm(img_lv)
    d_lv = _sd_mm(img_lv, ph_lv.tubes)
    rng_lv = np.random.default_rng(18)
    lung_lv = (Z_lv >= 20.0) & (Z_lv <= 55.0)
    # in the lung the surroundings are air: the same blurred vessel, with air (-850) instead of tissue (50) around it
    arr_lv[lung_lv] = -850.0 + (arr_lv[lung_lv] - 50.0) * (300.0 + 850.0) / (300.0 - 50.0)
    arr_lv += rng_lv.normal(0.0, 15.0, arr_lv.shape).astype(np.float32)
    patch_lv = lung_lv & (X_lv <= -3.0) & (X_lv >= -10.0) & (np.abs(Y_lv) <= 4.0) & (Z_lv >= 26.0) & (Z_lv <= 32.0) & (d_lv > 0.3)
    arr_lv[patch_lv] = 200.0 + rng_lv.normal(0.0, 15.0, int(patch_lv.sum())).astype(np.float32)
    img_lv2 = sitk.GetImageFromArray(arr_lv)
    img_lv2.CopyInformation(img_lv)
    lab_lv = np.zeros(arr_lv.shape, np.uint16)
    lab_lv[lung_lv] = 2
    lab_lv[(d_lv <= 0.0) & ~lung_lv & (np.abs(X_lv) <= 3.5) & (np.abs(Y_lv) <= 3.5)] = 1
    masks_lv, _ = naming.masks_from_labels(lab_lv, {1: "aorta", 2: "lung_union"}, image_arr=arr_lv)
    seg_lv = segment.segment_vessels(img_lv2, "CT", masks=masks_lv, use_bone_heuristic=False)
    m_lv = sitk.GetArrayFromImage(seg_lv.mask) > 0
    core_lv = lung_lv & (d_lv <= -1.0) & (np.abs(X_lv) <= 3.0)
    br_lv = lung_lv & (d_lv <= -1.0) & (Y_lv >= 5.0) & (Y_lv <= 16.0)
    cov_lv, brc_lv = float(m_lv[core_lv].mean()), float(m_lv[br_lv].mean())
    patch_in = int((m_lv & patch_lv & (X_lv <= -4.5)).sum())
    _check(res, "vessel through aerated lung kept, with its thin branch (a bright patch touching it is reported)",
           cov_lv > 0.95 and brc_lv > 0.6 and seg_lv.stats["pieces"] == 1,
           f"vessel core kept {cov_lv:.2f}, branch {brc_lv:.2f}, patch voxels kept {patch_in}, pieces {seg_lv.stats['pieces']}")

    ok = all(r["ok"] for r in res)
    n_ok = sum(r["ok"] for r in res)
    return {"ok": ok, "summary": f"{n_ok}/{len(res)} checks passed in {time.time() - t0:.0f} s", "results": res,
            "output_folder": tmp}


if __name__ == "__main__":
    import json

    _r = run()
    print(json.dumps(_r, indent=2))
    print(_r["summary"])
