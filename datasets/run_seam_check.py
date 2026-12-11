"""Seam check: how much does big-scan mode (body crop + AI cut into pieces with wide overlap) change the result?

Takes finished AVT cases that ran the normal way (whole scan, AI in one piece), runs them again in big-scan mode,
and compares the two runs:
  - AI labels: share of labelled voxels that got a different label, near the joins and elsewhere
  - VesselPath's vessel mask: overlap (Dice) between the two runs, near the joins and elsewhere
  - the accuracy scores against the expert outline: found, Dice (arteries), wall offset, wall within 1 mm
The longest scans are used (the joins only exist when there is enough scan to cut into 3).
Results: AVT_results_seamcheck\\<group>\\<case>\\ (report of the big-mode run + comparison.json) and
         AVT_results_seamcheck\\SEAM_CHECK_REPORT.txt

Usage (normally via "RETRY BIG CASES.bat"):  <python> run_seam_check.py [--cases 3]
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def load_json(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def names_image(lab_path, label_values):
    """AI label image (VesselPath's grouped labels) -> array of class-name ids comparable between runs."""
    import numpy as np
    import SimpleITK as sitk
    img = sitk.ReadImage(lab_path)
    return img, {int(k): v for k, v in label_values.items()}, np


def compare(orig_dir, new_dir):
    import numpy as np
    import SimpleITK as sitk
    Ro, Rn = load_json(os.path.join(orig_dir, "report.json")), load_json(os.path.join(new_dir, "report.json"))
    mo = sitk.ReadImage(os.path.join(orig_dir, "vesselpath_mask.nrrd"))
    mn = sitk.ReadImage(os.path.join(new_dir, "vesselpath_mask.nrrd"))
    # the big-mode run works on the body crop of the same grid: put it back onto the original grid
    mn_full = sitk.Resample(mn, mo, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
    A = sitk.GetArrayViewFromImage(mo) > 0
    B = sitk.GetArrayViewFromImage(mn_full) > 0
    seams = ((Rn.get("seam_check") or {}).get("seam_z_mm")) or []
    half = (Rn.get("seam_check") or {}).get("zone_half_width_mm", 30.0)
    nz = mo.GetSize()[2]
    zk = np.array([mo.TransformContinuousIndexToPhysicalPoint((0.0, 0.0, float(k)))[2] for k in range(nz)])
    zone = np.zeros(nz, bool)
    for zs in seams:
        zone |= np.abs(zk - zs) <= half

    def dice(a, b):
        s_ = int(a.sum()) + int(b.sum())
        return round(2.0 * int((a & b).sum()) / s_, 5) if s_ else None

    out = {"case": Ro["case"], "seam_z_mm": seams,
           "vesselpath_mask": {"dice_all": dice(A, B), "dice_near_joins": dice(A[zone], B[zone]) if zone.any() else None,
                               "dice_elsewhere": dice(A[~zone], B[~zone]),
                               "volume_ml_original": round(float(A.sum()) * float(np_prod(mo.GetSpacing())) / 1000, 2),
                               "volume_ml_big_mode": round(float(B.sum()) * float(np_prod(mo.GetSpacing())) / 1000, 2)}}
    # AI labels, compared by class name
    lo_p, ln_p = os.path.join(orig_dir, "ai_labels.nrrd"), os.path.join(new_dir, "ai_labels.nrrd")
    if os.path.exists(lo_p) and os.path.exists(ln_p):
        lo = sitk.ReadImage(lo_p)
        ln = sitk.Resample(sitk.ReadImage(ln_p), lo, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
        vo = {int(k): v for k, v in (Ro["ai"].get("label_values") or {}).items()}
        vn = {int(k): v for k, v in (Rn["ai"].get("label_values") or {}).items()}
        allnames = sorted(set(vo.values()) | set(vn.values()))
        code = {n: i + 1 for i, n in enumerate(allnames)}
        lut_o = np.zeros(max(vo) + 1 if vo else 1, np.int32)
        for k, v in vo.items():
            lut_o[k] = code[v]
        lut_n = np.zeros(max(vn) + 1 if vn else 1, np.int32)
        for k, v in vn.items():
            lut_n[k] = code[v]
        ao = lut_o[np.asarray(sitk.GetArrayViewFromImage(lo))]
        an = lut_n[np.asarray(sitk.GetArrayViewFromImage(ln))]
        # only inside the body crop of the big-mode run (outside it the big-mode run has no labels by design)
        bc = (Rn.get("scan") or {}).get("body_crop")
        if bc:
            x0, y0, z0, x1, y1, z1 = bc["index_box_xyz"]
            ao, an = ao[z0:z1, y0:y1, x0:x1], an[z0:z1, y0:y1, x0:x1]
            zsel = zone[z0:z1]
        else:
            zsel = zone

        def changed(a, b):
            fg = (a > 0) | (b > 0)
            return round(float(np.mean(a[fg] != b[fg])), 5) if fg.any() else None
        vessel_codes = [code[n] for n in allnames if not n.endswith("_union") and n not in
                        ("heart", "liver", "spleen", "kidney_left", "kidney_right", "brain", "skull", "sacrum",
                         "hip_left", "hip_right", "femur_left", "femur_right", "humerus_left", "humerus_right",
                         "thyroid_gland", "urinary_bladder")]
        vo_m, vn_m = np.isin(ao, vessel_codes), np.isin(an, vessel_codes)
        out["ai_labels"] = {"changed_share_all": changed(ao, an),
                            "changed_share_near_joins": changed(ao[zsel], an[zsel]) if zsel.any() else None,
                            "changed_share_elsewhere": changed(ao[~zsel], an[~zsel]),
                            "vessel_labels_dice": dice(vo_m, vn_m),
                            "vessel_labels_dice_near_joins": dice(vo_m[zsel], vn_m[zsel]) if zsel.any() else None}
    # accuracy against the expert outline
    def acc(R):
        o, w = R["overlap"], R["wall_final"]["sideways_walls"]
        return {"found": o["found_share_of_outline"], "dice_arteries": o.get("dice_arteries_within_10mm"),
                "wall_median_mm": w.get("median_mm"), "wall_within_1mm": w.get("within_1mm"),
                "missed_stretches": o["missed_pieces_count"]}
    a_o, a_n = acc(Ro), acc(Rn)
    out["accuracy_original"], out["accuracy_big_mode"] = a_o, a_n
    out["accuracy_change"] = {k: (None if a_o[k] is None or a_n[k] is None else round(a_n[k] - a_o[k], 4)) for k in a_o}
    out["ai_quality"] = {"original": Ro["ai"].get("quality"), "big_mode": Rn["ai"].get("quality"),
                         "big_mode_chunks": Rn["ai"].get("chunks")}
    out["seam_pieces"] = (Rn.get("seam_check") or {}).get("pieces")
    return out


def np_prod(t):
    p = 1.0
    for v in t:
        p *= float(v)
    return p


def kill_tree(p):
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            import signal
            os.killpg(os.getpgid(p.pid), signal.SIGKILL)
    except Exception:  # noqa: BLE001
        pass


def write_report(out_root, comps):
    L = []
    add = L.append
    add("SEAM CHECK - does big-scan mode change VesselPath's result?")
    add("=" * 96)
    add("Finished cases were run again in big-scan mode (body crop + AI in at least 3 pieces, each seeing 80 mm of")
    add("extra scan above and below the part it keeps) and compared with their normal run (whole scan, AI in one piece).")
    add("Updated %s. Cases compared: %d" % (time.strftime("%Y-%m-%d %H:%M"), len(comps)))
    add("")

    def f(x, pct=False, mm=False):
        if x is None:
            return "-"
        if pct:
            return "%.2f%%" % (100 * x)
        if mm:
            return "%+.3f mm" % x
        return "%.4f" % x
    for c in comps:
        add("%s  (joins at z = %s mm; AI: normal run %s, big-mode run %s in %s chunk(s))" % (
            c["case"], ", ".join("%.0f" % z for z in c["seam_z_mm"]) or "-", c["ai_quality"]["original"],
            c["ai_quality"]["big_mode"], c["ai_quality"]["big_mode_chunks"]))
        ai = c.get("ai_labels") or {}
        add("   AI labels changed:            near joins %-9s elsewhere %-9s   vessel labels Dice %s (near joins %s)"
            % (f(ai.get("changed_share_near_joins"), pct=True), f(ai.get("changed_share_elsewhere"), pct=True),
               f(ai.get("vessel_labels_dice")), f(ai.get("vessel_labels_dice_near_joins"))))
        vm = c["vesselpath_mask"]
        add("   VesselPath mask, Dice between runs: all %s, near joins %s, elsewhere %s  (volume %s -> %s ml)"
            % (f(vm["dice_all"]), f(vm["dice_near_joins"]), f(vm["dice_elsewhere"]), vm["volume_ml_original"],
               vm["volume_ml_big_mode"]))
        ch = c["accuracy_change"]
        add("   accuracy vs expert, change:   found %s, Dice arteries %s, wall median %s, wall within 1 mm %s, "
            "missed stretches %+d" % (f(ch["found"], pct=True), f(ch["dice_arteries"]), f(ch["wall_median_mm"], mm=True),
                                      f(ch["wall_within_1mm"], pct=True), ch["missed_stretches"] or 0))
        add("")
    if comps:
        import statistics as st

        def col(path):
            v = []
            for c in comps:
                d = c
                for k in path:
                    d = (d or {}).get(k) if isinstance(d, dict) else None
                if d is not None:
                    v.append(abs(d))
            return v
        add("SUMMARY (largest absolute change over the cases)")
        for nm, path, kind in (("found", ("accuracy_change", "found"), "pct"),
                               ("Dice arteries", ("accuracy_change", "dice_arteries"), ""),
                               ("wall median", ("accuracy_change", "wall_median_mm"), "mm"),
                               ("wall within 1 mm", ("accuracy_change", "wall_within_1mm"), "pct"),
                               ("AI labels changed near joins", ("ai_labels", "changed_share_near_joins"), "pct"),
                               ("AI labels changed elsewhere", ("ai_labels", "changed_share_elsewhere"), "pct")):
            v = col(path)
            if v:
                add("   %-30s %s" % (nm, f(max(v), pct=(kind == "pct"), mm=(kind == "mm"))))
        dj = [c["vesselpath_mask"]["dice_near_joins"] for c in comps if c["vesselpath_mask"]["dice_near_joins"] is not None]
        de = [c["vesselpath_mask"]["dice_elsewhere"] for c in comps if c["vesselpath_mask"]["dice_elsewhere"] is not None]
        if dj and de:
            add("   VesselPath mask Dice between runs: near joins lowest %.4f, elsewhere lowest %.4f" % (min(dj), min(de)))
            add("   (if near-joins is about as high as elsewhere, the joins add no error of their own)")
    with open(os.path.join(out_root, "SEAM_CHECK_REPORT.txt"), "w", encoding="utf-8", newline="\r\n") as fh:
        fh.write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "AVT"))
    ap.add_argument("--results", default=os.path.join(HERE, "AVT_results"))
    ap.add_argument("--out", default=os.path.join(HERE, "AVT_results_seamcheck"))
    ap.add_argument("--engine", default=os.path.normpath(os.path.join(HERE, "..", "VesselPath", "addon", "VesselPath")))
    ap.add_argument("--python", default=os.environ.get("VP_PYTHON") or sys.executable)
    ap.add_argument("--cases", type=int, default=3)
    ap.add_argument("--max-hours-per-case", type=float, default=4.0)
    a = ap.parse_args()
    import SimpleITK as sitk

    done = []
    for rj in glob.glob(os.path.join(a.results, "*", "*", "report.json")):
        R = load_json(rj)
        if R.get("status") != "ok" or R.get("scoring_version", 1) < 2 or not R.get("ai", {}).get("used"):
            continue
        if (R.get("scan") or {}).get("big_scan_mode"):
            continue
        d = os.path.dirname(rj)
        if not os.path.exists(os.path.join(d, "ai_labels.nrrd")):
            continue
        sz, sp = R["scan"]["size_xyz"], R["scan"]["spacing_xyz_mm"]
        done.append((sz[2] * sp[2], d, R))
    done.sort(key=lambda t: -t[0])
    picked = done[:a.cases]
    os.makedirs(a.out, exist_ok=True)
    print("=" * 78)
    print("Seam check on %d finished case(s): %s" % (len(picked), ", ".join("%s (%.0f mm long)" % (t[2]["case"], t[0])
                                                                       for t in picked)))
    print("=" * 78, flush=True)
    comps = []
    for length, d, R in picked:
        group = os.path.basename(os.path.dirname(d))
        case = os.path.basename(d)
        out = os.path.join(a.out, group, case)
        cj = os.path.join(out, "comparison.json")
        if os.path.exists(cj):
            comps.append(load_json(cj))
            print("%s: already compared" % case)
            continue
        os.makedirs(out, exist_ok=True)
        print("\n[%s] %s: running again in big-scan mode ..." % (time.strftime("%H:%M"), case), flush=True)
        with open(os.path.join(out, "run_log.txt"), "w", encoding="utf-8") as log:
            p = subprocess.Popen([a.python, os.path.join(HERE, "avt_case.py"), R["scan_file"], R["outline_file"], out,
                                  "--engine", a.engine, "--ai", "normal", "--big-mode", "on", "--min-chunks", "3"],
                                 stdout=log, stderr=subprocess.STDOUT, start_new_session=(os.name != "nt"))
            try:
                p.wait(timeout=a.max_hours_per_case * 3600)
            except subprocess.TimeoutExpired:
                kill_tree(p)
            except KeyboardInterrupt:
                kill_tree(p)
                raise
        if not os.path.exists(os.path.join(out, "report.json")):
            print("   big-mode run failed - see %s" % os.path.join(out, "run_log.txt"), flush=True)
            continue
        c = compare(d, out)
        with open(cj, "w", encoding="utf-8") as fh:
            json.dump(c, fh, indent=1)
        comps.append(c)
        ch = c["accuracy_change"]
        print("   compared: mask Dice between runs %.4f (near joins %s); change in found %+.2f%%, wall %+.3f mm"
              % (c["vesselpath_mask"]["dice_all"], c["vesselpath_mask"]["dice_near_joins"], 100 * (ch["found"] or 0),
                 ch["wall_median_mm"] or 0), flush=True)
        write_report(a.out, comps)
    write_report(a.out, comps)
    print("\nSeam check report: %s" % os.path.join(a.out, "SEAM_CHECK_REPORT.txt"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
