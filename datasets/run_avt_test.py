"""Run the VesselPath accuracy test on every AVT case, one at a time, and keep a summary up to date.

  - each case runs in its own process (if one case crashes or runs out of memory, the next one still runs)
  - finished cases are skipped when you run it again, so you can stop at any time and continue later
  - results go to AVT_results\\<group>\\<case>\\ (report.txt, report.json, overview.png, small mask, log)
  - SUMMARY_REPORT.txt and summary.csv in AVT_results are rewritten after every case
  - no STL or other 3D model files are written
  - the laptop is kept awake while this runs (the screen may still turn off)

Usage (normally via "RUN ACCURACY TEST.bat"):
    PythonSlicer run_avt_test.py [--only D18 K9 ...] [--retry-failed] [--max-hours-per-case H (default: no limit)]
"""
import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SCORING_VERSION = 4      # reports made with an older scoring are run again (4: engine changes of 2026-12-14 -
                         # noise-aware vessel finding, lung rule, dissection second channel, faster sizing;
                         # 3: engine fixes of 2026-12-11 -
                         # shifted CT numbers, refusals, fainter dye, crossing triangles; AI in memory-sized pieces)
GROUPS = ("Dongyang", "KiTS", "Rider")


def now():
    return time.strftime("%Y-%m-%d %H:%M")


def keep_awake(on):
    if os.name != "nt":
        return
    try:
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0))
    except Exception:  # noqa: BLE001
        pass


def free_ram_gb():
    if os.name == "nt":
        try:
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = MS()
            m.dwLength = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return round(m.ullAvailPhys / 1024 ** 3, 1), round(m.ullTotalPhys / 1024 ** 3, 1)
        except Exception:  # noqa: BLE001
            return None, None
    try:
        with open("/proc/meminfo") as f:
            d = {ln.split(":")[0]: int(ln.split()[1]) for ln in f}
        return round(d["MemAvailable"] / 1024 ** 2, 1), round(d["MemTotal"] / 1024 ** 2, 1)
    except Exception:  # noqa: BLE001
        return None, None


def kill_tree(p):
    """Stop a case and every helper process it started (the AI step starts a few)."""
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL)
        else:
            import signal
            os.killpg(os.getpgid(p.pid), signal.SIGKILL)
    except Exception:  # noqa: BLE001
        try:
            p.kill()
        except Exception:  # noqa: BLE001
            pass


def find_cases(data_dir):
    import SimpleITK as sitk
    cases = []
    for g in GROUPS:
        for d in sorted(glob.glob(os.path.join(data_dir, g, "*"))):
            if not os.path.isdir(d):
                continue
            scans = [p for p in glob.glob(os.path.join(d, "*.nrrd")) if not p.endswith(".seg.nrrd")]
            segs = glob.glob(os.path.join(d, "*.seg.nrrd"))
            if len(scans) != 1 or len(segs) != 1:
                continue
            r = sitk.ImageFileReader()
            r.SetFileName(scans[0])
            r.ReadImageInformation()
            sz = r.GetSize()
            cases.append({"group": g, "case": os.path.basename(d), "scan": scans[0], "outline": segs[0],
                          "voxels": int(sz[0]) * int(sz[1]) * int(sz[2]), "slice_mm": round(r.GetSpacing()[2], 2)})
    cases.sort(key=lambda c: c["voxels"])
    return cases


# ------------------------------------------------------------------------------------------- summary
def _g(d, *keys):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def _med(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    n = len(xs)
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def _rng(xs):
    xs = [x for x in xs if x is not None]
    return (min(xs), max(xs)) if xs else (None, None)


def make_summary(cases, res_dir):
    rows, failed, pending, refused = [], [], [], []
    for c in cases:
        out = os.path.join(res_dir, c["group"], c["case"])
        rj, fj = os.path.join(out, "report.json"), os.path.join(out, "failed.json")
        if os.path.exists(rj):
            with open(rj, encoding="utf-8") as f:
                R = json.load(f)
            if R.get("status") == "refused":
                refused.append((c, R.get("refused") or {}))
                continue
            wf = R.get("wall_final") or {}
            wb = R.get("wall_before_blur_correction") or {}
            row = {"group": c["group"], "case": c["case"], "slice_mm": c["slice_mm"],
                   "voxels_million": round(c["voxels"] / 1e6, 1),
                   "found_share": _g(R, "overlap", "found_share_of_outline"),
                   "dice": _g(R, "overlap", "dice_within_10mm"),
                   "dice_arteries": _g(R, "overlap", "dice_arteries_within_10mm"),
                   "dice_aorta_tree_whole_scan": _g(R, "aorta_tree_only", "dice"),
                   "dice_all_vessels_whole_scan": _g(R, "aorta_tree_only", "all_vessels_dice"),
                   "dice_ai_main_arteries_whole_scan": _g(R, "aorta_tree_only", "ai_main_arteries_dice"),
                   "missed_stretches": _g(R, "overlap", "missed_pieces_count"),
                   "missed_ml": _g(R, "overlap", "missed_ml"),
                   "extra_near_tree_ml": _g(R, "overlap", "extra_within_10mm_ml"),
                   "extra_recognised_veins_ml": _g(R, "overlap", "extra_recognised_veins_heart_lung_ml"),
                   "extra_other_ml": _g(R, "overlap", "extra_other_ml"),
                   "missed_next_to_heart": _g(R, "overlap", "missed_next_to_heart_count"),
                   "pieces_near_tree": _g(R, "overlap", "vesselpath_pieces_within_10mm"),
                   "wall_median_mm": _g(wf, "sideways_walls", "median_mm"),
                   "wall_within_1mm": _g(wf, "sideways_walls", "within_1mm"),
                   "wall_before_blur_median_mm": _g(wb, "sideways_walls", "median_mm"),
                   "wall_before_blur_within_1mm": _g(wb, "sideways_walls", "within_1mm"),
                   "wall_r_under2_mm": _g(wf, "sideways_by_vessel_size", "radius_under_2mm", "median_mm"),
                   "wall_r_2to4_mm": _g(wf, "sideways_by_vessel_size", "radius_2_to_4mm", "median_mm"),
                   "wall_r_4to8_mm": _g(wf, "sideways_by_vessel_size", "radius_4_to_8mm", "median_mm"),
                   "wall_r_8plus_mm": _g(wf, "sideways_by_vessel_size", "radius_8mm_plus", "median_mm"),
                   "expert_wall_within_2mm": _g(R, "expert_wall_to_vesselpath", "within_2mm"),
                   "watertight": _g(R, "model_checks", "watertight"),
                   "crossing_pairs": _g(R, "model_checks", "crossing_triangle_pairs"),
                   "model_largest_piece_share": _g(R, "model_checks", "largest_piece_share_of_volume"),
                   "hu_offset_removed": _g(R, "scan", "hu_offset_removed"),
                   "ai_quality": _g(R, "ai", "quality") if _g(R, "ai", "used") else "off",
                   "big_mode": bool(_g(R, "scan", "big_scan_mode")),
                   "body_crop_kept": _g(R, "scan", "body_crop", "kept_share"),
                   "crop_cut_vessel_voxels": _g(R, "scan", "body_crop", "vessel_voxels_on_cut_sides"),
                   "ai_pieces": _g(R, "ai", "chunks"),
                   "found_near_joins": _g(R, "seam_check", "inside_zones", "found_share"),
                   "found_elsewhere": _g(R, "seam_check", "outside_zones", "found_share"),
                   "wall_near_joins_mm": _g(R, "wall_final", "seam_zone_sideways", "median_mm"),
                   "wall_elsewhere_mm": _g(R, "wall_final", "outside_seam_zone_sideways", "median_mm"),
                   "minutes": _g(R, "time_min", "total"), "peak_memory_gb": R.get("peak_memory_gb")}
            rows.append(row)
        elif os.path.exists(fj):
            with open(fj, encoding="utf-8") as f:
                F = json.load(f)
            failed.append((c, F.get("reason", "?")))
        else:
            pending.append(c)

    os.makedirs(res_dir, exist_ok=True)
    cols = list(rows[0].keys()) if rows else ["group", "case"]
    with open(os.path.join(res_dir, "summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols + ["status"])
        w.writeheader()
        for r in rows:
            w.writerow(dict(r, status="ok"))
        for c, why in failed:
            w.writerow({"group": c["group"], "case": c["case"], "status": "failed: " + why})
        for c, rf in refused:
            w.writerow({"group": c["group"], "case": c["case"], "status": "refused by VesselPath: " + rf.get("reason", "")[:200]})
        for c in pending:
            w.writerow({"group": c["group"], "case": c["case"], "status": "not run yet"})

    def pc(x):
        return "-" if x is None else "%.0f%%" % (100 * x)

    def mmv(x):
        return "-" if x is None else "%+.2f" % x

    L = []
    add = L.append
    add("VesselPath accuracy test on the AVT dataset - SUMMARY")
    add("=" * 100)
    add("Updated %s.  Cases: %d done, %d refused by VesselPath, %d failed, %d not run yet (of %d)."
        % (now(), len(rows), len(refused), len(failed), len(pending), len(cases)))
    add("Each case: VesselPath ran with the app's default settings (AI labels on) and ONE click in the aorta; its")
    add("geometry was compared with the expert outline.")
    add("Wall offset + = VesselPath's wall outside the expert's (vessel drawn wider). Wall numbers are")
    add("for sideways-facing walls, where the outline is sharp. Details per case: <group>\\<case>\\report.txt")
    add("")
    if rows:
        def block(title, rs):
            if not rs:
                return
            add("%s (%d cases)" % (title, len(rs)))
            f_ = [r["found_share"] for r in rs]
            d_ = [r["dice"] for r in rs]
            w_ = [r["wall_median_mm"] for r in rs]
            w1 = [r["wall_within_1mm"] for r in rs]
            add("   found of outlined vessels: median %s  (range %s to %s)" % (pc(_med(f_)), pc(_rng(f_)[0]), pc(_rng(f_)[1])))
            add("   overlap (Dice):            median %.3f (range %.3f to %.3f)" % (_med(d_), _rng(d_)[0], _rng(d_)[1]))
            da = [r["dice_arteries"] for r in rs if r.get("dice_arteries") is not None]
            if da:
                add("   overlap, arteries only:    median %.3f (range %.3f to %.3f)  (recognised veins not counted)"
                    % (_med(da), min(da), max(da)))
            dt = [r["dice_aorta_tree_whole_scan"] for r in rs if r.get("dice_aorta_tree_whole_scan") is not None]
            if dt:
                dai = [r["dice_ai_main_arteries_whole_scan"] for r in rs if r.get("dice_ai_main_arteries_whole_scan") is not None]
                add("   aorta tree only, whole scan: median %.3f (range %.3f to %.3f); the AI alone: median %.3f"
                    % (_med(dt), min(dt), max(dt), _med(dai) if dai else float("nan")))
            add("   wall offset:               median %s mm (range %s to %s mm); %s of wall within 1 mm (median)"
                % (mmv(_med(w_)), mmv(_rng(w_)[0]), mmv(_rng(w_)[1]), pc(_med(w1))))
            add("   missed stretches per case: median %s; cases with none: %d; cases with one next to the heart: %d"
                % (_med([r["missed_stretches"] for r in rs]), sum(1 for r in rs if r["missed_stretches"] == 0),
                   sum(1 for r in rs if (r.get("missed_next_to_heart") or 0) > 0)))
            add("")
        block("ALL CASES", rows)
        for g in GROUPS:
            block("  %s" % g, [r for r in rows if r["group"] == g])
        for lo, hi, nm in ((0, 1.01, "thin slices (<= 1 mm)"), (1.01, 2.6, "medium slices (1-2.5 mm)"),
                           (2.6, 3.6, "thick slices (3 mm)"), (3.6, 99, "very thick slices (5 mm)")):
            block("  " + nm, [r for r in rows if lo <= r["slice_mm"] < hi])
        add("WALL OFFSET BY VESSEL SIZE (median of the per-case medians, mm)")
        for k, nm in (("wall_r_under2_mm", "radius < 2 mm"), ("wall_r_2to4_mm", "radius 2-4 mm"),
                      ("wall_r_4to8_mm", "radius 4-8 mm"), ("wall_r_8plus_mm", "radius >= 8 mm")):
            v = [r[k] for r in rows if r[k] is not None]
            if v:
                add("   %-14s %s  (range %s to %s, %d cases)" % (nm, mmv(_med(v)), mmv(min(v)), mmv(max(v)), len(v)))
        add("")
        pairs = [(r["wall_before_blur_median_mm"], r["wall_median_mm"], r["wall_before_blur_within_1mm"], r["wall_within_1mm"])
                 for r in rows if r["wall_before_blur_median_mm"] is not None and r["wall_median_mm"] is not None]
        if pairs:
            closer = sum(1 for b, a, _, _ in pairs if abs(a) < abs(b))
            add("BLUR CORRECTION: median wall offset %s mm before -> %s mm after; closer to the expert in %d of %d cases"
                % (mmv(_med([p[0] for p in pairs])), mmv(_med([p[1] for p in pairs])), closer, len(pairs)))
            add("   share of wall within 1 mm: %s before -> %s after (medians)"
                % (pc(_med([p[2] for p in pairs])), pc(_med([p[3] for p in pairs]))))
            add("")
        wt = sum(1 for r in rows if r["watertight"])
        add("CFD-READY MODEL: watertight in %d of %d cases; crossing triangle pairs median %s (max %s)"
            % (wt, len(rows), _med([r["crossing_pairs"] for r in rows]), _rng([r["crossing_pairs"] for r in rows])[1]))
        big = [r for r in rows if r.get("big_mode")]
        if big:
            add("BIG-SCAN MODE (%d cases: body crop; AI cut into as many pieces as the free memory needed)" % len(big))
            add("   %-10s %6s %8s %8s %12s %12s %12s %12s" % ("case", "kept", "cutVes", "AIpieces", "found@join",
                                                             "found else", "wall@join", "wall else"))
            for r in big:
                add("   %-10s %6s %8s %8s %12s %12s %12s %12s" % (
                    r["case"][:10], pc(r["body_crop_kept"]), r["crop_cut_vessel_voxels"], r.get("ai_pieces") or "-",
                    pc(r["found_near_joins"]), pc(r["found_elsewhere"]), mmv(r["wall_near_joins_mm"]),
                    mmv(r["wall_elsewhere_mm"])))
            add("   cutVes = vessel voxels on the crop's cut sides (0 = nothing cut). Direct check on finished cases:")
            add("   AVT_results_seamcheck\\SEAM_CHECK_REPORT.txt")
            add("")
        add("TIME: median %.1f min per case (max %.1f); peak memory median %s GB (max %s)"
            % (_med([r["minutes"] for r in rows]), _rng([r["minutes"] for r in rows])[1],
               _med([r["peak_memory_gb"] for r in rows]), _rng([r["peak_memory_gb"] for r in rows])[1]))
        add("")
        add("PER CASE")
        add("%-9s %-10s %5s %6s %6s %6s %6s %6s %7s %8s %8s %8s %6s %6s %6s %5s" % (
            "group", "case", "slice", "found", "dice", "dArt", "dTree", "missed", "xOther", "wall", "w<1mm", "noBlur",
            "water", "cross", "AI", "min") + "  big")
        for r in rows:
            add("%-9s %-10s %5.1f %6s %6.3f %6s %6s %6s %7.1f %8s %8s %8s %6s %6s %6s %5.0f" % (
                r["group"], r["case"][:10], r["slice_mm"], pc(r["found_share"]), r["dice"],
                "-" if r.get("dice_arteries") is None else "%.3f" % r["dice_arteries"],
                "-" if r.get("dice_aorta_tree_whole_scan") is None else "%.3f" % r["dice_aorta_tree_whole_scan"],
                r["missed_stretches"],
                r["extra_other_ml"] if r.get("extra_other_ml") is not None else r["extra_near_tree_ml"],
                mmv(r["wall_median_mm"]), pc(r["wall_within_1mm"]),
                mmv(r["wall_before_blur_median_mm"]), "yes" if r["watertight"] else "NO", r["crossing_pairs"],
                r["ai_quality"], r["minutes"] or 0) + ("  yes" if r.get("big_mode") else ""))
    if refused:
        add("")
        add("REFUSED BY VESSELPATH (counted apart from the accuracy figures above)")
        for c, rf in refused:
            add("   %s %s: blood inside the expert outline %s HU, tissue around it %s HU. VesselPath: %s"
                % (c["group"], c["case"], rf.get("blood_in_expert_outline_hu"), rf.get("soft_tissue_near_it_hu"),
                   (rf.get("reason") or "")[:160]))
    if failed:
        add("")
        add("FAILED CASES")
        for c, why in failed:
            add("   %s %s: %s" % (c["group"], c["case"], why))
    if pending:
        add("")
        add("NOT RUN YET: " + ", ".join(c["case"] for c in pending))
    with open(os.path.join(res_dir, "SUMMARY_REPORT.txt"), "w", encoding="utf-8", newline="\r\n") as f:
        f.write("\n".join(L) + "\n")
    return len(rows), len(failed), len(pending)


# ------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "AVT"))
    ap.add_argument("--results", default=os.path.join(HERE, "AVT_results"))
    ap.add_argument("--engine", default=os.path.normpath(os.path.join(HERE, "..", "VesselPath", "addon", "VesselPath")))
    ap.add_argument("--python", default=os.environ.get("VP_PYTHON") or sys.executable)
    ap.add_argument("--only", nargs="*", help="case names to run, e.g. D18 K9")
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--max-hours-per-case", type=float, default=0.0,
                    help="stop a case that runs longer than this (0 = no limit, the default)")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--ai", choices=["normal", "fast", "off"], default="normal",
                    help="AI labels as in the app (default normal, falls back to fast like the app)")
    a = ap.parse_args()

    cases = find_cases(a.data)
    if not cases:
        print("No AVT cases found in %s" % a.data)
        return 1
    os.makedirs(a.results, exist_ok=True)
    # finished cases scored before the 'aorta tree only' score existed get it from their saved files (quick)
    try:
        subprocess.run([a.python, os.path.join(HERE, "add_aorta_tree_scores.py"), "--results", a.results,
                        "--data", a.data, "--engine", a.engine], timeout=3600)
    except Exception as e:  # noqa: BLE001 - an extra score must never stop the test
        print("(aorta-tree scores for earlier cases not added: %s)" % e)
    if a.summary_only:
        make_summary(cases, a.results)
        print("Summary written to %s" % os.path.join(a.results, "SUMMARY_REPORT.txt"))
        return 0
    todo = []
    for c in cases:
        out = os.path.join(a.results, c["group"], c["case"])
        if a.only and c["case"] not in a.only and c["case"].split(" ")[0] not in a.only:
            continue
        if os.path.exists(os.path.join(out, "report.json")):
            try:
                with open(os.path.join(out, "report.json"), encoding="utf-8") as f:
                    R_ = json.load(f)
                old_version = R_.get("scoring_version", 1)
                # reports made on 2026-12-11 by the version-3 code still carried the number 2 (avt_case.py was not
                # updated with it); they are recognised by the quick scan check that only version 3 records
                if old_version == 2 and ("precheck" in R_ or "when" in (R_.get("refused") or {})):
                    R_["scoring_version"] = old_version = 3
                    with open(os.path.join(out, "report.json"), "w", encoding="utf-8") as f:
                        json.dump(R_, f, indent=1)
            except Exception:  # noqa: BLE001
                old_version = 0
            if old_version >= SCORING_VERSION:
                continue
            todo.append(c)                     # an older result: always run again with the current version
            continue
        if os.path.exists(os.path.join(out, "failed.json")) and not a.retry_failed:
            continue
        todo.append(c)
    avail, total = free_ram_gb()
    print("=" * 78)
    print("VesselPath accuracy test on the AVT dataset   (%s)" % now())
    print("cases found: %d, still to run: %d   |   memory: %s GB free of %s GB" % (len(cases), len(todo), avail, total))
    print("results: %s" % a.results)
    print("You can close this window at any time; run it again to continue where it stopped.")
    print("=" * 78, flush=True)
    keep_awake(True)
    t_start = time.time()
    done_vox, done_s = 0, 0.0
    try:
        for i, c in enumerate(todo, 1):
            out = os.path.join(a.results, c["group"], c["case"])
            os.makedirs(out, exist_ok=True)
            eta = ""
            if done_vox:
                left = sum(x["voxels"] for x in todo[i - 1:]) * done_s / done_vox
                eta = "  (about %.1f h left for all remaining)" % (left / 3600.0)
            print("\n[%s] case %d of %d: %s %s  (%.0f million voxels, %.1f mm slices)%s"
                  % (now(), i, len(todo), c["group"], c["case"], c["voxels"] / 1e6, c["slice_mm"], eta), flush=True)
            t = time.time()
            # an earlier result of this case is kept beside the new one (never deleted), so a run that fails or is
            # stopped half-way does not leave the old numbers looking like new ones
            reuse = None
            old_rj = os.path.join(out, "report.json")
            R0 = {}
            if os.path.exists(old_rj):
                try:
                    with open(old_rj, encoding="utf-8") as f:
                        R0 = json.load(f)
                except Exception:  # noqa: BLE001
                    R0 = {}
                tag = "v%s" % R0.get("scoring_version", 1)
                k_ = 2
                while os.path.exists(os.path.join(out, "report_%s.json" % tag)):    # never write over an older one
                    tag = "v%s_%d" % (R0.get("scoring_version", 1), k_)
                    k_ += 1
                os.replace(old_rj, os.path.join(out, "report_%s.json" % tag))
                for nm in ("report.txt", "overview.png"):
                    if os.path.exists(os.path.join(out, nm)):
                        os.replace(os.path.join(out, nm), os.path.join(out, nm.replace(".", "_%s." % tag)))
            else:
                # an earlier run of this version was stopped half-way: the older result was already set aside
                for pj in sorted(glob.glob(os.path.join(out, "report_v*.json")), key=os.path.getmtime)[-1:]:
                    try:
                        with open(pj, encoding="utf-8") as f:
                            R0 = json.load(f)
                    except Exception:  # noqa: BLE001
                        R0 = {}
            # the AI labels of a good earlier full-resolution run are re-used (same AI, same scan, same result);
            # avt_case checks that the scan was read the same way (CT number offset) and otherwise runs the AI again
            if (a.ai != "off" and R0.get("status") == "ok" and (R0.get("ai") or {}).get("quality") == "normal"
                    and os.path.exists(os.path.join(out, "ai_labels.nrrd"))):
                reuse = out
            if os.path.exists(os.path.join(out, "failed.json")):
                os.replace(os.path.join(out, "failed.json"), os.path.join(out, "failed_before.json"))
            with open(os.path.join(out, "run_log.txt"), "w", encoding="utf-8") as log:
                cmd = [a.python, os.path.join(HERE, "avt_case.py"), c["scan"], c["outline"], out,
                       "--engine", a.engine, "--ai", a.ai] + (["--reuse-ai", reuse] if reuse else [])
                p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=(os.name != "nt"))
                try:
                    code = p.wait(timeout=a.max_hours_per_case * 3600 if a.max_hours_per_case > 0 else None)
                except subprocess.TimeoutExpired:
                    code = "timeout"
                    kill_tree(p)
                except KeyboardInterrupt:
                    kill_tree(p)
                    raise
            secs = time.time() - t
            if os.path.exists(os.path.join(out, "report.json")):
                with open(os.path.join(out, "report.json"), encoding="utf-8") as f:
                    R = json.load(f)
                if R.get("status") == "refused":
                    print("   VesselPath refused this scan after %.1f min (correct refusal, not a crash): %s"
                          % (secs / 60, (R.get("refused") or {}).get("reason", "")[:200]), flush=True)
                else:
                    o, w = R["overlap"], R["wall_final"]["sideways_walls"]
                    print("   done in %.1f min: found %.0f%%, Dice %.3f, wall %+.2f mm, %d missed stretch(es)"
                          % (secs / 60, 100 * o["found_share_of_outline"], o["dice_within_10mm"], w.get("median_mm", 0.0),
                             o["missed_pieces_count"]), flush=True)
                    done_vox += c["voxels"]
                    done_s += secs
            else:
                if not os.path.exists(os.path.join(out, "failed.json")):
                    why = ("took longer than %.0f h" % a.max_hours_per_case if code == "timeout" else
                           "the process stopped unexpectedly (exit code %s) - often this means it ran out of memory"
                           % code)
                    with open(os.path.join(out, "failed.json"), "w", encoding="utf-8") as f:
                        json.dump({"case": c["case"], "status": "failed", "reason": why}, f, indent=1)
                with open(os.path.join(out, "failed.json"), encoding="utf-8") as f:
                    print("   FAILED after %.1f min: %s" % (secs / 60, json.load(f).get("reason")), flush=True)
            n_ok, n_fail, n_left = make_summary(cases, a.results)
            print("   summary updated: %d done, %d failed, %d to go" % (n_ok, n_fail, n_left), flush=True)
    except KeyboardInterrupt:
        print("\nStopped. Run again to continue (finished cases are kept).")
    finally:
        keep_awake(False)
        make_summary(cases, a.results)
    print("\nAll done (%s, %.1f h). Summary: %s" % (now(), (time.time() - t_start) / 3600.0,
                                                 os.path.join(a.results, "SUMMARY_REPORT.txt")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
