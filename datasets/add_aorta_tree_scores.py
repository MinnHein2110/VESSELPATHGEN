"""Adds the 'aorta tree only' score to finished cases that were scored before that score existed.

It reads only files the test already saved for each case (vesselpath_mask.nrrd, ai_labels.nrrd, report.json) and
the expert outline; nothing is run again and no scan is changed. The score and its rule are the same as in
avt_case.py (aorta_tree_scores). report.json gets the new numbers and report.txt is written again from it.

    python add_aorta_tree_scores.py                 (uses the folders next to this file)
    python add_aorta_tree_scores.py --results AVT_results --data AVT --engine <VesselPath addon folder>
"""
import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def find_outline(R, data_dir, group, case):
    p = R.get("outline_file")
    if p and os.path.exists(p):
        return p
    hits = glob.glob(os.path.join(data_dir, group, case + "*", case + ".seg.nrrd"))
    return hits[0] if hits else None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default=os.path.join(HERE, "AVT_results"))
    ap.add_argument("--data", default=os.path.join(HERE, "AVT"))
    ap.add_argument("--engine", default=None, help="VesselPath addon folder (default: the one each report names)")
    ap.add_argument("--redo", action="store_true", help="compute again even where the score is already there")
    ap.add_argument("--min-version", type=int, default=0, help="only reports of at least this results version")
    a = ap.parse_args()

    import numpy as np
    import SimpleITK as sitk

    added = skipped = 0
    engine_ready = False
    for rj in sorted(glob.glob(os.path.join(a.results, "*", "*", "report.json"))):
        d = os.path.dirname(rj)
        group, case = os.path.basename(os.path.dirname(d)), os.path.basename(d)
        with open(rj, encoding="utf-8") as f:
            R = json.load(f)
        if R.get("status") != "ok" or (R.get("aorta_tree_only") and not a.redo) \
                or int(R.get("scoring_version", 1)) < a.min_version:
            continue
        mask_p, lab_p = os.path.join(d, "vesselpath_mask.nrrd"), os.path.join(d, "ai_labels.nrrd")
        outline = find_outline(R, a.data, group, case)
        cmap = {int(k): v for k, v in ((R.get("ai") or {}).get("label_values") or {}).items()}
        if not (os.path.exists(mask_p) and os.path.exists(lab_p) and outline and cmap):
            print("%-5s skipped: saved files or AI label names missing" % case)
            skipped += 1
            continue
        if not engine_ready:
            eng = a.engine or R.get("engine")
            if eng and eng not in sys.path:
                sys.path.insert(0, eng)
            sys.path.insert(0, HERE)
            engine_ready = True
        import avt_case
        V_img = sitk.ReadImage(mask_p)
        same = lambda p: sitk.Resample(sitk.ReadImage(p), V_img, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
        V = sitk.GetArrayViewFromImage(V_img) > 0
        E = sitk.GetArrayFromImage(same(outline)) > 0
        la = sitk.GetArrayFromImage(same(lab_p))
        sp = np.array(V_img.GetSpacing())[::-1]
        res = avt_case.aorta_tree_scores(np.ascontiguousarray(V), E, la, cmap, sp)
        if res is None:
            print("%-5s skipped: no main arteries in the AI labels" % case)
            skipped += 1
            continue
        res["added_later_from_saved_files"] = True
        R["aorta_tree_only"] = res
        with open(rj, "w", encoding="utf-8") as f:
            json.dump(R, f, indent=1)
        try:
            avt_case.write_text(R, os.path.join(d, "report.txt"))
        except Exception as e:  # noqa: BLE001 - the numbers are in report.json either way
            print("%-5s report.txt not rewritten (%s)" % (case, e))
        print("%-5s aorta tree only %.3f (found %.1f%%); all vessels %.3f; AI main arteries %.3f"
              % (case, res["dice"], 100 * res["found_share"], res["all_vessels_dice"], res["ai_main_arteries_dice"]))
        added += 1
    print("added to %d case(s), skipped %d" % (added, skipped))


if __name__ == "__main__":
    main()
