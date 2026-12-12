VesselPath accuracy test on the AVT dataset
===========================================

HOW TO RUN
  Double-click "RUN ACCURACY TEST.bat" (in this datasets folder).
  - Keep the laptop plugged in with the lid open. The screen may turn off; the test keeps the laptop awake.
  - You can close the window at any time. Run it again later and it continues; finished cases are kept.
  - Cases run smallest first, so the first results appear quickly.
  - A case that crashes or runs out of memory is written down as "failed" and the test moves on.
    To try the failed ones again later:  "RUN ACCURACY TEST.bat" --retry-failed
  - To run only some cases:  "RUN ACCURACY TEST.bat" --only D18 K9
  - Failed cases, cases not run yet and cases from an older version: double-click "RETRY BIG CASES.bat"
    (see BIG SCANS below)

WHAT IT DOES FOR EACH CASE
  1. Reads the scan and the expert outline (both files are only read, never changed).
     Some KiTS/Rider scans store CT values +1024; this is undone in memory, the file stays as it is.
     (Since 2026-12-11 this is decided by where the fat sits: about -100 in true CT numbers, about +920 when
     shifted. The old rule was fooled by the dark padding outside the scan circle and missed K7 and R14-R18.)
  2. Puts ONE click in the aorta (the deepest point of the expert's aorta) - the same single click you make in
     the app. VesselPath never sees the outline itself.
  3. VesselPath's quick scan check, exactly as the app now does before the AI step: if the CT numbers look
     shifted, or the blood at the click is less than 40 HU brighter than the tissue around it (no contrast dye),
     VesselPath refuses the scan with a plain message. The case is then written down as "refused" (counted
     separately, not in the accuracy figures) - see "AORTA TREE ONLY" SCORE (added 2026-12-12)
  The experts outlined the aorta tree; VesselPath models every connected vessel (about 3 times more volume), so
  a whole-scan overlap counts all of its other vessels as errors. For a comparison closer to how the challenges
  score, each report also gives an "aorta tree only" overlap over the whole scan. The part of VesselPath's model
  that is kept is chosen by a rule fixed in advance, WITHOUT the expert outline: its vessels within 15 mm of what
  the AI labels as main arteries (aorta, brachiocephalic trunk, carotid, subclavian and iliac arteries), minus what
  the AI labels as veins, heart or lungs. The AI's own main-artery labels are scored the same way, for comparison.
  Cases finished before this score existed get it from their saved files (add_aorta_tree_scores.py, run by the
  test automatically when it starts).

SCANS VESSELPATH REFUSES below.
     Then it runs the AI labels (TotalSegmentator, on your GPU) and VesselPath with the app's default settings,
     exactly like the simple panel with "Use the AI labels" ticked: vessels -> 3D model -> network -> blur
     correction. If the full-resolution AI run fails (e.g. not enough GPU memory), it retries in fast mode,
     as the app does; the report says which was used.
     (To test without AI labels instead:  "RUN ACCURACY TEST.bat" --ai off)
  4. Compares VesselPath's geometry with the expert outline.
  No STL or other 3D model file is written. Each case uses about 1 MB of disk (a temporary copy of the scan
  for the AI step is deleted straight away).

WHERE THE RESULTS ARE
  AVT_results\SUMMARY_REPORT.txt   all cases together (rewritten after every case)
  AVT_results\summary.csv          one row per case - opens in Excel
  AVT_results\<group>\<case>\
      report.txt                   plain-English report for this case
      report.json                  every number, for later use
      overview.png                 front + side view: yellow = both agree, red = expert only (missed),
                                   blue = VesselPath only (extra, within 10 mm), grey-blue = other vessels
      vesselpath_mask.nrrd         VesselPath's vessel mask (small) - load it in Slicer next to the scan
      vesselpath.log, run_log.txt  logs
      failed.json                  only if the case failed, with the reason

WHAT THE NUMBERS MEAN
  found            share of the expert-outlined vessel volume that VesselPath also has
  Dice             overlap near the outlined tree (1.0 = identical). Only VesselPath vessels within 10 mm of the
                   outline count; vessels elsewhere are real vessels the outline does not include, so not scored.
  missed stretches pieces of outlined vessel VesselPath did not include (longer than 8 mm, not just a thin wall
                   layer) - usually a branch it did not follow
  extra            VesselPath vessel more than 1.5 mm outside the outline but within 10 mm of it: side branches the
                   outline left out, or leaks into nearby tissue (look at overview.png)
  wall offset      how far VesselPath's wall is from the expert's wall, in mm. + = VesselPath draws the vessel
                   wider, - = narrower. Measured on walls that face sideways, where the outline is sharp (voxel
                   size 0.4-1.4 mm). Up/down-facing walls are reported separately: on 3-5 mm slices the outline is
                   only accurate to about half a slice there.
  radius error     wall offset divided by the vessel radius. Flow share in VesselPath goes with radius squared,
                   so a +5% radius error is roughly +10% flow share.
  before blur correction   the same wall numbers without blur correction, to show what the correction does
  watertight / crossing triangle pairs   whether the 3D model would go straight into a CFD mesher

BIG SCANS (over 60 million voxels) - "RETRY BIG CASES.bat"
  Big scans ran out of memory on a 16 GB laptop with a 4 GB graphics card, so they run in big-scan mode:
  1. Body crop: the scan (and the outline) are cropped to the patient's body + 10 mm. Only air and the scanner
     table are left out; no value is changed. Check: the report counts vessel voxels on the cut sides (should be 0).
  2. AI in memory-sized pieces (every case, not only big ones - and the app does the same, with the same code):
     before the AI starts, VesselPath reads how much memory is free and cuts the scan head-to-foot into pieces
     short enough for it (one piece - the whole scan at once - when it fits, as on a bigger computer). Each piece
     is labelled with extra scan above and below the part that is kept (80 mm, or a third of the piece on each
     side for short pieces), so no kept voxel sits at a cut and the AI always sees the anatomy around it; the
     kept parts are put back together, every slice labelled exactly once. If a piece still runs out of memory,
     the next try uses pieces HALF as long, and again, down to the shortest pieces (20 mm kept + 30 mm extra on
     each side). Only if even the shortest pieces fail does it fall back to the fast AI. Shorter pieces take
     longer (each piece also labels its extra scan) - time is traded for memory. The memory estimate comes from
     this laptop's earlier runs (whole scans of up to about 42 million voxels at 1.5 mm worked); closing other
     programs, or restarting first, means fewer pieces and a faster run.
     Check: the report lists the pieces and where they were cut, and compares accuracy within +-30 mm of the
     cuts with accuracy in the rest of the same scan.
     (This replaces the earlier "3 chunks + seam repair": a fixed 3 chunks was too few when little memory was
     free - R15's AI ran out of memory - and its joins had only 30 mm of overlap.)
  3. The AI runs in its own process, so running out of graphics memory there can no longer crash the case; if the
     full-resolution AI fails it retries in fast mode, as the app does.
  4. VesselPath's network step uses far less memory (no full distance map; the resampling to cube-shaped voxels
     works in slabs) and measures radii much faster (it looks only at the thin slice across each vessel instead
     of every surface point in a ball around it). Same numbers to the last digit. This is VesselPath itself, so
     every case and the app benefit, not just the big ones.
  "RETRY BIG CASES.bat" now simply retries the failed cases, runs the ones not done yet, and runs again every
  case made with an older version. The join check is in every report that used pieces (section 4). The older
  separate seam check (run_seam_check.py, results in AVT_results_seamcheck) can still be run by hand; it is no
  longer part of the .bat.

SCANS VESSELPATH REFUSES
  VesselPath finds the blood channel by its brightness, so it needs contrast dye in the blood (CT angiography)
  or an MR angiography. R14, R15, R16 and R18 are CTs without dye in the blood (blood about 37-41 HU, the same
  as muscle); their outlines were drawn by experts from other knowledge. Earlier, VesselPath "found" 9 and 6.5
  litres of "vessels" in R14 and R18 (it spread through all soft tissue), and R14 ran out of memory. It now stops within seconds
  with a plain message, before the AI step - that is the correct answer for such a scan, and the summary lists
  these cases under REFUSED. The same happens in the app.

RESULTS VERSION 3 (2026-12-11) - every case runs again, once
  Fixes in VesselPath itself (so the app gets them too):
  - Fainter dye in part of the main arteries (e.g. the leg arteries when the scan ran ahead of the dye): the
    wall there is placed half-way to THAT part's own blood brightness, the same half-way rule as everywhere
    else. Example D3: the dye in the iliac arteries fades to about 100 HU (aorta 287 HU); VesselPath missed
    21 ml there, now 4 ml.
  - Crossing triangles: the smoothing of the 3D model could make a few triangles pass through each other (not
    CFD-ready). Those spots are now put back to their unsmoothed position (K16: 104 -> 0).
  - Stops with a plain message for shifted CT numbers, no contrast dye, or a vessel search that spreads into
    more than 4 litres.
  Fixes in this test: the +1024 rule (above), the AI in memory-sized pieces (above).
  Earlier results are kept beside the new ones as report_v2.json / report_v2.txt / overview_v2.png. AI labels
  of a good earlier full-resolution run are re-used (same AI, same scan, so the same labels), which saves time;
  they are made again if the earlier run read the CT numbers differently or used the old 3-chunk method.

LIMITS OF THIS TEST
  - The expert outlines were made semi-automatically on voxels; differences under about 0.5 mm cannot be judged.
  - Only the aorta and its main branches are outlined, so small vessels are not tested.
  - The dataset has no flow measurements, so this tests the geometry only.
  - The expert edge is drawn tight. Averaged over each case, the experts' edge sits where the scan is 61-90%
    of the way from tissue to blood brightness, not at 50% (half-way, the usual physics-based rule that
    VesselPath uses). So VesselPath's walls come out about 0.3-1.4 mm outside the experts' even when both are
    "right" by their own rule. VesselPath is NOT tuned towards the experts' edge (that would only fit this
    dataset); the wall numbers should be read with this in mind.
  - Aortic root: the AI's "heart" label covers the first few cm of the aorta, and VesselPath keeps the heart
    out, so a short stretch next to the heart is missed in some cases ("next to heart" in the reports). Two
    automatic fixes were tried and rejected because they spilled into the heart chambers.
  - "Calcium" in the reports means anything much brighter than the blood touching a vessel: besides calcified
    plaque this includes undiluted dye (heart, pulmonary veins) and dye in the kidneys' urine. It is kept out
    of the vessel (correctly - it is not flowing blood here), but the calcium totals are not plaque volumes.
