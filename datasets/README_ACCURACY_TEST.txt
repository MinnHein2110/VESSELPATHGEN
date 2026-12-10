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
  - Big scans that ran out of memory: double-click "RETRY BIG CASES.bat" (see BIG SCANS below)

WHAT IT DOES FOR EACH CASE
  1. Reads the scan and the expert outline (both files are only read, never changed).
     Some KiTS/Rider scans store CT values +1024; this is undone in memory, the file stays as it is.
  2. Puts ONE click in the aorta (the deepest point of the expert's aorta) - the same single click you make in
     the app. VesselPath never sees the outline itself.
  3. Runs the AI labels (TotalSegmentator, on your GPU) and then VesselPath with the app's default settings,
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
  2. AI in 3 chunks: TotalSegmentator cuts the scan head-to-foot into 3 overlapping parts (30 mm overlap) and joins
     them. Seam repair: around each of the 2 joins, a slab of the scan (join +-100 mm) is run through the AI again
     with the join in its middle, and its labels replace the chunked ones within +-30 mm of the join.
     Check: the report says how many labels the repair changed, and compares accuracy within +-30 mm of the joins
     with accuracy in the rest of the same scan.
  3. The AI runs in its own process, so running out of graphics memory there can no longer crash the case; if the
     full-resolution AI fails it retries in fast mode, as the app does.
  4. VesselPath's network step uses far less memory (no full distance map; the resampling to cube-shaped voxels
     works in slabs) and measures radii much faster (it looks only at the thin slice across each vessel instead
     of every surface point in a ball around it). Same numbers to the last digit. This is VesselPath itself, so
     every case and the app benefit, not just the big ones.
  Direct seam check: before retrying, "RETRY BIG CASES.bat" runs the 3 longest finished cases again in big-scan
  mode and compares with their normal run (AI labels, VesselPath's vessel mask, accuracy scores).
  Report: AVT_results_seamcheck\SEAM_CHECK_REPORT.txt

LIMITS OF THIS TEST
  - The expert outlines were made semi-automatically on voxels; differences under about 0.5 mm cannot be judged.
  - Only the aorta and its main branches are outlined, so small vessels are not tested.
  - The dataset has no flow measurements, so this tests the geometry only.
