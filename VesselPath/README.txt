VesselPath - vessel path extraction for CFD (research use, not for diagnosis)
==========================================================================

FOLDER LAYOUT (everything lives in this folder)
  SETUP.bat              1st time only: installs 3D Slicer + SlicerVMTK + TotalSegmentator here
  START VesselPath.bat   starts the program (3D Slicer with the VesselPath panel)
  Slicer\                3D Slicer (created by SETUP.bat)
  addon\VesselPath\      the VesselPath add-on (Claude writes this)
  models\                TotalSegmentator AI model files
  scans\                 put your scans here (DICOM folder, ZIP, NIfTI, NRRD, MHA, ...)
  output\                exported STL / VTP / JSON / CSV files
  setup\logs\            installation logs (Claude can read these)

INSTALL
  1. Double-click SETUP.bat. Windows may ask for permission once.
     It downloads the official 3D Slicer stable build from download.slicer.org,
     installs it into Slicer\, then installs the extensions, PyTorch and the AI models.
     The big download (PyTorch + models) can take 10-40 minutes.
  2. When it says DONE, double-click START VesselPath.bat.

REAL DATA ONLY
  The program never invents or alters geometry: no synthetic vessels, no added
  extension tubes, no shape variations. Your scan files are never modified.

FULL GUIDE (how it works, step by step, files, accuracy, open-source parts)
  https://claude.ai/artifact/16WbwRTLsnzVLVRZ8N28sC

UPDATE 2026-11-30
  - New section 6b "Abnormal-looking places": bulges (aneurysm), side pouches, narrowings,
    calcium, possible clot, split lumen (dissection), interruptions - each with its rule,
    source, numbers and what to check in the scan. Not a diagnosis.
  - Calcium in vessel walls is found and kept OUT of the blood lumen (option in section 3).
  - Fixes from an independent review: centrelines no longer zig-zag (lengths were too long),
    stubs are measured from the parent vessel wall, vessels leaving the scan are recognised,
    smallest diameter covers the whole path, routes that differ only by a tiny loop are
    grouped, unclean side-branch cuts are never applied, thin vessels lying flat in the
    slice plane keep their centrelines.
  - Self-test now has 22 checks; run it once after this update (section 9).

UPDATE 2026-12-01 - simple step-by-step mode
  - VesselPath now opens in a simple mode: only the 3D view and a step panel
    (1 Scan, 2 Vessels, 3 3D model, 4 Check, 5 Path, 6 Dataset), each step with a short
    explanation. Slicer's menus, toolbars and slice views are hidden while you work.
  - "Show full Slicer" (bottom of the panel) brings everything back, with all VesselPath
    options; "<< Back to the simple step-by-step panel" (top of the full panel) returns.
    Slicer itself is not changed - things are only hidden and shown again, and everything
    is shown again when Slicer closes.
  - "Show scan slices" adds the three slice views next to the 3D view.
  - Step 2 "Fix the vessels": Scissors, Islands, Erase and Paint, used in the 3D view.
    Your changes are used when you click "Build 3D model".
  - Long steps show "Working..." and the window keeps responding. Closing the window while
    a step runs is refused (it would lose the work) - close it after the step has finished.
  - Loading a new scan clears the previous scan's results; finding the vessels again clears
    the old 3D model, so nothing out of date is shown.

UPDATE 2026-12-02 - review fixes to the accuracy update
  Keeps the accuracy update (the wall is placed between voxels from the scan's real
  brightness - much better for thin vessels on thick-slice scans) and fixes the
  problems found in the review:
  - Calcium: the blur halo next to calcium is trimmed again (it had been switched off),
    decided spot by spot; a thin branch next to calcium is never cut off. Crumbs left
    by the calcium step are removed.
  - Wall position: a bug pulled every wall about 0.1 mm inward (the vessel's own edge
    voxels were treated as "bright things to keep out"); it was hidden by a second
    effect that widened every vessel. Both fixed: walls sit at the half-way brightness.
  - Painted repairs (Fix the vessels > Paint) stay connected in 3D on thick-slice scans.
  - Thin vessels no longer break into loose beads in the 3D surface (sample scan:
    1017 -> 254 loose bits, 99.96% of the surface in one piece).
  - Big scans: the surface is never made coarser than the scan; very large regions use
    the scan's own grid or the voxel-face method (the surface report says which).
  - "Separate touching arteries and veins": stricter (needs a darker gap - the two
    vessel walls - between them); every separation is listed under the abnormal-looking
    places with its location; it can be switched off (step 2, More vessel options).
  - Thin-vessel finder back to its tuned sensitivity (bright spots are still clamped).
  - Self-test: 29 checks, incl. painted repair, calcium next to a thin branch, and
    artery-vein separation keeping a mislabelled branch and a real fistula joined.
  - The previous versions of the changed files are kept in
    addon\VesselPath\backup_before_2026-12-02_fixes (delete it when you are happy).

UPDATE 2026-12-02 (2) - more accurate vessel walls for blood-flow (CFD) models
  Goal: the 3D model's vessel size as close to the real one as the scan allows, plus an
  honest +/- where the scan cannot be exact. The scan itself is never changed.
  - Scanner blur correction (step 4, on by default): every CT/MR is slightly blurred,
    which pulls curved walls INWARD - vessels a few mm wide came out about 0.1-0.3 mm
    too narrow (25-60% too little flow in a simulation). The blur is now measured in
    each scan on the walls of its biggest vessels and the walls are moved back out
    (at most 0.4 mm). Test tubes on 1.5 mm slices, vessels 3-6 mm wide: error -0.05 to
    -0.29 mm before, -0.07 to +0.04 mm after. Needs one vessel at least 6 mm wide in
    the scan (e.g. the aorta); otherwise the report says it was not applied.
  - A click on a thin vessel no longer makes every vessel too wide: blood brightness
    is then measured in the wider vessel it joins (or you get a warning).
  - Faint vessel ends (step 3, on by default): a vessel whose contrast fades is followed
    further - only from the end of a thin vessel, in its direction, where it is clearly
    brighter than its own surroundings; never across a gap (a blocked vessel stays
    blocked), never into bone, calcium, organs or veins. Every added piece is listed in
    case_info.json (faint_tracing).
  - Size certainty: every vessel segment now says how many voxels it spans ACROSS it
    (thick slices only count for vessels that cross them). Under 3 voxels the size is
    less certain (+/-0.2-0.25 mm) and narrowings there get low confidence.
  - Flow: every inlet/outlet in the export now has +/- on its diameter and a range for
    its share of the flow (each radius varied within its uncertainty).
  - Self-test: 34 checks (new: click on a thin vessel, blur correction, direction-aware
    size certainty, faint end followed, blocked vessel not jumped).

UPDATE 2026-12-02 (3) - safety fixes found in a second review on the real scan
  - Blur correction no longer moves walls where that could fold the surface or go
    into calcium/bone: branch crotches, inner bends and dents, walls next to calcium
    or bone, and walls drawn on voxel faces (faint or painted pieces) stay where they
    are; any triangle that would turn by more than 60 degrees is held back. The
    blur itself is measured only on clean walls (thrombus, plaque and aneurysm
    shoulders made it look larger). Junction radii now follow the corrected walls.
  - Faint vessel ends: judged by the direction where they leave the vessel (curved
    branches are no longer rejected), a piece must join through a bright voxel
    (no 1-voxel dark gap), corner-only steps are filled so thin pieces do not pinch,
    and the network marks segments made this way ("faint continuation (traced)",
    radius +/-0.3 mm).
  - Vessel statistics (pieces, largest piece) are counted after calcium is removed,
    so they add up with the total volume.
  - No more "vtkMassProperties ... VTK_TRIANGLE" warnings in the Slicer log.
  - The +/- shown in step 1, step 4 (clicking a vessel), step 5 and the export now
    use the same direction-aware rule.
  - The self-test can also be started as a plain script; 35 checks.

UPDATE 2026-12-10: memory and speed fix in the network step
  - Measuring each vessel's radius against the 3D surface used to collect the
    neighbours of every centreline point at once. On wide vessels (aorta) that
    took several GB and could make Slicer run out of memory on large scans.
    It now looks them up one point at a time.
  - The nearest-surface lookup used while centring the centrelines now uses all
    CPU cores, so the network step is faster on multi-core computers.
  - Results are identical (largest difference 0.0 on the test phantoms;
    self-test 35/35).
  - Backup of the previous file: addon\VesselPath\backup_before_2026-12-10_memory_fix

UPDATE 2026-12-11 - big scans: much less memory, much faster network step
  - Turning the vessel mask into cube-shaped voxels (the start of the network
    step) now works in slabs and keeps only small arrays. On a large abdominal
    scan (1.3 litres of vessels) this part needed over 6 GB; now 2.2 GB.
  - The distance to the vessel wall is worked out only at the centreline
    points that need it, not for every voxel of the scan (same values).
  - Measuring each vessel's radius against the 3D surface now looks only at
    the surface points in the thin slice across the vessel (found through a
    grid of cells) instead of every surface point in a big ball around each
    centreline point. On that same scan this step took 108 minutes; in our
    test the new code needed 17 minutes on a 2-core machine.
  - Results are identical to the last digit: test phantoms (radii, wall
    coverage, centreline points), 161 vessels of the real scan compared with
    the old code (largest difference 0.0), self-test 35/35.
  - Backup of the previous files: addon\VesselPath\backup_before_2026-12-11_bigscan

UPDATE 2026-12-11 (2) - accuracy fixes found with the AVT test
  - Scans VesselPath cannot use now stop at once with a plain message, instead
    of producing a wrong model (or running out of memory):
      * CT numbers shifted by +1024 (fat reads about +920 instead of -100).
        Load the scan in true Hounsfield units (DICOM does this by itself).
      * No contrast dye in the blood: the blood is less than 40 HU brighter
        than the tissue around it. VesselPath needs a CT angiography or an MR
        angiography. On such a CT it used to spread through all soft tissue
        (6-9 litres of "vessels").
      * A vessel search that spreads into more than 4 litres.
    The first two are checked in a second, at the clicked point, BEFORE the
    slow AI step, and again when the vessels are found. The scan check panel
    also shows "CT numbers: look shifted".
  - Fainter dye in part of the main arteries (for example the leg or neck
    arteries when the scan ran ahead of the dye): the wall there is now placed
    half-way between THAT part's own blood brightness and the tissue - the same
    half-way rule as everywhere else, with the local blood. Measured deep inside
    the AI-labelled main arteries in 15 mm slabs, used only within 2 mm of them,
    never in bone, organs or veins, and only where the dye is still at least
    40 HU above tissue. The panel lists it as a warning. On one test scan (D3)
    this recovered 17 of the 21 ml of iliac artery that was missed.
  - AI labelling in memory-sized pieces: before the AI starts, VesselPath reads
    how much memory is free. If the whole scan fits, it runs at once exactly as
    before. If not, the scan is cut head-to-foot into pieces short enough for
    the free memory; each piece is labelled with 80 mm of extra scan above and
    below the part that is kept (so no kept voxel sits at a cut), and the kept
    parts are put back together - every slice labelled exactly once. If a piece
    still runs out of memory, the next try uses pieces half as long, down to
    the shortest pieces (20 mm kept, 30 mm extra each side). Only if even that
    fails does it switch to the fast AI, as before. Smaller pieces take longer;
    the AI panel says when pieces were used. (The accuracy test uses the same
    code.)
  - Crossing triangles: smoothing the 3D model could push a few triangles
    through each other (a CFD mesher rejects that). The corners of such
    triangles are now put back to their unsmoothed position, after smoothing
    and again after the blur correction (one test scan: 104 -> 0).
  - Less memory in the vessel search: it no longer builds a full distance map
    for the thin-vessel step (one neighbourhood test decides exactly the
    same), and it frees its large working arrays as soon as they are done. On
    one test scan its peak fell from 3.1 to 2.3 GB; results identical.
  - Self-test: 36 checks (new: dye fading along an artery keeps the right
    radius). The test phantoms give the same numbers as before.
  - Backup of the previous files: addon\VesselPath\backup_before_2026-12-11_accuracy
