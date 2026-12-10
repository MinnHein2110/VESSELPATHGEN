# VesselPath

A 3D Slicer add-on (with a pure-Python engine) that turns a real patient CT or MR angiography scan into a
CFD-ready 3D vessel model between two points you pick, plus an estimate of how much blood flows in and out of
each opening.

**Research use only, not for diagnosis.** Geometry comes only from the patient's scan: nothing synthetic is added
and the scan files are never modified.

## What it does

1. **Scan check** – resolution, contrast, noise; which vessel sizes can be measured reliably in each direction.
2. **AI labels (optional, recommended)** – TotalSegmentator marks bones, organs, heart, lungs and the big vessels,
   so VesselPath can measure blood brightness and keep out of enhancing organs.
3. **Find the vessels** – brightness + tube-shape rules from one click in a vessel, calcium kept out of the lumen,
   touching arteries and veins separated, faint thin continuations traced.
4. **3D model** – sub-voxel wall at half-way brightness, volume-preserving smoothing; scanner blur is measured on
   each scan and the wall position corrected for it.
5. **Vessel network** – centrelines, radii (area-equivalent), branch points, names where known, narrowings and
   other findings.
6. **Pick two points → route** – the model is cut along the route: watertight, path ends as openings, side branches
   kept as short real stubs (no extension tubes are added).
7. **Flow** – share and rate of flow for every opening from a tube-network model, with a 5–95% range from the radius
   uncertainty; vessels too small for the scan to measure are flagged.
8. **Export** – STL / VTP per patch, JSON + CSV with the numbers, a plain-text summary.

## Install (Windows)

1. Put the `VesselPath` folder somewhere with space, e.g. `D:\anatomy 3d\VesselPath`.
2. Double-click `VesselPath\SETUP.bat`. It downloads the official 3D Slicer stable build into the folder and installs
   SlicerVMTK, TotalSegmentator, PyTorch and the TotalSegmentator models (10–40 min).
3. Start with `VesselPath\START VesselPath.bat`. In the panel, **Run self-test** should report all checks passed.

The engine also runs without Slicer (needs numpy, scipy, SimpleITK, vtk):

```
python VesselPath/addon/VesselPath/vesselpath/selftest.py
```

## Repository layout

```
VesselPath/
  SETUP.bat, START VesselPath.bat   install / start (Windows)
  README.txt                        user guide and change log
  setup/install_parts.py            setup stage 2 (runs inside Slicer)
  addon/VesselPath/VesselPath.py    the Slicer module (user interface)
  addon/VesselPath/vesselpath/      the engine (pure Python)
datasets/                           accuracy test on the public AVT dataset
  DOWNLOAD AVT DATASET.bat          downloads + checks the AVT scans from figshare
  RUN ACCURACY TEST.bat             runs VesselPath on every case and scores it
  README_ACCURACY_TEST.txt          what the test does and what the numbers mean
```

Not in this repository: 3D Slicer, AI model weights, scans or any patient data, the AVT dataset, test results.

## Accuracy test

`datasets/` runs VesselPath (app defaults, AI labels on, one click in the aorta) on the 56 CT angiograms of the
AVT dataset and compares its geometry with the expert outlines: share of the outlined vessels found, overlap,
missed and extra pieces, wall offset in mm by vessel size (with and without blur correction), and whether the model
is watertight. One report per case plus a summary. The full run was in progress when this repository was created.

## Credits

- [3D Slicer](https://www.slicer.org) and SlicerVMTK
- TotalSegmentator (Wasserthal et al., Radiology: Artificial Intelligence, 2023)
- AVT dataset: Radl et al., "AVT: Multicenter Aortic Vessel Tree CTA Dataset Collection with Ground Truth
  Segmentation Masks", Data in Brief 40, 107801 (2022)

## License

No license has been chosen yet, so all rights are reserved by the author until one is added.
