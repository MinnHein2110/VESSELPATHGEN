"""VesselPath core engine.

Pure-Python core (numpy / scipy / scikit-image / SimpleITK / VTK / networkx).
Nothing here imports Slicer, so every step can be tested outside Slicer and
run in batch mode.

Hard rule of this package: REAL DATA ONLY.
  * Original scan files are never modified.
  * No synthetic geometry is ever added (no flow extensions, no invented
    vessels, no shape variations).
  * Every derived value records where it came from (``source`` fields).

Coordinate convention: all geometry is in millimetres in the DICOM patient
coordinate system (LPS), the same frame ITK/SimpleITK uses.  The Slicer glue
converts to/from RAS for display only.
"""

__version__ = "0.1.0"
