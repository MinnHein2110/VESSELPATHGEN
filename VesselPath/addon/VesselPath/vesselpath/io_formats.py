"""Find out what a file or folder is, and load it.

Formats are recognised from the file CONTENT (magic bytes / headers), never
from the file name alone, because hospital exports often have no extension.

Supported inputs
  volumes : DICOM (folder, single file, multi-frame, DICOMDIR CDs), NIfTI-1/2
            (.nii/.nii.gz/.hdr+.img), NRRD (.nrrd/.nhdr), MetaImage (.mha/.mhd),
            Analyze 7.5, VTK image (.vti)
  surfaces: STL (binary/ASCII), OBJ, PLY, VTP, legacy VTK
  archives: ZIP (any of the above inside)

Patient identifiers are never stored in plain text: a one-way hash is kept so
that several scans can be checked for "same patient?" without keeping names.
"""
from __future__ import annotations

import gzip
import hashlib
import os
import struct
import tempfile
import zipfile
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

VOLUME_KINDS = {"dicom_file", "nifti", "nrrd", "metaimage", "analyze", "vti"}
SURFACE_KINDS = {"stl", "obj", "ply", "vtp", "vtk_legacy"}

HUMAN_NAMES = {
    "dicom_file": "DICOM",
    "dicom_folder": "DICOM folder",
    "nifti": "NIfTI",
    "nrrd": "NRRD",
    "metaimage": "MetaImage",
    "analyze": "Analyze 7.5",
    "vti": "VTK image",
    "stl": "STL surface",
    "obj": "OBJ surface",
    "ply": "PLY surface",
    "vtp": "VTK PolyData surface",
    "vtk_legacy": "legacy VTK file",
    "zip": "ZIP archive",
    "dicomdir": "DICOMDIR index (hospital CD)",
    "unknown": "unknown",
}


# --------------------------------------------------------------------------
# Content sniffing
# --------------------------------------------------------------------------
def _read_head(path: str, n: int = 2048) -> bytes:
    with open(path, "rb") as f:
        return f.read(n)


def _nifti_kind(head: bytes) -> Optional[str]:
    if len(head) < 348:
        return None
    for endian in ("<", ">"):
        (sizeof_hdr,) = struct.unpack(endian + "i", head[0:4])
        if sizeof_hdr == 348:
            magic = head[344:348]
            if magic in (b"n+1\x00", b"ni1\x00"):
                return "nifti"
            return "analyze"
        if sizeof_hdr == 540 and head[4:8] in (b"n+2\x00", b"ni2\x00"):
            return "nifti"
    return None


def sniff_file(path: str) -> Tuple[str, str]:
    """Return (kind, detail) for one file, judged by its content."""
    try:
        head = _read_head(path)
    except OSError as e:
        return "unknown", f"cannot read: {e}"
    size = os.path.getsize(path)
    name = os.path.basename(path)

    if head[:2] == b"\x1f\x8b":  # gzip
        try:
            with gzip.open(path, "rb") as g:
                inner = g.read(2048)
        except OSError:
            return "unknown", "gzip file that cannot be decompressed"
        k = _nifti_kind(inner)
        if k == "nifti":
            return "nifti", "gzip-compressed NIfTI"
        if inner.startswith(b"NRRD000"):
            return "nrrd", "gzip-compressed NRRD"
        return "unknown", "gzip file of unknown content"
    if head[:4] == b"PK\x03\x04":
        return "zip", "ZIP archive"
    if len(head) >= 132 and head[128:132] == b"DICM":
        if name.upper() == "DICOMDIR":
            return "dicomdir", "DICOMDIR index file"
        return "dicom_file", "DICOM (Part 10)"
    if head.startswith(b"NRRD000"):
        return "nrrd", "NRRD"
    k = _nifti_kind(head)
    if k:
        return k, "NIfTI" if k == "nifti" else "Analyze 7.5 header (orientation is ambiguous)"
    if head.startswith(b"# vtk DataFile"):
        return "vtk_legacy", "legacy VTK"
    if b"<VTKFile" in head[:400]:
        if b"PolyData" in head[:400]:
            return "vtp", "VTK XML PolyData"
        if b"ImageData" in head[:400]:
            return "vti", "VTK XML ImageData"
    if head.startswith(b"ply"):
        return "ply", "PLY"
    text = head.decode("latin-1", errors="replace")
    if "ObjectType" in text and "NDims" in text:
        return "metaimage", "MetaImage header"
    # STL: binary size rule first (binary STL headers may also start with 'solid')
    if size >= 84:
        (ntri,) = struct.unpack("<I", head[80:84])
        if 84 + 50 * ntri == size:
            return "stl", f"binary STL, {ntri} triangles"
    if text.lstrip().lower().startswith("solid") and "facet" in text.lower():
        return "stl", "ASCII STL"
    lines = [l.strip() for l in text.splitlines()[:50] if l.strip()]
    if lines and sum(l.startswith(("v ", "vn ", "vt ", "f ", "#", "o ", "g ", "mtllib")) for l in lines) >= 0.8 * len(lines):
        if any(l.startswith("v ") for l in lines):
            return "obj", "Wavefront OBJ"
    # DICOM without the 128-byte preamble (old exports): try a forced read
    if name.lower().endswith(".dcm") or "." not in name:
        try:
            import pydicom

            ds = pydicom.dcmread(path, stop_before_pixels=True, force=True)
            if getattr(ds, "SOPClassUID", None) is not None or getattr(ds, "Modality", None) is not None:
                return "dicom_file", "DICOM without preamble"
        except Exception:
            pass
    return "unknown", "not a recognised medical image or surface format"


# --------------------------------------------------------------------------
# DICOM series handling
# --------------------------------------------------------------------------
@dataclass
class SeriesInfo:
    series_uid: str
    files: List[str]
    modality: str = ""
    description: str = ""
    image_type: str = ""
    n_slices: int = 0
    rows: int = 0
    cols: int = 0
    pixel_spacing: Tuple[float, float] = (0.0, 0.0)
    slice_thickness: float = 0.0
    slice_spacing: float = 0.0          # from positions (more trustworthy than SliceThickness)
    slice_spacing_uniform: bool = True
    gantry_tilt: float = 0.0
    contrast_agent: str = ""
    kernel: str = ""
    body_part: str = ""
    manufacturer: str = ""
    sequence: str = ""
    study_date: str = ""
    series_time: str = ""
    frame_of_reference: str = ""
    study_uid_hash: str = ""
    patient_hash: str = ""
    multiframe: bool = False
    score: float = 0.0
    reasons: List[str] = field(default_factory=list)
    excluded: bool = False

    def short(self) -> str:
        sp = f"{self.pixel_spacing[0]:.2f}x{self.pixel_spacing[1]:.2f}x{(self.slice_spacing or self.slice_thickness):.2f} mm"
        return f"{self.modality} '{self.description}' - {self.n_slices} slices, {sp}"


def _hash(*parts) -> str:
    s = "|".join(str(p) for p in parts if p is not None)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16] if s else ""


def _f(v, default=0.0) -> float:
    try:
        return float(v)
    except Exception:
        return default


def scan_dicom_files(paths: List[str]) -> List[SeriesInfo]:
    """Group DICOM files into series using their headers (works across subfolders)."""
    import pydicom

    groups: Dict[str, dict] = {}
    for p in paths:
        try:
            ds = pydicom.dcmread(p, stop_before_pixels=True, force=True)
        except Exception:
            continue
        uid = str(getattr(ds, "SeriesInstanceUID", "")) or "unknown-series"
        g = groups.setdefault(uid, {"files": [], "positions": [], "ds": ds})
        g["files"].append(p)
        ipp = getattr(ds, "ImagePositionPatient", None)
        iop = getattr(ds, "ImageOrientationPatient", None)
        if ipp is not None and iop is not None:
            g["positions"].append((p, [float(x) for x in ipp], [float(x) for x in iop]))
    out = []
    for uid, g in groups.items():
        ds = g["ds"]
        si = SeriesInfo(series_uid=uid, files=list(g["files"]))
        si.modality = str(getattr(ds, "Modality", ""))
        si.description = str(getattr(ds, "SeriesDescription", "") or getattr(ds, "ProtocolName", "") or "")
        si.image_type = "\\".join(getattr(ds, "ImageType", []) or [])
        si.rows = int(getattr(ds, "Rows", 0) or 0)
        si.cols = int(getattr(ds, "Columns", 0) or 0)
        ps = getattr(ds, "PixelSpacing", None)
        if ps is not None and len(ps) >= 2:
            si.pixel_spacing = (_f(ps[0]), _f(ps[1]))
        si.slice_thickness = _f(getattr(ds, "SliceThickness", 0.0))
        si.gantry_tilt = _f(getattr(ds, "GantryDetectorTilt", 0.0))
        si.contrast_agent = str(getattr(ds, "ContrastBolusAgent", "") or "")
        si.kernel = str(getattr(ds, "ConvolutionKernel", "") or "")
        si.body_part = str(getattr(ds, "BodyPartExamined", "") or "")
        si.manufacturer = str(getattr(ds, "Manufacturer", "") or "")
        si.sequence = str(getattr(ds, "SequenceName", "") or getattr(ds, "ScanningSequence", "") or "")
        si.study_date = str(getattr(ds, "StudyDate", "") or "")
        si.series_time = str(getattr(ds, "SeriesTime", "") or "")
        si.frame_of_reference = str(getattr(ds, "FrameOfReferenceUID", "") or "")
        si.study_uid_hash = _hash(getattr(ds, "StudyInstanceUID", None))
        si.patient_hash = _hash(getattr(ds, "PatientID", None), getattr(ds, "PatientBirthDate", None))
        nframes = int(getattr(ds, "NumberOfFrames", 1) or 1)
        si.multiframe = nframes > 1
        si.n_slices = nframes if si.multiframe else len(si.files)
        # sort files along the slice normal and measure real slice spacing
        if len(g["positions"]) >= 2:
            iop = np.array(g["positions"][0][2])
            normal = np.cross(iop[:3], iop[3:])
            proj = sorted((float(np.dot(normal, pos)), p) for p, pos, _ in g["positions"])
            si.files = [p for _, p in proj]
            z = np.array([d for d, _ in proj])
            dz = np.diff(z)
            dz = dz[np.abs(dz) > 1e-6]
            if dz.size:
                med = float(np.median(np.abs(dz)))
                si.slice_spacing = med
                si.slice_spacing_uniform = bool(np.all(np.abs(np.abs(dz) - med) < 0.05 * med + 1e-3))
        out.append(si)
    rank_series(out)
    return out


_ANGIO_WORDS = ("cta", "angio", "arterial", "art ", "runoff", "run-off", "tof", "mra", "aorta", "carotid",
                "coronary", "ccta", "willis", "pulmonary", "cerebral", "vessel", "vascular", "bolus")
_NONCONTRAST_WORDS = ("non contrast", "non-contrast", "noncon", "without contrast", "w/o", "native", "pre contrast",
                      "pre-contrast", "plain")
_DERIVED_WORDS = ("mip", "mpr", "3d", "vr ", "volume rendering", "reformat", "curved", "thick", "dose report",
                  "screen save", "scout", "localizer", "topogram", "surview")


def rank_series(series: List[SeriesInfo]) -> List[SeriesInfo]:
    """Score each series for 'how good is this for 3D vessel reconstruction'.

    Every point added or removed is written into ``reasons`` so the user can
    see why one series was preferred.
    """
    for s in series:
        s.score, s.reasons, s.excluded = 0.0, [], False
        desc = (s.description + " " + s.image_type).lower()
        if s.modality not in ("CT", "MR"):
            s.excluded = True
            s.reasons.append(f"modality {s.modality or '?'} is not CT/MR")
            continue
        if "localizer" in desc or s.n_slices < 20:
            s.excluded = True
            s.reasons.append("scout/localizer or too few slices (<20)")
            continue
        if any(w in desc for w in _DERIVED_WORDS):
            s.score -= 30
            s.reasons.append("looks like a derived/reformatted series (MIP/MPR/3D) -30")
        if any(w in desc for w in _ANGIO_WORDS):
            s.score += 25
            s.reasons.append("description mentions angiography/arterial +25")
        if s.contrast_agent:
            s.score += 20
            s.reasons.append(f"DICOM says contrast agent '{s.contrast_agent}' +20")
        if any(w in desc for w in _NONCONTRAST_WORDS):
            s.score -= 25
            s.reasons.append("description says no contrast -25")
        dz = s.slice_spacing or s.slice_thickness
        if dz > 0:
            pts = max(0.0, 20.0 - 10.0 * dz)  # 0.5 mm -> +15, 1 mm -> +10, 2 mm -> 0
            s.score += pts
            s.reasons.append(f"slice spacing {dz:.2f} mm +{pts:.0f}")
        px = max(s.pixel_spacing) if s.pixel_spacing[0] > 0 else 0
        if px > 0:
            pts = max(0.0, 10.0 - 10.0 * px)
            s.score += pts
            s.reasons.append(f"pixel size {px:.2f} mm +{pts:.0f}")
        cov = s.n_slices * (dz or 1.0)
        pts = min(10.0, cov / 50.0)
        s.score += pts
        s.reasons.append(f"covers {cov:.0f} mm along the body +{pts:.0f}")
        if not s.slice_spacing_uniform:
            s.score -= 15
            s.reasons.append("uneven slice spacing (missing slices?) -15")
        if abs(s.gantry_tilt) > 0.01:
            s.score -= 10
            s.reasons.append(f"gantry tilt {s.gantry_tilt:.1f} deg (geometry needs tilt correction) -10")
    series.sort(key=lambda s: (s.excluded, -s.score))
    return series


# --------------------------------------------------------------------------
# Detection of whatever the user gives us
# --------------------------------------------------------------------------
@dataclass
class DetectedItem:
    kind: str                     # one of VOLUME_KINDS | SURFACE_KINDS | 'dicom_series'
    path: str                     # file path (or first file for a DICOM series)
    detail: str
    series: Optional[SeriesInfo] = None

    @property
    def label(self) -> str:
        if self.kind == "dicom_series" and self.series is not None:
            return "DICOM series: " + self.series.short()
        return f"{HUMAN_NAMES.get(self.kind, self.kind)}: {os.path.basename(self.path)} ({self.detail})"


@dataclass
class Detection:
    input_path: str
    items: List[DetectedItem]
    notes: List[str]
    temp_dir: Optional[str] = None

    @property
    def volumes(self):
        return [i for i in self.items if i.kind in VOLUME_KINDS or i.kind == "dicom_series"]

    @property
    def surfaces(self):
        return [i for i in self.items if i.kind in SURFACE_KINDS]


def detect(path: str, max_files: int = 200000) -> Detection:
    """Detect everything usable inside ``path`` (file, folder or ZIP)."""
    notes: List[str] = []
    items: List[DetectedItem] = []
    temp_dir = None
    path = os.path.abspath(path)
    if os.path.isfile(path):
        kind, detail = sniff_file(path)
        if kind == "zip":
            temp_dir = tempfile.mkdtemp(prefix="vesselpath_zip_")
            with zipfile.ZipFile(path) as z:
                for m in z.infolist():  # refuse paths that escape the folder
                    target = os.path.abspath(os.path.join(temp_dir, m.filename))
                    if not target.startswith(os.path.abspath(temp_dir) + os.sep) and target != os.path.abspath(temp_dir):
                        notes.append(f"skipped unsafe path in ZIP: {m.filename}")
                        continue
                    z.extract(m, temp_dir)
            notes.append(f"ZIP extracted to a temporary folder ({len(os.listdir(temp_dir))} top-level entries)")
            sub = detect(temp_dir, max_files)
            sub.notes = notes + sub.notes
            sub.temp_dir = temp_dir
            sub.input_path = path
            return sub
        if kind == "dicom_file":
            folder = os.path.dirname(path)
            notes.append("A single DICOM file was given: the whole folder is scanned for the rest of its series.")
            return detect(folder, max_files)
        if kind == "dicomdir":
            return detect(os.path.dirname(path), max_files)
        if kind in VOLUME_KINDS or kind in SURFACE_KINDS:
            if kind == "metaimage" and path.lower().endswith(".mhd"):
                detail += " (+ separate raw data file)"
            items.append(DetectedItem(kind, path, detail))
        else:
            notes.append(f"{os.path.basename(path)}: {detail}")
        return Detection(path, items, notes)

    dicom_files: List[str] = []
    n = 0
    skipped_raw = set()
    for root, dirs, files in os.walk(path):
        dirs.sort()
        for fn in sorted(files):
            n += 1
            if n > max_files:
                notes.append(f"stopped after {max_files} files")
                break
            fp = os.path.join(root, fn)
            if fn.lower().endswith((".raw", ".img", ".zraw")):
                skipped_raw.add(fp)  # data part of .mhd / .hdr pairs
                continue
            kind, detail = sniff_file(fp)
            if kind == "dicom_file":
                dicom_files.append(fp)
            elif kind in VOLUME_KINDS or kind in SURFACE_KINDS:
                items.append(DetectedItem(kind, fp, detail))
            elif kind == "dicomdir":
                notes.append("DICOMDIR found (hospital CD layout) - the image files themselves are read.")
    if dicom_files:
        series = scan_dicom_files(dicom_files)
        notes.append(f"{len(dicom_files)} DICOM files in {len(series)} series")
        usable = [DetectedItem("dicom_series", s.files[0], s.short(), s) for s in series if not s.excluded]
        unusable = [DetectedItem("dicom_series", s.files[0], s.short(), s) for s in series if s.excluded]
        items[:] = usable + items + unusable          # best-ranked series first (series is already ranked)
    if not items:
        notes.append("Nothing usable found. Expected DICOM, NIfTI, NRRD, MetaImage, Analyze or STL/OBJ/PLY/VTP files.")
    return Detection(path, items, notes)


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def load_volume(item: DetectedItem):
    """Load a volume as a SimpleITK image (intensities as stored: HU for CT)."""
    import SimpleITK as sitk

    warnings: List[str] = []
    if item.kind == "dicom_series":
        s = item.series
        if s.multiframe and len(s.files) == 1:
            img = sitk.ReadImage(s.files[0])
        else:
            reader = sitk.ImageSeriesReader()
            reader.SetFileNames(s.files)
            reader.MetaDataDictionaryArrayUpdateOff()
            img = reader.Execute()
        if not s.slice_spacing_uniform:
            warnings.append("Slice spacing is uneven (missing slices?). Distances along the body may be wrong; "
                            "check the scan or load it with Slicer's DICOM module, which can regularise it.")
        if abs(s.gantry_tilt) > 0.01:
            warnings.append(f"Gantry tilt of {s.gantry_tilt:.1f} degrees: this loader does not correct tilt, so the "
                            "3D shape is sheared. Load the series through Slicer's DICOM module (it corrects tilt).")
    elif item.kind == "vti":
        import vtk
        from vtk.util import numpy_support as ns

        r = vtk.vtkXMLImageDataReader()
        r.SetFileName(item.path)
        r.Update()
        im = r.GetOutput()
        arr = ns.vtk_to_numpy(im.GetPointData().GetScalars()).reshape(im.GetDimensions()[::-1])
        img = sitk.GetImageFromArray(arr)
        img.SetSpacing(im.GetSpacing())
        img.SetOrigin(im.GetOrigin())
        warnings.append("VTK image files carry no patient orientation; LPS axes are assumed.")
    else:
        img = sitk.ReadImage(item.path)
        if item.kind == "analyze":
            warnings.append("Analyze 7.5 files have no reliable orientation; left/right may be flipped.")
    if img.GetDimension() == 4:
        n4 = img.GetSize()[3]
        warnings.append(f"4D image with {n4} time frames: frame 0 is used for anatomy.")
        img = img[:, :, :, 0]
    return img, warnings


def load_surface(item: DetectedItem):
    import vtk

    readers = {"stl": vtk.vtkSTLReader, "obj": vtk.vtkOBJReader, "ply": vtk.vtkPLYReader,
               "vtp": vtk.vtkXMLPolyDataReader, "vtk_legacy": vtk.vtkPolyDataReader}
    r = readers[item.kind]()
    r.SetFileName(item.path)
    r.Update()
    pd = vtk.vtkPolyData()
    pd.DeepCopy(r.GetOutput())
    return pd, ["Surface files do not say which coordinate system they use; it is assumed to match the scan (LPS, mm)."]


def image_summary(img) -> Dict:
    sp = img.GetSpacing()
    sz = img.GetSize()
    return {
        "size_voxels": list(sz),
        "spacing_mm": [round(s, 4) for s in sp],
        "extent_mm": [round(s * n, 1) for s, n in zip(sp, sz)],
        "origin_lps_mm": [round(o, 2) for o in img.GetOrigin()],
        "direction": [round(d, 4) for d in img.GetDirection()],
    }
