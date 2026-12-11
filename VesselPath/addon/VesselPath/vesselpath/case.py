"""One patient case: scan -> vessels -> 3D model + network -> flow -> names -> paths.

Used by the Slicer panel and by batch scripts.  State is saved in the case
folder so work can be resumed.  The original scan files are never modified.
"""
from __future__ import annotations

import json
import os
import time
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from . import centerline, cut, dataset, export, findings, flow, naming, scancheck, segment, surface
from .graph import VesselGraph


class Case:
    def __init__(self, folder: str, progress: Optional[Callable[[str], None]] = None):
        self.folder = folder
        os.makedirs(folder, exist_ok=True)
        self.say = progress or (lambda m: None)
        self.image = None
        self.modality = None
        self.series = None
        self.source = ""
        self.labels = None
        self.class_map: Dict[int, str] = {}
        self.seg = None
        self.mask = None
        self.surface = None
        self.surface_report: Dict = {}
        self.graph: Optional[VesselGraph] = None
        self.flow_report: Dict = {}
        self.blur_report: Dict = {}
        self.check: Dict = {}
        self.user_names: List[Dict] = []
        self.surface_from_input = False
        self.labels_fast = False
        self.findings: Dict = {}
        self.log: List[str] = []
        names_file = os.path.join(folder, "user_names.json")
        if os.path.exists(names_file):
            with open(names_file, encoding="utf-8") as f:
                self.user_names = json.load(f)

    def _log(self, msg):
        line = time.strftime("%H:%M:%S ") + msg
        self.log.append(line)
        self.say(msg)
        with open(os.path.join(self.folder, "vesselpath.log"), "a", encoding="utf-8") as f:
            f.write(line + "\n")

    # ------------------------------------------------------------------ inputs
    def set_image(self, img, modality: Optional[str] = None, series=None, source: str = ""):
        import SimpleITK as sitk

        self.image = img
        self.series = series
        self.source = source
        arr = sitk.GetArrayViewFromImage(img)
        self.modality = modality or (series.modality if series is not None and getattr(series, "modality", "") in ("CT", "MR")
                                     else scancheck.guess_modality(arr))
        self._log(f"scan set: {source} | {self.modality} | size {img.GetSize()} | spacing {tuple(round(s, 3) for s in img.GetSpacing())}")

    def set_surface_input(self, pd, spacing: Optional[float] = None):
        """Use an existing 3D vessel model (STL/OBJ/PLY/VTP) instead of a scan.

        The model itself is kept as THE surface (its geometry is not changed).  It is also turned into a fine voxel
        grid only to find centrelines."""
        import SimpleITK as sitk
        import vtk
        from vtk.util import numpy_support as ns

        pd = surface.clean_and_orient(pd)
        b = np.array(pd.GetBounds()).reshape(3, 2)
        size_mm = b[:, 1] - b[:, 0]
        if spacing is None:
            spacing = max(0.2, float((np.prod(size_mm + 4) / 120e6) ** (1 / 3)))
        origin = b[:, 0] - 2 * spacing
        dims = np.ceil((size_mm + 4 * spacing) / spacing).astype(int) + 1
        im = vtk.vtkImageData()
        im.SetSpacing(spacing, spacing, spacing)
        im.SetOrigin(*origin)
        im.SetDimensions(*[int(d) for d in dims])
        im.AllocateScalars(vtk.VTK_UNSIGNED_CHAR, 1)
        im.GetPointData().GetScalars().Fill(1)
        st = vtk.vtkPolyDataToImageStencil()
        st.SetInputData(pd)
        st.SetOutputOrigin(*origin)
        st.SetOutputSpacing(spacing, spacing, spacing)
        st.SetOutputWholeExtent(im.GetExtent())
        st.Update()
        sten = vtk.vtkImageStencil()
        sten.SetInputData(im)
        sten.SetStencilConnection(st.GetOutputPort())
        sten.ReverseStencilOff()
        sten.SetBackgroundValue(0)
        sten.Update()
        arr = ns.vtk_to_numpy(sten.GetOutput().GetPointData().GetScalars()).reshape(dims[::-1])
        mask = sitk.GetImageFromArray(arr.astype(np.uint8))
        mask.SetSpacing((spacing,) * 3)
        mask.SetOrigin(tuple(float(v) for v in origin))
        self.image = sitk.Cast(mask, sitk.sitkInt16) * 1000
        self.modality = "model"
        self.source = "3D model file"
        self.mask = mask
        self.surface = pd
        self.surface_from_input = True
        self.surface_report = surface.surface_report(pd)
        self.check = {"verdict": "3D model input", "items": [], "verdict_reasons": []}
        self._log(f"3D model loaded: {self.surface_report}; voxel grid {spacing:.2f} mm for centrelines only")

    def set_labels(self, label_img, class_map: Dict[int, str], fast: bool = False):
        self.labels = label_img
        self.class_map = {int(k): v for k, v in class_map.items()}
        self.labels_fast = bool(fast)
        self._log(f"AI labels set: {len(self.class_map)} classes" + (" (fast 3 mm mode: coarse outlines)" if fast else ""))

    def scan_meta(self) -> Dict:
        img = self.image
        m = {"modality": self.modality, "spacing_mm": [round(s, 4) for s in img.GetSpacing()],
             "size_voxels": list(img.GetSize()), "source_format": self.source}
        if self.series is not None:
            m.update({"series_description": self.series.description, "slice_thickness_mm": self.series.slice_thickness,
                      "kernel": self.series.kernel, "manufacturer": self.series.manufacturer,
                      "contrast_agent": self.series.contrast_agent})
        if self.check:
            m["scan_check_verdict"] = self.check.get("verdict")
        return m

    def run_scan_check(self) -> Dict:
        import SimpleITK as sitk

        if getattr(self, "surface_from_input", False):
            return self.check

        lab = sitk.GetArrayViewFromImage(self.labels) if self.labels is not None else None
        self.check = scancheck.scan_check(self.image, self.modality, self.series, lab, self.class_map or None)
        self._log(f"scan check: {self.check['verdict']}")
        return self.check

    # ------------------------------------------------------------------ vessels
    def find_vessels(self, seeds: Optional[Sequence[Sequence[float]]] = None, detail: str = "max", keep: str = "connected",
                     min_component_voxels: int = 20, exclude_heart: bool = True, bone_margin_mm: float = 1.0,
                     calcium: str = "wall", separate_artery_vein: bool = True, trace_faint: bool = True):
        import SimpleITK as sitk

        masks = None
        if self.labels is not None:
            lab = sitk.GetArrayViewFromImage(self.labels)
            img_arr = sitk.GetArrayViewFromImage(self.image) if self.image is not None else None
            masks, info = naming.masks_from_labels(np.asarray(lab), self.class_map, exclude_heart, image_arr=img_arr)
            self._log(f"using AI labels: {info}")
        self.seg = segment.segment_vessels(self.image, self.modality, list(seeds or []), masks, detail, keep,
                                           min_component_voxels, use_bone_heuristic=(masks is None),
                                           bone_margin_mm=bone_margin_mm, calcium=calcium,
                                           separate_artery_vein=separate_artery_vein, trace_faint=trace_faint,
                                           progress=self._log)
        self.mask = self.seg.mask
        self._log(f"vessels found: {self.seg.stats}")
        return self.seg

    def set_mask(self, mask_img):
        """Use an edited vessel mask (e.g. after fixing leaks in Segment Editor)."""
        self.mask = mask_img
        self._log("vessel mask replaced by the edited version")

    def build_model(self, smoothing_iterations: int = 20, blur_correction: bool = True):
        from_input = getattr(self, "surface_from_input", False)
        if from_input:
            self._log("using your 3D model as the surface (unchanged)")
        else:
            self._log("building 3D surface")
            thr = self.seg.threshold if self.seg is not None else None
            low_thr = self.seg.low_threshold if self.seg is not None else None
            ez = getattr(self.seg, "edge_zones", None) if self.seg is not None else None
            # (an edited mask keeps the zones: they only say where the dye is fainter, not where the vessels are)
            self.surface, self.surface_report = surface.mask_to_surface(
                self.mask, smoothing_iterations, image=self.image, threshold=thr, low_threshold=low_thr,
                edge_zones=ez, zone_thresholds=getattr(self.seg, "edge_zone_thresholds", None) if ez is not None else None
            )
            self._log(f"surface: {self.surface_report}")
        self.graph = centerline.build_graph(self.mask, surface=self.surface, progress=self._log)
        corrected = False
        if from_input or self.image is None or self.modality == "model":
            self.blur_report = {"applied": False, "reason": "3D model input: there is no scan to measure blur in"}
        elif not blur_correction:
            self.blur_report = {"applied": False, "reason": "switched off"}
        else:
            self._log("measuring the scanner blur and moving the walls back out where blur pulled them in")
            sg = self.seg
            surf2, self.blur_report = surface.correct_for_blur(
                self.surface, self.image, self.graph,
                threshold=None if sg is None else sg.threshold, tissue=None if sg is None else sg.tissue,
                avoid_mask=None if sg is None else (getattr(sg, "wall_avoid_mask", None) or sg.calcium_mask),
                edge_zones=None if sg is None else getattr(sg, "edge_zones", None),
                zone_thresholds=None if sg is None else getattr(sg, "edge_zone_thresholds", None))
            if self.blur_report.get("applied"):
                surf2, fix = surface.uncross_moved_walls(self.surface, surf2)
                if fix is not None:
                    self.blur_report["crossing_fix"] = fix
                self.surface, corrected = surf2, True          # (the network's radii were raised with the walls)
                self.surface_report = dict(self.surface_report or {}, **surface.surface_report(self.surface))
                b_ = self.blur_report["blur"]
                self._log(f"scanner blur {b_['sigma_inplane_mm']} mm in-plane, {b_['sigma_slice_mm']} mm across slices; "
                          f"walls moved out by median {self.blur_report['wall_moved_outward_mm']['median']} mm "
                          f"(max {self.blur_report['wall_moved_outward_mm']['max']} mm)")
            else:
                self._log(f"blur correction not applied: {self.blur_report.get('reason')}")
        if isinstance(self.surface_report, dict):
            self.surface_report["blur_correction"] = {k: v for k, v in self.blur_report.items() if k != "rule"}
        self.graph.meta["blur_correction"] = dict(self.blur_report)
        res = centerline.annotate_resolution(self.graph, None if from_input else self.image, blur_corrected=corrected)
        if self.seg is not None and getattr(self.seg, "faint_voxels_lps", None) is not None and self.image is not None:
            nf = centerline.mark_faint_segments(self.graph, self.seg.faint_voxels_lps, float(max(self.image.GetSpacing())))
            if res is not None:
                res["segments_from_faint_tracing"] = nf
        if res:
            self._log(f"{res['segments_under_3_voxels_across']} of {res['of']} segments are under 3 voxels across "
                      "(their size is less certain)")
        self._log(f"network: {self.graph.summary()}")
        self.name_vessels()
        return self.graph

    def name_vessels(self):
        g = self.graph
        if self.labels is not None:
            bright = naming.vessel_class_brightness(self.image, self.labels, self.class_map)
            thr = self.seg.threshold if self.seg is not None else None
            naming.label_edges(g, self.labels, self.class_map, class_brightness=bright, lumen_threshold=thr)
            if g.meta.get("vessels_without_contrast"):
                self._log("not filled with contrast in this scan (cannot appear in the model): "
                          + ", ".join(g.meta["vessels_without_contrast"]))
            naming.propagate_systems(g)
        if self.user_names:
            naming.apply_user_names(g, self.user_names)
        naming.assign_ids(g)

    def set_user_name(self, edge_id: int, name: str, system: Optional[str] = None):
        e = self.graph.edges[edge_id]
        e.name, e.name_source, e.name_reason, e.name_confirmed = name, "user", "named / confirmed by you", True
        if system:
            e.system, e.system_source = system, "user"
        self.user_names = [u for u in self.user_names
                           if np.linalg.norm(np.asarray(u["mid"]) - e.pts[len(e.pts) // 2]) > 3.0]
        self.user_names.append({"mid": e.pts[len(e.pts) // 2].round(3).tolist(), "name": name, "system": system})
        with open(os.path.join(self.folder, "user_names.json"), "w", encoding="utf-8") as f:
            json.dump(self.user_names, f, indent=1)

    # ------------------------------------------------------------------ flow
    def heart_hint(self):
        """Where is the heart? (from AI labels, else from which body regions the scan covers)."""
        import SimpleITK as sitk

        if self.labels is not None and self.class_map:
            lab = sitk.GetArrayViewFromImage(self.labels)
            hid = [k for k, v in self.class_map.items() if v in naming.HEART_CLASSES]
            hm = np.isin(lab, hid) if hid else None
            if hm is not None and hm.sum() > 1000:
                kji = np.argwhere(hm).mean(axis=0)
                p = self.labels.TransformContinuousIndexToPhysicalPoint([float(kji[2]), float(kji[1]), float(kji[0])])
                return np.array(p), "heart centre from the AI labels"
            present = set(self.class_map[int(k)] for k in np.unique(lab) if int(k) in self.class_map)
            below = any(any(w in c for w in ("liver", "kidney", "hip_", "femur", "sacrum", "urinary_bladder")) for c in present)
            above = any(any(w in c for w in ("brain", "skull", "thyroid")) for c in present)
            # LPS: +z points toward the head
            if below and not above:
                return ("direction", (0.0, 0.0, 1.0)), "heart is above this scan (abdomen/pelvis/legs seen)"
            if above and not below:
                return ("direction", (0.0, 0.0, -1.0)), "heart is below this scan (head/neck seen)"
        return None, ""

    def estimate_flow(self, inflow_points_lps: Optional[Sequence[Sequence[float]]] = None, kind: str = "artery",
                      exponent: float = 2.0, total_inflow_ml_s: Optional[float] = None):
        g = self.graph
        nodes = []
        comps = g.components()
        for p in inflow_points_lps or []:
            eid, k, d = g.nearest(p)            # the vessel piece you clicked on...
            comp = next(c for c in comps if g.edges[eid].a in c)
            ends = [n for n in comp if g.nodes[n].kind == "end"]
            if ends:                             # ...and its vessel end nearest to the click
                nodes.append(min(ends, key=lambda n: np.linalg.norm(g.nodes[n].pos - np.asarray(p))))
        hint, src = self.heart_hint()
        self.flow_report = flow.infer_flow(g, nodes or None, kind, exponent, total_inflow_ml_s, hint, src)
        fixed = sorted({int(n) for pc in self.flow_report["pieces"] for n in pc.get("inflow_nodes", [])})
        rng_rep = flow.flow_ranges(g, nodes or None, kind, exponent, total_inflow_ml_s, hint, src,
                                   fixed_inflow_nodes=fixed or None)
        if rng_rep:
            self.flow_report["share_ranges"] = rng_rep
        self.flow_report["heart_hint"] = src
        if self.labels is not None:  # names that need flow (what a branch feeds), then refresh IDs
            n = naming.anatomy_rules(g, self.labels, self.class_map)
            if n:
                self._log(f"{n} branch(es) named by anatomy rules (organ they lead to)")
            naming.assign_ids(g)
        n_auto = sum(1 for pc in self.flow_report["pieces"] if pc["auto"])
        self._log(f"flow estimated for {len(self.flow_report['pieces'])} piece(s) ({n_auto} with an automatic inflow guess; {src or 'no heart position'})")
        return self.flow_report

    # ------------------------------------------------------------------ abnormal-looking places
    def find_abnormalities(self) -> Dict:
        """Bulges, side pouches, narrowings, calcium, possible clot, split lumen, interruptions (see findings.py)."""
        self.findings = findings.find_all(self.graph, self.surface, self.seg, self.image, self.labels, self.class_map,
                                          self.labels_fast, self.image.GetSpacing() if self.image is not None else None)
        with open(os.path.join(self.folder, "findings.json"), "w", encoding="utf-8") as f:
            json.dump(self.findings, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
        sm = self.findings.get("summary", {})
        self._log("abnormal-looking places: " + (", ".join(f"{v} {k}" for k, v in sm.items()) or "none found"))
        return self.findings

    # ------------------------------------------------------------------ paths
    def find_routes(self, p_start, p_end, max_routes: int = 20, avoid: Sequence[str] = ("heart",)):
        rs = self.graph.find_routes(p_start, p_end, max_routes=max_routes, exclude_flags=avoid)
        self._log(f"routes: {rs.message}")
        return rs

    def make_domain(self, route, stub_mm: float = 1.0, stub_boundary: str = "wall", per_branch=None):
        d = cut.extract_domain(self.graph, self.surface, route, stub_mm, stub_boundary, per_branch)
        self._log(f"domain: ok={d.checks.get('ok')} problems={d.checks.get('problems')}")
        return d

    def export(self, domain, name: str, out_dir: Optional[str] = None):
        out = out_dir or os.path.join(self.folder, "paths", name)
        on = findings.findings_on_route(self.findings, domain.route, self.graph) if self.findings else []
        extra = {"abnormal_findings_on_this_path": on, "abnormality_summary": findings.route_abnormality_summary(on),
                 "abnormal_findings_checked": bool(self.findings)}
        res = export.export_domain(domain, self.graph, out, name, self.scan_meta(), extra=extra)
        self._log(f"exported {len(res['files'])} files to {out}")
        return res

    def make_dataset(self, settings: "dataset.DatasetSettings", out_dir: Optional[str] = None):
        out = out_dir or os.path.join(self.folder, "dataset_" + time.strftime("%Y%m%d_%H%M%S"))
        return dataset.generate(self.graph, self.surface, out, settings, self.scan_meta(), progress=self._log,
                                findings=self.findings or None)

    # ------------------------------------------------------------------ save / load
    def save(self):
        import SimpleITK as sitk
        import vtk

        if self.mask is not None:
            sitk.WriteImage(self.mask, os.path.join(self.folder, "vessel_mask.nrrd"), True)
        if self.seg is not None and self.seg.calcium_mask is not None:
            sitk.WriteImage(self.seg.calcium_mask, os.path.join(self.folder, "calcium_mask.nrrd"), True)
        if self.surface is not None:
            w = vtk.vtkXMLPolyDataWriter()
            w.SetFileName(os.path.join(self.folder, "vessel_surface.vtp"))
            w.SetInputData(self.surface)
            w.Write()
        if self.graph is not None:
            self.graph.save(os.path.join(self.folder, "vessel_network.json"))
        with open(os.path.join(self.folder, "case_info.json"), "w", encoding="utf-8") as f:
            json.dump({"scan": self.scan_meta() if self.image is not None else {}, "scan_check": self.check,
                       "segmentation": None if self.seg is None else
                       {"blood": self.seg.blood, "tissue": self.seg.tissue, "threshold": self.seg.threshold,
                        "low_threshold": self.seg.low_threshold, "sources": self.seg.sources,
                        "warnings": self.seg.warnings, "stats": self.seg.stats,
                        "calcium": self.seg.calcium_info, "calcium_spots": self.seg.calcium_spots,
                        "separate_tube_pieces_not_kept": self.seg.unkept_tubes,
                        "artery_vein_contacts_cut": self.seg.artery_vein_cuts,
                        "faint_tracing": self.seg.faint_traced},
                       "surface": self.surface_report, "network": self.graph.summary() if self.graph else {},
                       "resolution": self.graph.meta.get("resolution") if self.graph else None,
                       "flow": self.flow_report, "abnormal_findings_summary": (self.findings or {}).get("summary")},
                      f, indent=2, default=str)
