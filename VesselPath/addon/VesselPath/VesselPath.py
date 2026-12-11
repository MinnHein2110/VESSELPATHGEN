"""VesselPath - 3D Slicer panel.

Scan -> AI labels -> vessels -> 3D model + network -> flow -> names -> path (2 clicks) -> CFD domain -> export,
plus the random REAL-path dataset generator.  The engine lives in the `vesselpath` package next to this file.
Real data only: nothing synthetic is ever added to the geometry.
"""
import json
import os
import sys
import time
import traceback

import ctk
import numpy as np
import qt
import slicer
import vtk
from slicer.ScriptedLoadableModule import ScriptedLoadableModule, ScriptedLoadableModuleLogic, ScriptedLoadableModuleWidget

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

ROOT = os.environ.get("VESSELPATH_ROOT") or os.path.abspath(os.path.join(_HERE, "..", ".."))
OUTPUT = os.path.join(ROOT, "output")
SYSTEM_CODES = {"unknown": 0, "systemic artery": 1, "systemic vein": 2, "pulmonary artery": 3, "pulmonary vein": 4,
                "portal vein": 5, "heart": 6}
SYSTEM_COLORS = {0: (0.6, 0.6, 0.6), 1: (0.85, 0.1, 0.1), 2: (0.15, 0.35, 0.95), 3: (0.6, 0.1, 0.8),
                 4: (0.1, 0.7, 0.9), 5: (0.1, 0.65, 0.3), 6: (0.95, 0.6, 0.1)}


def _ras(p):
    return np.array([-p[0], -p[1], p[2]], float)


def _lps(p):
    return np.array([-p[0], -p[1], p[2]], float)


def _to_ras_polydata(pd):
    tf = vtk.vtkTransform()
    tf.Scale(-1, -1, 1)
    f = vtk.vtkTransformPolyDataFilter()
    f.SetInputData(pd)
    f.SetTransform(tf)
    f.Update()
    out = vtk.vtkPolyData()
    out.DeepCopy(f.GetOutput())
    return out


def sitk_to_label(img, name):
    import sitkUtils

    return sitkUtils.PushVolumeToSlicer(img, None, name, "vtkMRMLLabelMapVolumeNode")


def _log_error(where, exc):
    os.makedirs(OUTPUT, exist_ok=True)
    with open(os.path.join(OUTPUT, "vesselpath_errors.log"), "a", encoding="utf-8") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + where + "\n" + "".join(traceback.format_exception(exc)) + "\n")


class _CloseGuard(qt.QObject):
    """While a step is running, closing the window would cut the calculation in half and lose the work:
    the close is refused and the user is asked to wait."""

    def eventFilter(self, obj, event):
        try:
            w = getattr(self, "widget", None)
            if w is not None and getattr(w, "_busy", False) and event.type() == qt.QEvent.Close:
                event.ignore()
                w._note_close_blocked()
                return True
        except Exception:
            pass
        return False


class VesselPath(ScriptedLoadableModule):
    def __init__(self, parent):
        ScriptedLoadableModule.__init__(self, parent)
        self.parent.title = "VesselPath"
        self.parent.categories = ["Vascular Modeling Toolkit"]
        self.parent.dependencies = []
        self.parent.contributors = ["Built with Claude (Anthropic)"]
        self.parent.helpText = (
            "Load any scan, find every visible vessel, pick two points, get the vessel path between them as a "
            "closed CFD domain with side-branch stubs, flow direction estimates and vessel names with their sources. "
            "Also generates datasets of random REAL vessel paths. Research use only, not for diagnosis.")
        self.parent.acknowledgementText = ("Uses 3D Slicer, SimpleITK, VTK, scikit-image, NetworkX and TotalSegmentator "
                                           "(Wasserthal et al., Radiology: AI 2023).")


class VesselPathWidget(ScriptedLoadableModuleWidget):
    # ------------------------------------------------------------------ UI helpers
    def _section(self, title, collapsed=True):
        b = ctk.ctkCollapsibleButton()
        b.text = title
        b.collapsed = collapsed
        self.layout.addWidget(b)
        f = qt.QFormLayout(b)
        return f

    def _button(self, text, slot, tip=""):
        b = qt.QPushButton(text)
        b.toolTip = tip
        b.clicked.connect(slot)
        return b

    def _dspin(self, lo, hi, val, step=0.1, dec=2, suffix=""):
        s = qt.QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setDecimals(dec)
        s.setSingleStep(step)
        s.setValue(val)
        if suffix:
            s.setSuffix(suffix)
        return s

    def _table_setup(self, t):
        t.setSelectionBehavior(qt.QAbstractItemView.SelectRows)
        t.setSelectionMode(qt.QAbstractItemView.SingleSelection)
        t.setEditTriggers(qt.QAbstractItemView.NoEditTriggers)

    def _ispin(self, lo, hi, val):
        s = qt.QSpinBox()
        s.setRange(lo, hi)
        s.setValue(val)
        return s

    def _text(self, h=90):
        t = qt.QTextBrowser()
        t.setMinimumHeight(h)
        t.setOpenExternalLinks(True)
        return t

    def _placer(self, node_name, single=True, color=(1, 1, 0)):
        node = slicer.mrmlScene.GetFirstNodeByName(node_name)
        if node is None:
            node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", node_name)
            node.CreateDefaultDisplayNodes()
            node.GetDisplayNode().SetSelectedColor(*color)
            node.GetDisplayNode().SetGlyphScale(2.5)
            if single:  # keep only the newest point
                node.AddObserver(slicer.vtkMRMLMarkupsNode.PointPositionDefinedEvent,
                                 lambda caller, ev: self._keep_last(caller))
        w = slicer.qSlicerMarkupsPlaceWidget()
        w.setMRMLScene(slicer.mrmlScene)
        w.setCurrentNode(node)
        w.buttonsVisible = False
        w.placeButton().show()
        w.deleteButton().show()
        w.placeMultipleMarkups = (slicer.qSlicerMarkupsPlaceWidget.ForcePlaceSingleMarkup if single
                                  else slicer.qSlicerMarkupsPlaceWidget.ForcePlaceMultipleMarkups)
        return w, node

    def _keep_last(self, node):
        n = node.GetNumberOfControlPoints()
        for i in range(n - 2, -1, -1):
            node.RemoveNthControlPoint(i)

    def _points_lps(self, node):
        out = []
        for i in range(node.GetNumberOfControlPoints()):
            p = [0.0, 0.0, 0.0]
            node.GetNthControlPointPositionWorld(i, p)
            out.append(_lps(p))
        return out

    def _say(self, msg):
        slicer.util.showStatusMessage(msg, 4000)
        self.status.setText(msg)
        if getattr(self, "sStatus", None) is not None:
            self.sStatus.setText(msg)
        slicer.app.processEvents()

    def _note_close_blocked(self):
        msg = "Still working - please wait until this step has finished, then close the window."
        try:
            slicer.util.showStatusMessage(msg, 6000)
            if getattr(self, "sStatus", None) is not None:
                self.sStatus.setText(msg)
            self.status.setText(msg)
        except Exception:
            pass

    def _set_busy(self, on, title=""):
        self._busy = bool(on)
        for w in (getattr(self, "sContent", None), getattr(self, "sFooter", None), getattr(self, "classicWidget", None)):
            if w is not None:
                w.setEnabled(not on)
        if getattr(self, "sBusy", None) is not None:
            self.sBusy.visible = on
            self.sWait.visible = on
            if on:
                self.sWait.setText(f"Working: {title}... This can take a few minutes. If Windows says "
                                   "'Not Responding', just wait - do not close the window.")
        slicer.app.processEvents()

    def _run(self, title, fn):
        """Run a step with a wait cursor; show errors in plain words; log them for Claude."""
        qt.QApplication.setOverrideCursor(qt.Qt.WaitCursor)
        self._set_busy(True, title)
        try:
            self._say(title + "...")
            fn()
            self._say(title + ": done")
        except Exception as e:
            _log_error(title, e)
            traceback.print_exc()
            slicer.util.errorDisplay(f"{title} failed:\n{e}\n\n(Details were saved to output\\vesselpath_errors.log)")
        finally:
            self._set_busy(False)
            qt.QApplication.restoreOverrideCursor()

    # ------------------------------------------------------------------ setup
    def setup(self):
        ScriptedLoadableModuleWidget.setup(self)
        self.logic = VesselPathLogic()
        self.case = None
        self.volumeNode = None
        self.detection = None
        self.routes = []
        self.domain = None
        self.review_ids = []
        self.review_pos = -1
        self.models = {}
        self._inspected = None
        self._step = 0
        self._done = set()
        self.sEditor = None
        self._busy = False
        self._simple = False
        self._hiddenBars = None
        self._prevLayout = None
        self._fixHidden = []
        self._sFindIds = []
        self._guard = None
        try:
            self._guard = _CloseGuard()
            self._guard.widget = self
            slicer.util.mainWindow().installEventFilter(self._guard)
        except Exception:
            self._guard = None
        try:
            from vesselpath import heartbeat

            heartbeat.set_callback(slicer.app.processEvents)   # long calculations keep the window alive
        except Exception:
            pass
        self._outerLayout = self.layout
        self.classicWidget = qt.QWidget()
        _cl = qt.QVBoxLayout(self.classicWidget)
        _cl.setContentsMargins(0, 0, 0, 0)
        self.layout = _cl                     # the full (classic) panel is built into its own container

        self.layout.addWidget(self._button("<< Back to the simple step-by-step panel", lambda: self._set_mode(True),
                                           "Hides Slicer's menus, toolbars and slice views again"))
        intro = qt.QLabel("Real data only: geometry comes from your scan. Flow directions are ESTIMATES from anatomy.")
        intro.wordWrap = True
        self.layout.addWidget(intro)
        self.status = qt.QLabel("")
        self.status.wordWrap = True
        self.layout.addWidget(self.status)

        # 1. scan
        f = self._section("1. Load scan (any format)", collapsed=False)
        row = qt.QHBoxLayout()
        row.addWidget(self._button("Load file / ZIP...", self.onLoadFile,
                                   "DICOM file, ZIP, NIfTI (.nii/.nii.gz), NRRD, MHA/MHD, Analyze, or an STL/OBJ/PLY/VTP model"))
        row.addWidget(self._button("Load folder (DICOM / CD)...", self.onLoadFolder, "a folder of DICOM files, e.g. a hospital CD"))
        f.addRow(row)
        self.seriesCombo = qt.QComboBox()
        self.seriesCombo.toolTip = "When a folder has several series, the best one for vessels is listed first."
        f.addRow("Series:", self.seriesCombo)
        f.addRow(self._button("Use this series", self.onUseSeries))
        self.volumeSelector = slicer.qMRMLNodeComboBox()
        self.volumeSelector.nodeTypes = ["vtkMRMLScalarVolumeNode"]
        self.volumeSelector.noneEnabled = True
        self.volumeSelector.addEnabled = False
        self.volumeSelector.removeEnabled = False
        self.volumeSelector.setMRMLScene(slicer.mrmlScene)
        f.addRow("Or a loaded volume:", self.volumeSelector)
        f.addRow(self._button("Use selected volume", self.onUseVolume))
        self.scanText = self._text(140)
        f.addRow(self.scanText)

        # 2. AI labels
        f = self._section("2. AI labels (TotalSegmentator) - bones, organs, major vessel names")
        self.aiFast = qt.QCheckBox("Fast mode (3 mm, less accurate - use if the full mode runs out of GPU memory)")
        f.addRow(self.aiFast)
        self.aiHeadNeck = qt.QCheckBox("Also label head/neck vessels (internal carotids, jugular veins)")
        f.addRow(self.aiHeadNeck)
        f.addRow(self._button("Run AI labelling", self.onRunAI))
        self.aiText = self._text(70)
        f.addRow(self.aiText)

        # 3. vessels
        f = self._section("3. Find vessels (maximum detail)")
        self.seedPlacer, self.seedNode = self._placer("VP vessel seeds", single=False, color=(1, 0.5, 0))
        f.addRow("Points inside vessels (optional with AI labels):", self.seedPlacer)
        self.detailCombo = qt.QComboBox()
        self.detailCombo.addItems(["Maximum detail (thin vessels too)", "Main vessels only"])
        f.addRow("Detail:", self.detailCombo)
        self.keepCombo = qt.QComboBox()
        self.keepCombo.addItems(["Pieces connected to known vessels / your points", "Also separate elongated pieces"])
        f.addRow("Keep:", self.keepCombo)
        self.boneMargin = self._dspin(0, 5, 1.0, 0.5, 1, " mm")
        self.boneMargin.toolTip = "Safety distance around AI-labelled bone. Use ~2 mm with fast AI labels."
        f.addRow("Bone margin:", self.boneMargin)
        self.excludeHeart = qt.QCheckBox("Leave out heart chambers")
        self.excludeHeart.checked = True
        f.addRow(self.excludeHeart)
        self.calciumCombo = qt.QComboBox()
        self.calciumCombo.addItems(["Keep it OUT of the blood lumen (recommended)", "Leave it in the lumen (report only)",
                                    "Do not look for calcium"])
        self.calciumCombo.toolTip = ("Calcium (and metal such as stents) is vessel wall, not blood. Found as spots much "
                                     "brighter than blood at the vessel wall (CT only).")
        f.addRow("Calcium in vessel walls:", self.calciumCombo)
        self.avSeparate = qt.QCheckBox("Separate touching arteries and veins (uses the AI labels)")
        self.avSeparate.checked = True
        self.avSeparate.toolTip = ("Where an artery and a vein only touch through a thin, darker bridge (the scan blurs "
                                   "them together), they are separated. Each place is listed under the abnormal-looking "
                                   "places so you can check it. Switch off if you are looking at a real connection "
                                   "(e.g. a fistula).")
        f.addRow(self.avSeparate)
        self.traceFaint = qt.QCheckBox("Follow faint vessel ends (judged against their own surroundings)")
        self.traceFaint.checked = True
        self.traceFaint.toolTip = ("Where a vessel fades (contrast thinning out towards its far end) it is followed "
                                   "further, only through tube-shaped voxels clearly brighter than the tissue around "
                                   "them. Never across a gap (a blocked vessel stays blocked), never into bone, "
                                   "calcium, organs or veins. Each added piece is listed in case_info.json.")
        f.addRow(self.traceFaint)
        f.addRow(self._button("Find vessels", self.onFindVessels))
        row = qt.QHBoxLayout()
        row.addWidget(self._button("Fix leaks in Segment Editor", self.onEditSegmentation))
        row.addWidget(self._button("Use my edited vessels", self.onUseEdited))
        f.addRow(row)
        self.vesselText = self._text(110)
        f.addRow(self.vesselText)

        # 4. model + network
        f = self._section("4. 3D model + vessel network")
        self.smoothIter = self._ispin(0, 100, 20)
        self.smoothIter.toolTip = "0 = no smoothing (voxel staircase). The program reports how far smoothing moved the surface."
        f.addRow("Smoothing iterations:", self.smoothIter)
        self.blurCorrect = qt.QCheckBox("Correct walls for scanner blur (measured in this scan)")
        self.blurCorrect.checked = True
        self.blurCorrect.toolTip = ("Blur pulls curved vessel walls inward (more on small vessels). The blur is measured "
                                    "on the walls of the biggest vessels in this scan and each wall point is moved back "
                                    "out (at most 0.4 mm). Without it, vessels a few mm wide come out about 0.1-0.2 mm "
                                    "too narrow. The scan itself is not changed.")
        f.addRow(self.blurCorrect)
        f.addRow(self._button("Build 3D model + network", self.onBuildModel))
        self.colorCombo = qt.QComboBox()
        self.colorCombo.addItems(["Color network by vessel type", "Color network by diameter", "Color network by flow share"])
        self.colorCombo.currentIndexChanged.connect(lambda i: self._show_network())
        f.addRow(self.colorCombo)
        self.opacity = qt.QSlider(qt.Qt.Horizontal)
        self.opacity.setRange(0, 100)
        self.opacity.setValue(35)
        self.opacity.valueChanged.connect(self.onOpacity)
        f.addRow("Surface opacity:", self.opacity)
        self.modelText = self._text(110)
        f.addRow(self.modelText)

        # 5. flow
        f = self._section("5. Blood flow direction (estimate)")
        self.inflowPlacer, self.inflowNode = self._placer("VP inflow points", single=False, color=(0, 1, 0))
        f.addRow("Where blood enters (optional):", self.inflowPlacer)
        self.kindCombo = qt.QComboBox()
        self.kindCombo.addItems(["artery", "vein"])
        f.addRow("Unknown vessels are:", self.kindCombo)
        self.exponent = self._dspin(1.0, 4.0, 2.0, 0.05, 2)
        self.exponent.toolTip = "Flow share ~ diameter^n at vessel ends. 2 = square law (see literature); 3 = Murray."
        f.addRow("Diameter exponent n:", self.exponent)
        self.inflowRate = self._dspin(0, 10000, 0, 1, 1, " mL/s")
        self.inflowRate.toolTip = "Total inflow, if you know it (0 = unknown: shares are given in % instead)."
        f.addRow("Total inflow:", self.inflowRate)
        f.addRow(self._button("Estimate flow", self.onFlow))
        self.flowText = self._text(80)
        f.addRow(self.flowText)

        # 6. names
        f = self._section("6. Vessel names (check them)")
        self.inspectPlacer, self.inspectNode = self._placer("VP inspect", single=True, color=(0, 1, 1))
        f.addRow("What is this vessel? Click it:", self.inspectPlacer)
        self.inspectNode.AddObserver(slicer.vtkMRMLMarkupsNode.PointPositionDefinedEvent, lambda *a: self.onInspect())
        self.namesTable = qt.QTableWidget()
        self.namesTable.setColumnCount(7)
        self.namesTable.setHorizontalHeaderLabels(["ID", "Name", "Source", "Type", "Diameter mm", "Flow", "Why"])
        self.namesTable.setMinimumHeight(180)
        self._table_setup(self.namesTable)
        self.namesTable.itemSelectionChanged.connect(self.onNameRowSelected)
        f.addRow(self.namesTable)
        row = qt.QHBoxLayout()
        row.addWidget(self._button("< Previous", lambda: self.onReview(-1)))
        row.addWidget(self._button("Next >", lambda: self.onReview(+1)))
        row.addWidget(self._button("Confirm name", self.onConfirmName))
        row.addWidget(self._button("Rename...", self.onRename))
        f.addRow(row)
        self.nameText = self._text(70)
        f.addRow(self.nameText)

        # 6b. abnormal-looking places
        f = self._section("6b. Abnormal-looking places (check them)")
        f.addRow(qt.QLabel("Bulges (aneurysm), side pouches, narrowings, calcium, possible clot, split lumen, "
                           "interruptions.\nMeasurements of the reconstructed lumen - not a diagnosis."))
        f.addRow(self._button("Look for abnormal places", self.onFindings))
        self.findTable = qt.QTableWidget()
        self.findTable.setColumnCount(6)
        self.findTable.setHorizontalHeaderLabels(["#", "What", "Vessel", "Sure?", "Size", "Rule"])
        self.findTable.setMinimumHeight(170)
        self._table_setup(self.findTable)
        self.findTable.itemSelectionChanged.connect(self.onFindingSelected)
        f.addRow(self.findTable)
        self.findText = self._text(110)
        f.addRow(self.findText)

        # 7. path
        f = self._section("7. Path between two points -> CFD domain", collapsed=False)
        self.startPlacer, self.startNode = self._placer("VP path start", single=True, color=(0.2, 0.4, 1))
        self.endPlacer, self.endNode = self._placer("VP path end", single=True, color=(0.1, 0.8, 0.2))
        f.addRow("Start point:", self.startPlacer)
        f.addRow("End point:", self.endPlacer)
        self.avoidHeart = qt.QCheckBox("Do not route through heart chambers")
        self.avoidHeart.checked = True
        f.addRow(self.avoidHeart)
        f.addRow(self._button("Find routes", self.onFindRoutes))
        self.routeText = qt.QLabel("")
        self.routeText.wordWrap = True
        f.addRow(self.routeText)
        self.routesTable = qt.QTableWidget()
        self.routesTable.setColumnCount(7)
        self.routesTable.setHorizontalHeaderLabels(["#", "Length mm", "Min diameter mm", "Branch points",
                                                    "Abnormal places", "Passes through", "Notes"])
        self.routesTable.setMinimumHeight(140)
        self._table_setup(self.routesTable)
        self.routesTable.itemSelectionChanged.connect(self.onRouteSelected)
        f.addRow(self.routesTable)
        self.stubLen = self._dspin(0, 50, 1.0, 0.5, 2, " mm")
        f.addRow("Side-branch stub length (from the main vessel wall):", self.stubLen)
        self.stubEnd = qt.QComboBox()
        self.stubEnd.addItems(["closed (wall)", "open (extra outlet)"])
        f.addRow("Stub ends:", self.stubEnd)
        f.addRow(self._button("Make CFD domain from the selected route", self.onMakeDomain))
        self.branchTable = qt.QTableWidget()
        self.branchTable.setColumnCount(8)
        self.branchTable.setHorizontalHeaderLabels(["Branch", "Name source", "Angle deg", "Stub asked", "Stub actual",
                                                    "Diameter at cut", "Blood flow", "Notes"])
        self.branchTable.setMinimumHeight(140)
        self._table_setup(self.branchTable)
        f.addRow(self.branchTable)
        self.domainText = self._text(120)
        f.addRow(self.domainText)
        self.exportName = qt.QLineEdit("path_1")
        f.addRow("Export name:", self.exportName)
        row = qt.QHBoxLayout()
        row.addWidget(self._button("Export (STL mm + m, VTP, CSV, JSON)", self.onExport))
        row.addWidget(self._button("Open output folder", self.onOpenFolder))
        f.addRow(row)

        # 8. dataset
        f = self._section("8. Random REAL path dataset")
        self.dsN = self._ispin(1, 100000, 50)
        f.addRow("Number of paths:", self.dsN)
        self.dsLen = self._dspin(1, 2000, 40, 1, 1, " mm")
        f.addRow("Path length:", self.dsLen)
        self.dsTol = self._dspin(0.1, 50, 2, 0.5, 1, " mm")
        f.addRow("Length tolerance:", self.dsTol)
        self.dsDir = qt.QComboBox()
        self.dsDir.addItems(["follow_flow", "against_flow", "any"])
        f.addRow("Direction:", self.dsDir)
        self.dsBranch = qt.QComboBox()
        self.dsBranch.addItems(["equal", "by_size", "main"])
        f.addRow("At branch points choose:", self.dsBranch)
        self.dsMinD = self._dspin(0, 100, 0, 0.5, 1, " mm")
        f.addRow("Min diameter:", self.dsMinD)
        self.dsMaxD = self._dspin(0, 100, 100, 0.5, 1, " mm")
        f.addRow("Max diameter:", self.dsMaxD)
        self.dsArteries = qt.QCheckBox("Arteries only")
        self.dsArteries.checked = True
        f.addRow(self.dsArteries)
        self.dsOverlap = self._dspin(0, 1, 0.5, 0.05, 2)
        f.addRow("Max overlap between paths (0-1):", self.dsOverlap)
        self.dsSeed = self._ispin(0, 10 ** 8, 1)
        f.addRow("Random seed:", self.dsSeed)
        self.dsAbn = qt.QComboBox()
        self.dsAbn.addItems(["Any path", "Only paths through abnormal-looking places", "Only paths without them"])
        f.addRow("Abnormal places:", self.dsAbn)
        f.addRow(self._button("Generate dataset", self.onDataset))
        self.dsText = self._text(110)
        f.addRow(self.dsText)

        # 9. self-test
        f = self._section("9. Self-test (checks the engine on known test tubes)")
        f.addRow(self._button("Run self-test", self.onSelfTest))
        self.testText = self._text(110)
        f.addRow(self.testText)
        self.layout.addStretch(1)

        # simple step-by-step panel (default) next to the full panel
        self.layout = self._outerLayout
        self.simpleWidget = qt.QWidget()
        self._build_simple()
        self.layout.addWidget(self.simpleWidget)
        self.layout.addWidget(self.classicWidget)
        simple = str(qt.QSettings().value("VesselPath/SimpleMode", "true")).lower() != "false"
        self._set_mode(simple, apply_look=False)

    # ------------------------------------------------------------------ simple step-by-step mode
    STEP_NAMES = ["1  Scan", "2  Vessels", "3  3D model", "4  Check", "5  Path", "6  Dataset"]
    STEP_HELP = [
        "Open the patient's scan: one file (DICOM, ZIP, NIfTI, NRRD, MHA ...) or a folder such as a hospital CD. "
        "If there are several series, the best one for vessels is picked for you. Nothing is shown in 3D yet - "
        "the vessels appear in step 2.",
        "Finds every vessel the scan shows. First the AI labels bones, organs and the big vessels (for the names, "
        "and to keep bone out). This takes a few minutes, longer the first time. Then the vessels appear in red.",
        "Builds the smooth 3D surface and the vessel network, estimates the flow direction (yellow arrows) and looks "
        "for abnormal-looking places such as an aneurysm. Turn the view with the left mouse button, move it with "
        "the middle button, zoom with the wheel.",
        "Optional check. Click 'Place point', then click a vessel in the 3D view to see its name, size and where the "
        "name comes from. Below: abnormal-looking places - click one to fly to it.",
        "Click 'Place start' and click on a vessel in 3D, then 'Place end' and click the other end. Then 'Find "
        "routes', pick a route, 'Make CFD domain' and 'Export files'.",
        "Optional: many random REAL paths from this scan, each exported with its own info (length, smallest "
        "diameter, branches, abnormal places).",
    ]

    def _big(self, text, slot, tip=""):
        b = self._button(text, slot, tip)
        b.setMinimumHeight(34)
        f = b.font
        f.setBold(True)
        b.setFont(f)
        return b

    def _label(self, text):
        lab = qt.QLabel(text)
        lab.wordWrap = True
        return lab

    def _simple_placer(self, node_name, single, color, text):
        w, node = self._placer(node_name, single=single, color=color)
        try:
            for b, t in ((w.placeButton(), text), (w.deleteButton(), "Remove")):
                b.setToolButtonStyle(qt.Qt.ToolButtonTextBesideIcon)
                b.setText(t)
        except Exception:
            pass
        return w, node

    # twins: a widget on the simple panel that always shows the same value as its full-panel original
    def _twin_check(self, src, text=None):
        b = qt.QCheckBox(src.text if text is None else text)
        b.checked = src.checked
        b.toolTip = src.toolTip
        b.toggled.connect(lambda *_: src.setChecked(b.checked))
        src.toggled.connect(lambda *_: b.setChecked(src.checked))
        return b

    def _twin_dspin(self, src):
        s = self._dspin(src.minimum, src.maximum, src.value, src.singleStep, src.decimals, src.suffix)
        s.toolTip = src.toolTip
        s.valueChanged.connect(lambda *_: src.setValue(s.value))
        src.valueChanged.connect(lambda *_: s.setValue(src.value))
        return s

    def _twin_ispin(self, src):
        s = self._ispin(src.minimum, src.maximum, src.value)
        s.toolTip = src.toolTip
        s.valueChanged.connect(lambda *_: src.setValue(s.value))
        src.valueChanged.connect(lambda *_: s.setValue(src.value))
        return s

    def _twin_combo(self, src, labels=None):
        c = qt.QComboBox()
        for i in range(src.count):
            c.addItem(labels[i] if labels else src.itemText(i))
        c.setCurrentIndex(src.currentIndex)
        c.toolTip = src.toolTip
        c.currentIndexChanged.connect(lambda *_: src.setCurrentIndex(c.currentIndex))
        src.currentIndexChanged.connect(lambda *_: c.setCurrentIndex(src.currentIndex))
        return c

    def _twin_line(self, src):
        e = qt.QLineEdit(src.text)

        def copy(a, b):
            if b.text != a.text:
                b.setText(a.text)

        e.textChanged.connect(lambda *_: copy(e, src))
        src.textChanged.connect(lambda *_: copy(src, e))
        return e

    def _twin_slider(self, src):
        s = qt.QSlider(qt.Qt.Horizontal)
        s.setRange(src.minimum, src.maximum)
        s.setValue(src.value)
        s.valueChanged.connect(lambda *_: src.setValue(s.value))
        src.valueChanged.connect(lambda *_: s.setValue(src.value))
        return s

    def _build_simple(self):
        L = qt.QVBoxLayout(self.simpleWidget)
        L.setContentsMargins(0, 0, 0, 0)
        L.addWidget(qt.QLabel("<span style='font-size:14pt'><b>VesselPath</b></span>&nbsp;&nbsp;step by step"))
        L.addWidget(self._label("<i>Geometry comes only from your scan - nothing is invented. Research use, "
                                "not for diagnosis.</i>"))
        self.sContent = qt.QWidget()
        C = qt.QVBoxLayout(self.sContent)
        C.setContentsMargins(0, 4, 0, 0)
        bar = qt.QGridLayout()
        self.sStepGroup = qt.QButtonGroup(self.sContent)
        self.sStepGroup.setExclusive(True)
        self.sStepButtons = []
        for i, name in enumerate(self.STEP_NAMES):
            b = qt.QPushButton(name)
            b.setCheckable(True)
            b.setMinimumHeight(28)
            b.clicked.connect(lambda checked=False, i=i: self._go(i))
            self.sStepGroup.addButton(b, i)
            bar.addWidget(b, i // 3, i % 3)
            self.sStepButtons.append(b)
        C.addLayout(bar)
        self.sHelp = self._label("")
        self.sHelp.setStyleSheet("QLabel { background-color: palette(alternate-base); padding: 6px; }")
        C.addWidget(self.sHelp)
        self.sStack = qt.QStackedWidget()
        for make in (self._page_scan, self._page_vessels, self._page_model, self._page_check, self._page_path,
                     self._page_dataset):
            page = qt.QWidget()
            pl = qt.QVBoxLayout(page)
            pl.setContentsMargins(0, 4, 0, 0)
            make(pl)
            pl.addStretch(1)
            self.sStack.addWidget(page)
        C.addWidget(self.sStack)
        nav = qt.QHBoxLayout()
        self.sBack = self._button("< Back", lambda: self._go(self._step - 1))
        self.sNext = self._button("Next >", lambda: self._go(self._step + 1))
        nav.addWidget(self.sBack)
        nav.addStretch(1)
        nav.addWidget(self.sNext)
        C.addLayout(nav)
        L.addWidget(self.sContent)

        # progress area stays readable while a step runs
        self.sWait = self._label("")
        self.sWait.setStyleSheet("QLabel { color: #b06000; font-weight: bold; }")
        self.sWait.visible = False
        L.addWidget(self.sWait)
        self.sBusy = qt.QProgressBar()
        self.sBusy.setRange(0, 0)
        self.sBusy.setTextVisible(False)
        self.sBusy.setMaximumHeight(12)
        self.sBusy.visible = False
        L.addWidget(self.sBusy)
        self.sStatus = self._label("")
        L.addWidget(self.sStatus)

        self.sFooter = qt.QWidget()
        F = qt.QGridLayout(self.sFooter)
        F.setContentsMargins(0, 8, 0, 0)
        self.sSlices = qt.QCheckBox("Show scan slices")
        self.sSlices.toolTip = "Also show the three scan slice views (needed only for some fixing tools)"
        self.sSlices.toggled.connect(lambda *_: self._apply_layout())
        F.addWidget(self.sSlices, 0, 0)
        F.addWidget(self._button("Centre 3D view", self._centre_3d, "Fit everything that is shown into the 3D view"), 0, 1)
        F.addWidget(self._button("Show full Slicer", lambda: self._set_mode(False),
                                 "All VesselPath options plus all of Slicer's menus, toolbars and views"), 1, 0)
        F.addWidget(self._button("Self-test", self.onSelfTest, "Checks the program on known test tubes (about a minute)"),
                    1, 1)
        L.addWidget(self.sFooter)
        L.addStretch(1)
        self._go(0)

    def _page_scan(self, L):
        row = qt.QHBoxLayout()
        row.addWidget(self._big("Open scan file...", self.onLoadFile,
                                "DICOM file, ZIP, NIfTI (.nii/.nii.gz), NRRD, MHA/MHD, Analyze, or an STL/OBJ/PLY/VTP model"))
        row.addWidget(self._big("Open DICOM folder...", self.onLoadFolder, "A folder of DICOM files, e.g. a hospital CD"))
        L.addLayout(row)
        self.sSeriesRow = qt.QWidget()
        r = qt.QHBoxLayout(self.sSeriesRow)
        r.setContentsMargins(0, 0, 0, 0)
        r.addWidget(qt.QLabel("Series:"))
        self.sSeries = qt.QComboBox()
        r.addWidget(self.sSeries, 1)
        r.addWidget(self._button("Use this series", self._simple_use_series))
        self.sSeriesRow.visible = False
        L.addWidget(self.sSeriesRow)
        self.sScanText = self._text(170)
        L.addWidget(self.sScanText)

    def _page_vessels(self, L):
        self.sUseAI = qt.QCheckBox("Use the AI labels (recommended: vessel names, keeps bone out)")
        self.sUseAI.checked = True
        L.addWidget(self.sUseAI)
        L.addWidget(self._twin_check(self.aiFast, "Fast AI mode (for computers without a strong graphics card)"))
        L.addWidget(self._twin_check(self.aiHeadNeck, "Also label head and neck vessels (CT)"))
        L.addWidget(self._big("Find vessels", self.onSimpleFindVessels))
        self.sVesselText = self._text(110)
        L.addWidget(self.sVesselText)
        more = ctk.ctkCollapsibleButton()
        more.text = "More vessel options"
        more.collapsed = True
        mf = qt.QFormLayout(more)
        w, _ = self._simple_placer("VP vessel seeds", False, (1, 0.5, 0), "Add points")
        mf.addRow(self._label("Points inside vessels the AI does not know (optional; click the button again to "
                              "stop adding):"))
        mf.addRow(w)
        mf.addRow("Detail:", self._twin_combo(self.detailCombo))
        mf.addRow("Calcium:", self._twin_combo(self.calciumCombo))
        mf.addRow(self._twin_check(self.avSeparate))
        mf.addRow(self._twin_check(self.traceFaint))
        mf.addRow(self._twin_check(self.excludeHeart))
        L.addWidget(more)
        self.sFix = ctk.ctkCollapsibleButton()
        self.sFix.text = "Fix the vessels (optional)"
        self.sFix.collapsed = True
        fl = qt.QVBoxLayout(self.sFix)
        fl.addWidget(self._label(
            "Something red that is not a vessel (a leak)? Choose <b>Scissors</b> and draw around it in the 3D view: "
            "it is cut away through the whole depth, so turn the view first so nothing you want to keep is behind "
            "it. <b>Islands</b> removes loose small pieces (click Apply). <b>Erase</b> and <b>Paint</b> work on the "
            "3D surface. Undo is at the top. Only change what the scan shows. Your changes are used when you click "
            "'Build 3D model' (step 3) - also if the model was built before."))
        self.sFixLayout = fl
        self.sFix.connect("contentsCollapsed(bool)", lambda c: self._close_fixer() if c else self._open_fixer())
        L.addWidget(self.sFix)

    def _page_model(self, L):
        L.addWidget(self._big("Build 3D model", self.onSimpleBuild))
        self.sModelText = self._text(140)
        L.addWidget(self.sModelText)
        f = qt.QFormLayout()
        f.addRow("Surface (see-through ... solid):", self._twin_slider(self.opacity))
        f.addRow("Colour the network by:", self._twin_combo(self.colorCombo, ["vessel type", "diameter", "flow share"]))
        f.addRow("Smoothing:", self._twin_ispin(self.smoothIter))
        f.addRow(self._twin_check(self.blurCorrect))
        L.addLayout(f)

    def _page_check(self, L):
        L.addWidget(qt.QLabel("<b>What is this vessel?</b>"))
        w, _ = self._simple_placer("VP inspect", True, (0, 1, 1), "Place point")
        L.addWidget(w)
        self.sInspectText = self._text(110)
        L.addWidget(self.sInspectText)
        row = qt.QHBoxLayout()
        row.addWidget(self._button("Name is right", self.onSimpleConfirm))
        row.addWidget(self._button("Rename...", self.onSimpleRename))
        L.addLayout(row)
        L.addWidget(self._label("<b>Abnormal-looking places</b> (measurements of the reconstructed lumen, not a "
                                "diagnosis)"))
        self.sFindTable = qt.QTableWidget()
        self.sFindTable.setColumnCount(4)
        self.sFindTable.setHorizontalHeaderLabels(["What", "Vessel", "Sure?", "Size"])
        self.sFindTable.setMinimumHeight(150)
        self._table_setup(self.sFindTable)
        self.sFindTable.itemSelectionChanged.connect(self.onSimpleFindingSelected)
        L.addWidget(self.sFindTable)
        self.sFindText = self._text(110)
        L.addWidget(self.sFindText)

    def _page_path(self, L):
        f = qt.QFormLayout()
        w1, _ = self._simple_placer("VP path start", True, (0.2, 0.4, 1), "Place start")
        w2, _ = self._simple_placer("VP path end", True, (0.1, 0.8, 0.2), "Place end")
        f.addRow("Start:", w1)
        f.addRow("End:", w2)
        L.addLayout(f)
        L.addWidget(self._twin_check(self.avoidHeart))
        L.addWidget(self._big("Find routes", self.onFindRoutes))
        self.sRouteText = self._label("")
        L.addWidget(self.sRouteText)
        self.sRoutes = qt.QTableWidget()
        self.sRoutes.setColumnCount(5)
        self.sRoutes.setHorizontalHeaderLabels(["#", "Length mm", "Narrowest mm", "Abnormal places", "Passes through"])
        self.sRoutes.setMinimumHeight(120)
        self._table_setup(self.sRoutes)
        self.sRoutes.itemSelectionChanged.connect(self.onSimpleRouteSelected)
        L.addWidget(self.sRoutes)
        f2 = qt.QFormLayout()
        f2.addRow("Side-branch stub length:", self._twin_dspin(self.stubLen))
        f2.addRow("Stub ends:", self._twin_combo(self.stubEnd))
        L.addLayout(f2)
        L.addWidget(self._big("Make CFD domain from the chosen route", self.onMakeDomain))
        self.sDomainText = self._text(130)
        L.addWidget(self.sDomainText)
        f3 = qt.QFormLayout()
        f3.addRow("File name:", self._twin_line(self.exportName))
        L.addLayout(f3)
        row = qt.QHBoxLayout()
        row.addWidget(self._big("Export files", self.onExport,
                                "STL in mm and in m (one file per patch + one multi-solid file), VTP, CSV, JSON"))
        row.addWidget(self._button("Open folder", self.onOpenFolder))
        L.addLayout(row)

    def _page_dataset(self, L):
        f = qt.QFormLayout()
        f.addRow("Number of paths:", self._twin_ispin(self.dsN))
        f.addRow("Path length:", self._twin_dspin(self.dsLen))
        f.addRow("Length tolerance:", self._twin_dspin(self.dsTol))
        f.addRow("Smallest diameter:", self._twin_dspin(self.dsMinD))
        f.addRow("Abnormal places:", self._twin_combo(self.dsAbn))
        f.addRow(self._twin_check(self.dsArteries))
        L.addLayout(f)
        L.addWidget(self._big("Generate dataset", self.onDataset))
        self.sDsText = self._text(120)
        L.addWidget(self.sDsText)
        L.addWidget(self._button("Open folder", self.onOpenFolder))

    def _go(self, i):
        i = max(0, min(len(self.STEP_NAMES) - 1, int(i)))
        if self._step == 1 and i != 1 and not self.sFix.collapsed:
            self.sFix.collapsed = True          # leaving step 2 closes the fixing tools
        self._step = i
        for k in range(self.sStack.count):     # the page area takes the size of the page shown
            pol = qt.QSizePolicy.Preferred if k == i else qt.QSizePolicy.Ignored
            self.sStack.widget(k).setSizePolicy(pol, pol)
        self.sStack.setCurrentIndex(i)
        self.sStepButtons[i].setChecked(True)
        self.sHelp.setText(self.STEP_HELP[i])
        self.sBack.enabled = i > 0
        self.sNext.enabled = i < len(self.STEP_NAMES) - 1

    def _mark_done(self, i):
        self._done.add(i)
        self._refresh_steps()

    def _refresh_steps(self):
        for k, b in enumerate(getattr(self, "sStepButtons", [])):
            b.setText(("✓ " if k in self._done else "") + self.STEP_NAMES[k])

    def _set_mode(self, simple, apply_look=True):
        self._simple = bool(simple)
        if not self._simple and getattr(self, "sFix", None) is not None and not self.sFix.collapsed:
            self.sFix.collapsed = True
        self.simpleWidget.visible = self._simple
        self.classicWidget.visible = not self._simple
        try:
            qt.QSettings().setValue("VesselPath/SimpleMode", "true" if self._simple else "false")
        except Exception:
            pass
        if apply_look:
            self._apply_look(self._simple)

    def _apply_look(self, simple):
        """Simple look: only the 3D view and this panel. Nothing in Slicer itself is changed - only shown/hidden,
        and everything comes back with 'Show full Slicer' (and when Slicer closes)."""
        u = slicer.util
        mw = u.mainWindow()
        if mw is None:
            return
        def shown(w):
            try:
                return not w.isHidden()
            except Exception:
                return bool(w.visible)

        def ours(w):
            try:
                return self.simpleWidget.isAncestorOf(w)
            except Exception:
                return False

        if simple:
            bars = [tb for tb in mw.findChildren("QToolBar") if shown(tb) and not ours(tb)]
            self._hiddenBars = (self._hiddenBars or []) + bars
            for tb in bars:
                tb.setVisible(False)
            try:
                slicer.modules.sequences.autoShowToolBar = False
            except Exception:
                pass
        elif self._hiddenBars is not None:
            for tb in self._hiddenBars:
                try:
                    tb.setVisible(True)
                except Exception:
                    pass
            self._hiddenBars = None
            try:
                slicer.modules.sequences.autoShowToolBar = True
            except Exception:
                pass
            if not any(shown(tb) for tb in mw.findChildren("QToolBar")):
                u.setToolbarsVisible(True)
        for fn in ("setMenuBarsVisible", "setModulePanelTitleVisible", "setModuleHelpSectionVisible",
                   "setDataProbeVisible", "setApplicationLogoVisible", "setViewControllersVisible"):
            try:
                getattr(u, fn)(not simple)
            except Exception:
                pass
        if simple:
            try:
                u.setPythonConsoleVisible(False)
            except Exception:
                pass
        self._apply_layout(simple)

    def _apply_layout(self, simple=None):
        if simple is None:
            simple = self._simple
        lm = slicer.app.layoutManager()
        if lm is None:
            return
        LN = slicer.vtkMRMLLayoutNode
        if simple:
            if self._prevLayout is None:
                self._prevLayout = lm.layout
            want = LN.SlicerLayoutFourUpView if self.sSlices.checked else LN.SlicerLayoutOneUp3DView
            if lm.layout != want:
                lm.setLayout(want)
        elif self._prevLayout is not None:
            lm.setLayout(self._prevLayout)
            self._prevLayout = None

    def _centre_3d(self):
        try:
            v = slicer.app.layoutManager().threeDWidget(0).threeDView()
            v.resetFocalPoint()
            try:
                v.resetCamera()
            except Exception:
                pass
        except Exception:
            pass

    def enter(self):
        try:
            self._apply_look(self._simple)
        except Exception as e:
            _log_error("enter", e)

    def exit(self):
        # also runs when Slicer closes, before it saves its window settings: the full look is restored first
        try:
            if getattr(self, "sFix", None) is not None and not self.sFix.collapsed:
                self.sFix.collapsed = True
            self._apply_look(False)
        except Exception as e:
            _log_error("exit", e)

    def cleanup(self):
        try:
            if self._guard is not None:
                slicer.util.mainWindow().removeEventFilter(self._guard)
                self._guard.widget = None
        except Exception:
            pass

    def _reset_for_new_case(self):
        self._clear_results(everything=True)

    def _clear_results(self, everything):
        """Remove results that no longer match the data, so nothing out of date is shown as if it were current.
        everything=True: a new scan (all results, points and vessels go); False: the vessels were found again
        (the 3D model, network, routes and CFD domain built from the old vessels go; your points stay)."""
        if getattr(self, "sFix", None) is not None and not self.sFix.collapsed:
            self.sFix.collapsed = True
        for key in list(self.models):
            n = self.models.pop(key)
            try:
                if n is not None and slicer.mrmlScene.IsNodePresent(n):
                    slicer.mrmlScene.RemoveNode(n)
            except Exception:
                pass
        n = slicer.mrmlScene.GetFirstNodeByName("VP finding")
        if n is not None:
            slicer.mrmlScene.RemoveNode(n)
        self.routes = []
        self.domain = None
        self._inspected = None
        self.review_ids = []
        self.review_pos = -1
        for t in (self.namesTable, self.findTable, self.routesTable, self.branchTable):
            t.setRowCount(0)
        for t in (self.modelText, self.flowText, self.nameText, self.findText, self.domainText, self.dsText):
            t.clear()
        self.routeText.setText("")
        if everything:
            for n in list(slicer.util.getNodesByClass("vtkMRMLSegmentationNode")):
                if n.GetName() == "VP vessels" or n.GetName().startswith("VP AI "):
                    slicer.mrmlScene.RemoveNode(n)
            for node in (self.seedNode, self.inflowNode, self.inspectNode, self.startNode, self.endNode):
                node.RemoveAllControlPoints()
            self.aiText.clear()
            self.vesselText.clear()
        elif self.case is not None:
            self.case.graph = None
            self.case.findings = None
            self.inspectNode.RemoveAllControlPoints()
        if getattr(self, "sStack", None) is not None:
            for t in (self.sModelText, self.sInspectText, self.sFindText, self.sDomainText, self.sDsText):
                t.clear()
            for t in (self.sFindTable, self.sRoutes):
                t.setRowCount(0)
            self.sRouteText.setText("")
            self._sFindIds = []
            if everything:
                self.sVesselText.clear()
                self._done = set()
            else:
                self._done -= {2, 3, 4, 5}
            self._refresh_steps()

    def _simple_use_series(self):
        self.seriesCombo.setCurrentIndex(self.sSeries.currentIndex)
        self.onUseSeries()

    def onSimpleFindVessels(self):
        if not self._need_case():
            return

        def go():
            notes = []
            self._precheck_scan()          # shifted CT numbers or no contrast: stop now, before minutes of AI
            if self.sUseAI.checked and self.case.labels is None and self.case.modality in ("CT", "MR"):
                try:
                    self._say("AI labelling (TotalSegmentator) - this can take several minutes...")
                    self._run_ai()
                except Exception as e:
                    _log_error("AI labelling (simple mode)", e)
                    notes.append(f"The AI labelling did not work ({e}). The vessels were found from the scan alone, "
                                 "so most names are missing; check for bone in the result. Details: "
                                 "output\\vesselpath_errors.log")
            self._find_vessels()
            for n in notes:
                self.sVesselText.append(f"<p style='color:#b06000'>{n}</p>")
            self._centre_3d()

        self._run("Finding vessels", go)

    def onSimpleBuild(self):
        if not self.sFix.collapsed:
            self.sFix.collapsed = True          # finish editing first, so the last change is used
        self.onBuildModel()

    def _inspected_edge(self):
        eid = self._inspected
        if self.case is None or self.case.graph is None or eid is None or eid not in self.case.graph.edges:
            slicer.util.infoDisplay("First click 'Place point', then click a vessel in the 3D view.")
            return None
        return eid

    def onSimpleConfirm(self):
        eid = self._inspected_edge()
        if eid is None:
            return
        e = self.case.graph.edges[eid]
        self.case.set_user_name(eid, e.name, e.system)
        self._fill_names()
        self.sInspectText.setHtml(self._describe(self.case.graph.edges[eid]) + "<br><b>Name confirmed by you.</b>")

    def onSimpleRename(self):
        eid = self._inspected_edge()
        if eid is None:
            return
        if self._rename(eid):
            self.sInspectText.setHtml(self._describe(self.case.graph.edges[eid]))

    def onSimpleRouteSelected(self):
        rows = self.sRoutes.selectionModel().selectedRows()
        if rows:
            self.routesTable.selectRow(rows[0].row())   # same route in the full panel: shows it in 3D

    def _open_fixer(self):
        seg = slicer.mrmlScene.GetFirstNodeByName("VP vessels")
        if seg is None or self.volumeNode is None:
            qt.QTimer.singleShot(0, lambda: setattr(self.sFix, "collapsed", True))
            slicer.util.infoDisplay("Click 'Find vessels' first.")
            return
        try:
            if self.sEditor is None:
                ed = slicer.qMRMLSegmentEditorWidget()
                ed.setMRMLScene(slicer.mrmlScene)
                node = slicer.mrmlScene.GetFirstNodeByName("VP segment editor")
                if node is None:
                    node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentEditorNode", "VP segment editor")
                ed.setMRMLSegmentEditorNode(node)
                for prop, val in (("segmentationNodeSelectorVisible", False), ("sourceVolumeNodeSelectorVisible", False),
                                  ("switchToSegmentationsButtonVisible", False), ("unorderedEffectsVisible", False),
                                  ("effectColumnCount", 2), ("undoEnabled", True), ("autoShowSourceVolumeNode", False),
                                  ("jumpToSelectedSegmentEnabled", False)):
                    if hasattr(ed, prop):
                        try:
                            setattr(ed, prop, val)
                        except Exception:
                            pass
                try:
                    ed.setEffectNameOrder(["Scissors", "Islands", "Erase", "Paint"])
                except Exception:
                    pass
                for k in ("EditIn3DViews", "Paint.EditIn3DViews", "Erase.EditIn3DViews"):
                    node.SetAttribute(k, "1")           # Paint/Erase work on the 3D surface too
                self.sFixLayout.addWidget(ed)
                self.sEditor = ed
            ed = self.sEditor
            ed.setSegmentationNode(seg)
            if hasattr(ed, "setSourceVolumeNode"):
                ed.setSourceVolumeNode(self.volumeNode)
            else:
                ed.setMasterVolumeNode(self.volumeNode)
            sid = seg.GetSegmentation().GetSegmentIdBySegmentName("vessels")
            if sid:
                ed.setCurrentSegmentID(sid)
            for fn in ("setupViewObservations", "installKeyboardShortcuts"):
                try:
                    getattr(ed, fn)()
                except Exception:
                    pass
            # edit what the scan gave (the vessels themselves), not the smoothed model on top of it
            dn = seg.GetDisplayNode()
            if dn is not None:
                dn.SetVisibility(True)
                dn.SetVisibility3D(True)
            self._fixHidden = []
            for m in self.models.values():
                d = m.GetDisplayNode() if m is not None and slicer.mrmlScene.IsNodePresent(m) else None
                if d is not None and d.GetVisibility():
                    d.SetVisibility(False)
                    self._fixHidden.append(m)
            ed.visible = True
        except Exception as e:
            _log_error("open fixing tools", e)
            slicer.util.errorDisplay(f"Could not open the fixing tools here:\n{e}\n\nUse 'Show full Slicer' and "
                                     "'Fix leaks in Segment Editor' instead.")

    def _close_fixer(self):
        ed = self.sEditor
        if ed is None:
            return
        try:
            ed.setActiveEffect(None)
        except Exception:
            pass
        for fn in ("removeViewObservations", "uninstallKeyboardShortcuts"):
            try:
                getattr(ed, fn)()
            except Exception:
                pass
        for m in self._fixHidden:
            try:
                if slicer.mrmlScene.IsNodePresent(m) and m.GetDisplayNode() is not None:
                    m.GetDisplayNode().SetVisibility(True)
            except Exception:
                pass
        if self._fixHidden:                     # a model is shown again: the raw vessels go back to hidden in 3D
            seg = slicer.mrmlScene.GetFirstNodeByName("VP vessels")
            if seg is not None and seg.GetDisplayNode() is not None:
                seg.GetDisplayNode().SetVisibility3D(False)
        self._fixHidden = []

    # ------------------------------------------------------------------ 1. scan
    def _new_case(self, name):
        from vesselpath.case import Case
        from vesselpath.export import _safe

        folder = os.path.join(OUTPUT, _safe(name) + "_" + time.strftime("%Y%m%d_%H%M%S"))
        self._reset_for_new_case()
        self.case = Case(folder, progress=self._say)
        return self.case

    def onLoadFile(self):
        path = qt.QFileDialog.getOpenFileName(None, "Choose a scan or model", os.path.join(ROOT, "scans"), "All files (*)")
        if path:
            self._run("Reading " + os.path.basename(path), lambda: self._detect(path))

    def onLoadFolder(self):
        path = qt.QFileDialog.getExistingDirectory(None, "Choose the scan folder", os.path.join(ROOT, "scans"))
        if path:
            self._run("Reading folder", lambda: self._detect(path))

    def _detect(self, path):
        from vesselpath import io_formats

        det = io_formats.detect(path)
        self.detection = det
        self.seriesCombo.clear()
        items = det.volumes + det.surfaces
        for it in items:
            tip = "; ".join(it.series.reasons) if it.series is not None else it.detail
            self.seriesCombo.addItem(("[not usable] " if it.series is not None and it.series.excluded else "") + it.label)
            self.seriesCombo.setItemData(self.seriesCombo.count - 1, tip, qt.Qt.ToolTipRole)
        msg = [f"<b>{len(det.volumes)} scan(s), {len(det.surfaces)} 3D model(s) found</b> in {path}"] + det.notes
        self.scanText.setHtml("<br>".join(msg))
        if getattr(self, "sSeries", None) is not None:
            self.sSeries.clear()
            for i in range(self.seriesCombo.count):
                self.sSeries.addItem(self.seriesCombo.itemText(i))
            self.sSeriesRow.visible = self.seriesCombo.count > 1
            self.sScanText.setHtml("<br>".join(msg))
        if len(items) == 1 or (det.volumes and det.volumes[0].series is not None and not det.volumes[0].series.excluded):
            self.seriesCombo.setCurrentIndex(0)
            self._use_item(items[0])

    def onUseSeries(self):
        if not self.detection:
            return
        items = self.detection.volumes + self.detection.surfaces
        i = self.seriesCombo.currentIndex
        if 0 <= i < len(items):
            self._run("Loading", lambda: self._use_item(items[i]))

    def _use_item(self, it):
        import sitkUtils
        from vesselpath import io_formats

        if it.kind in io_formats.SURFACE_KINDS:
            pd, warns = io_formats.load_surface(it)
            self._new_case(os.path.splitext(os.path.basename(it.path))[0])
            self.case.set_surface_input(pd)
            self.volumeNode = sitkUtils.PushVolumeToSlicer(self.case.image, None, "VP model voxels")
            self.scanText.append("Loaded a 3D model: it is turned into a fine voxel grid so the same steps work. "
                                 + " ".join(warns))
            return
        img, warns = io_formats.load_volume(it)
        name = (it.series.description if it.series is not None and it.series.description else
                os.path.splitext(os.path.basename(it.path))[0]) or "scan"
        node = sitkUtils.PushVolumeToSlicer(img, None, "VP " + name)
        self._set_volume(node, img, it.series, it.kind, warns)

    def onUseVolume(self):
        node = self.volumeSelector.currentNode()
        if node is None:
            return
        import sitkUtils

        self._run("Using volume", lambda: self._set_volume(node, sitkUtils.PullVolumeFromSlicer(node), None, "Slicer volume", []))

    def _set_volume(self, node, img, series, kind, warns):
        self.volumeNode = node
        self._new_case(node.GetName())
        self.case.set_image(img, series=series, source=kind)
        dn = node.GetDisplayNode()
        if dn is not None and self.case.modality == "CT":
            dn.SetAutoWindowLevel(False)
            dn.SetWindowLevel(800, 200)
        slicer.util.setSliceViewerLayers(background=node, fit=True)
        self._show_scan_check(warns)

    def _show_scan_check(self, warns=()):
        rep = self.case.run_scan_check()
        color = {"good": "green", "usable with limits": "#b06000", "not suitable": "red"}.get(rep["verdict"], "black")
        rows = "".join(f"<tr><td>{i['what']}</td><td><b>{i['value']}</b></td><td><i>{i['based_on']}</i></td></tr>"
                       for i in rep["items"])
        html = (f"<b>Scan check: <span style='color:{color}'>{rep['verdict']}</span></b> "
                + ("(" + "; ".join(rep["verdict_reasons"]) + ")" if rep["verdict_reasons"] else "")
                + f"<table>{rows}</table>" + "".join(f"<p style='color:#b06000'>{w}</p>" for w in warns)
                + f"<p>Case folder: {self.case.folder}</p>")
        self.scanText.setHtml(html)
        if getattr(self, "sScanText", None) is not None:
            self.sScanText.setHtml(html)
            self._mark_done(0)

    # ------------------------------------------------------------------ 2. AI
    def onRunAI(self):
        if not self._need_case():
            return
        self._run("AI labelling (TotalSegmentator)", self._run_ai)

    def _precheck_scan(self):
        """Same stop rules as 'Find vessels', checked quickly before the slow AI step (reads only a box around the
        clicked points). Raises ScanNotSuitable with a plain-words reason."""
        from vesselpath import segment as vp_segment
        seeds = self._points_lps(self.seedNode) if self.seedNode is not None else []
        vp_segment.precheck_scan(self.case.image, seeds, self.case.modality)

    def _run_ai(self):
        import sitkUtils
        import TotalSegmentator as TSM

        self._precheck_scan()

        logic = TSM.TotalSegmentatorLogic()
        wp = os.environ.get("TOTALSEG_WEIGHTS_PATH")
        if wp:
            logic.totalSegmentatorWeightsPath = wp
        tasks = ["total_mr" if self.case.modality == "MR" else "total"]
        if self.aiHeadNeck.checked and self.case.modality == "CT":
            tasks.append("headneck_bones_vessels")
        quality = "fast" if self.aiFast.checked else "normal"
        label_arr = None
        class_map = {}
        notes = []
        used_fast = quality == "fast"
        for task in tasks:
            q = quality if task in ("total", "total_mr") else None
            try:
                lab, cm, info = self._ai_task_in_pieces(logic, task, q, len(class_map))
            except Exception as e:
                if q != "normal" or type(e).__name__ == "StopPieces":
                    raise
                notes.append(f"{task}: the full-resolution AI did not fit in memory even in small pieces ({e}); "
                             "retried in fast mode")
                self.boneMargin.setValue(2.0)
                used_fast = True
                lab, cm, info = self._ai_task_in_pieces(logic, task, "fast", len(class_map))
            if info.get("pieces", 1) > 1:
                notes.append(f"{task}: the AI ran in {info['pieces']} pieces to fit in memory "
                             f"({info['context_mm']:.0f} mm of extra scan around each; every slice labelled once)")
            if label_arr is None:
                label_arr = lab
            else:
                label_arr = np.where(lab > 0, lab, label_arr)
            class_map.update(cm)
        import SimpleITK as sitk

        lab_img = sitk.GetImageFromArray(label_arr.astype(np.uint16))
        lab_img.CopyInformation(self.case.image)
        self.case.set_labels(lab_img, class_map, fast=used_fast)
        if used_fast:
            self.boneMargin.setValue(2.0)
        self._show_scan_check()
        names = sorted(set(class_map.values()))
        vessels = [n for n in names if any(w in n for w in ("aorta", "artery", "vein", "vena", "trunk"))]
        self.aiText.setHtml(f"<b>{len(names)} structures labelled</b> ({', '.join(tasks)}, "
                            f"{'fast' if used_fast else quality} mode). "
                            f"Vessels recognised: {', '.join(vessels) or 'none'}" + "".join(f"<p>{n}</p>" for n in notes))

    def _ai_task_in_pieces(self, logic, task, quality, offset):
        """One AI task on the scan, in memory-sized pieces along the slices (vesselpath.aipieces): one piece - the
        whole scan, exactly as before - when the memory allows; otherwise each piece is labelled with extra scan
        around it, only its middle is kept, and the kept parts are put back together. A piece that runs out of
        memory makes the next try use pieces half as long. Returns (label array, {value: class}, info)."""
        import SimpleITK as sitk
        import sitkUtils
        from vesselpath import aipieces

        img = self.case.image
        nx, ny, nz = img.GetSize()
        names = {}                        # class name -> label value, the same in every piece

        def run_piece(k0, k1):
            whole = (k0, k1) == (0, nz)
            node = self.volumeNode if whole else sitkUtils.PushVolumeToSlicer(
                sitk.RegionOfInterest(img, [nx, ny, k1 - k0], [0, 0, k0]), None, "VP AI piece")
            seg = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode", f"VP AI {task}" + ("" if whole else " piece"))
            keep_seg = False
            try:
                slicer.app.processEvents()
                try:
                    logic.process(node, seg, quality=quality, task=task)
                except Exception as e:
                    # not a memory problem: smaller pieces would not help
                    if type(e).__name__ == "InstallError" or "cancel" in str(e).lower() or "licen" in str(e).lower():
                        raise aipieces.StopPieces(str(e))
                    raise
                lab, cm = self.logic.segmentation_to_labels(seg, node)
                keep_seg = whole
            finally:
                if keep_seg:
                    seg.GetDisplayNode().SetVisibility(False)
                else:
                    slicer.mrmlScene.RemoveNode(seg)
                if not whole:
                    slicer.mrmlScene.RemoveNode(node)
            out = np.zeros(lab.shape, np.uint16)
            for v, cls in cm.items():
                out[lab == v] = names.setdefault(cls, offset + len(names) + 1)
            return out

        arr, info = aipieces.label_in_pieces(img.GetSize(), img.GetSpacing(), quality == "fast", run_piece,
                                             log=lambda m: self._say("AI labelling: " + m))
        return arr, {v: k for k, v in names.items()}, info

    # ------------------------------------------------------------------ 3. vessels
    def onFindVessels(self):
        if not self._need_case():
            return
        self._run("Finding vessels", self._find_vessels)

    def _find_vessels(self):
        seeds = self._points_lps(self.seedNode)
        detail = "max" if self.detailCombo.currentIndex == 0 else "main"
        keep = "connected" if self.keepCombo.currentIndex == 0 else "all"
        calcium = ("wall", "report", "off")[self.calciumCombo.currentIndex]
        seg = self.case.find_vessels(seeds, detail, keep, exclude_heart=self.excludeHeart.checked,
                                     bone_margin_mm=self.boneMargin.value, calcium=calcium,
                                     separate_artery_vein=self.avSeparate.checked,
                                     trace_faint=self.traceFaint.checked)
        if self.case.graph is not None:
            self._clear_results(everything=False)
        self._show_mask_as_segmentation(self.case.mask)
        src = "".join(f"<li><b>{k}</b>: {v}</li>" for k, v in seg.sources.items())
        st = seg.stats
        self.vesselText.setHtml(f"<b>{st['volume_ml']} mL of vessels, {st['pieces']} piece(s)</b><ul>{src}</ul>"
                                + "".join(f"<p style='color:#b06000'>{w}</p>" for w in seg.warnings))
        if getattr(self, "sVesselText", None) is not None:
            calc = f", {st.get('calcium_spots', 0)} calcium spot(s) kept out of the blood" if st.get("calcium_spots") else ""
            self.sVesselText.setHtml(f"<b>Found {st['volume_ml']} mL of vessels in {st['pieces']} piece(s){calc}.</b> "
                                     "They are shown in red in 3D. If something that is not a vessel is red, open "
                                     "'Fix the vessels' below; otherwise click Next."
                                     + "".join(f"<p style='color:#b06000'>{w}</p>" for w in seg.warnings))
            self._mark_done(1)

    def _show_mask_as_segmentation(self, mask_img):
        import sitkUtils

        old = slicer.mrmlScene.GetFirstNodeByName("VP vessels")
        if old:
            slicer.mrmlScene.RemoveNode(old)
        lab = sitkUtils.PushVolumeToSlicer(mask_img, None, "VP vessel mask", "vtkMRMLLabelMapVolumeNode")
        seg = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode", "VP vessels")
        seg.SetReferenceImageGeometryParameterFromVolumeNode(self.volumeNode)
        slicer.modules.segmentations.logic().ImportLabelmapToSegmentationNode(lab, seg)
        slicer.mrmlScene.RemoveNode(lab)
        if seg.GetSegmentation().GetNumberOfSegments():
            s = seg.GetSegmentation().GetNthSegment(0)
            s.SetName("vessels")
            s.SetColor(0.9, 0.2, 0.2)
        cs = getattr(self.case.seg, "calcium_mask", None) if self.case is not None and self.case.seg is not None else None
        if cs is not None:
            import SimpleITK as sitk

            if sitk.GetArrayViewFromImage(cs).any():
                lab2 = sitk_to_label(cs, "VP calcium mask")
                n0 = seg.GetSegmentation().GetNumberOfSegments()
                slicer.modules.segmentations.logic().ImportLabelmapToSegmentationNode(lab2, seg)
                slicer.mrmlScene.RemoveNode(lab2)
                if seg.GetSegmentation().GetNumberOfSegments() > n0:
                    s2 = seg.GetSegmentation().GetNthSegment(n0)
                    s2.SetName("calcium (vessel wall, not blood)")
                    s2.SetColor(1.0, 1.0, 0.85)
        seg.CreateClosedSurfaceRepresentation()
        self.segNode = seg

    def onEditSegmentation(self):
        seg = slicer.mrmlScene.GetFirstNodeByName("VP vessels")
        if seg is None:
            slicer.util.infoDisplay("Run 'Find vessels' first.")
            return
        slicer.util.selectModule("SegmentEditor")
        ed = slicer.modules.segmenteditor.widgetRepresentation().self().editor
        ed.setSegmentationNode(seg)
        for fn in ("setSourceVolumeNode", "setMasterVolumeNode"):
            if hasattr(ed, fn):
                getattr(ed, fn)(self.volumeNode)
                break
        slicer.util.infoDisplay("Fix leaks with Scissors / Erase / Islands (or Paint a missing vessel). Then come back "
                                "to VesselPath (green back-arrow in the toolbar) and click 'Build 3D model + network': "
                                "your changes are picked up automatically. Only change what the scan shows.")

    def onUseEdited(self):
        if not self._need_case():
            return
        self._run("Reading your edited vessels", self._use_edited)

    def _edited_vessel_mask(self):
        """The 'vessels' segment as it is now in Slicer (only that segment - never the calcium segment)."""
        import sitkUtils
        import SimpleITK as sitk

        seg = slicer.mrmlScene.GetFirstNodeByName("VP vessels")
        if seg is None or self.case is None or self.case.image is None:
            return None
        sid = seg.GetSegmentation().GetSegmentIdBySegmentName("vessels")
        if not sid:
            return None
        ids = vtk.vtkStringArray()
        ids.InsertNextValue(sid)
        lab = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLabelMapVolumeNode", "VP edited mask")
        try:
            slicer.modules.segmentations.logic().ExportSegmentsToLabelmapNode(seg, ids, lab, self.volumeNode)
            img = sitkUtils.PullVolumeFromSlicer(lab)
        finally:
            slicer.mrmlScene.RemoveNode(lab)
        img = sitk.Cast(img > 0, sitk.sitkUInt8)
        img.CopyInformation(self.case.image)
        return img

    def _take_edits_if_any(self) -> bool:
        """If the vessels were changed in the Segment Editor, use the changed version (automatically)."""
        import SimpleITK as sitk

        img = self._edited_vessel_mask()
        if img is None or self.case.mask is None:
            return False
        a = sitk.GetArrayViewFromImage(img)
        b = sitk.GetArrayViewFromImage(self.case.mask) > 0
        if a.shape != b.shape:
            self.vesselText.append("Could not compare the edited vessels with the found vessels (different grid); "
                                   "click 'Use my edited vessels' to use the edited version.")
            return False
        changed = int((a.astype(bool) != b).sum())
        if changed:
            self.case.set_mask(img)
            self.vesselText.append(f"Your Segment Editor changes ({changed} voxels) are used for the 3D model.")
            return True
        return False

    def _use_edited(self):
        if not self._take_edits_if_any():
            self.vesselText.append("No changes found in the vessels segment - nothing to update.")

    # ------------------------------------------------------------------ 4. model
    def onBuildModel(self):
        if not self._need_case():
            return
        if self.case.mask is None:
            slicer.util.infoDisplay(f"Find the vessels first (step {2 if self._simple else 3}).")
            return
        self._run("Building 3D model + network", self._build_model)

    def _blur_html(self) -> str:
        bc = getattr(self.case, "blur_report", None) or {}
        res = (self.case.graph.meta.get("resolution") if self.case.graph is not None else None) or {}
        if bc.get("applied"):
            b_, mv = bc.get("blur", {}), bc.get("wall_moved_outward_mm", {})
            txt = (f"Scanner blur {b_.get('sigma_inplane_mm')} mm in-plane, {b_.get('sigma_slice_mm')} mm across slices; "
                   f"walls moved back out by median {mv.get('median')} mm (max {mv.get('max')} mm)<br>")
        elif bc:
            txt = f"Blur correction not applied: {bc.get('reason', '')}<br>"
        else:
            txt = ""
        if res:
            txt += (f"{res.get('segments_under_3_voxels_across')} of {res.get('of')} segments are under 3 voxels across "
                    "(size less certain; each outlet's \u00b1 is in the export)<br>")
        return txt

    def _build_model(self):
        took_edits = self._take_edits_if_any()   # edits made in the Segment Editor are picked up automatically
        g = self.case.build_model(self.smoothIter.value, blur_correction=self.blurCorrect.checked)
        self.case.estimate_flow(None, self.kindCombo.currentText, self.exponent.value,
                                self.inflowRate.value or None)
        try:
            self.case.find_abnormalities()
        except Exception as ex:   # the model is still usable without this check
            _log_error("find_abnormalities", ex)
        self.case.save()
        self._show_surface()
        self._show_network()
        self._fill_names()
        self._fill_findings()
        rep = self.case.surface_report
        sm = g.summary()
        dev = rep.get("deviation_from_voxel_boundary_mm", {})
        self.modelText.setHtml(
            f"<b>{sm['segments']} vessel segments, {sm['branch_points']} branch points, {sm['vessel_ends']} ends, "
            f"{sm['separate_pieces']} separate piece(s), {sm['independent_loops']} loop(s)</b><br>"
            f"Total centreline {sm['total_centerline_length_mm']:.0f} mm; diameters "
            f"{2 * sm['smallest_radius_mm']:.1f}-{2 * sm['largest_radius_mm']:.1f} mm<br>"
            f"Surface: {rep['triangles']} triangles, watertight: {rep['open_or_nonmanifold_edges'] == 0}; smoothing moved "
            f"it by {dev.get('mean', 0):.2f} mm on average (max {dev.get('max', 0):.2f} mm), volume change "
            f"{rep.get('volume_change_percent', 0):.2f}%<br>"
            + self._blur_html()
            + (f"Not filled with contrast in this scan: {', '.join(g.meta.get('vessels_without_contrast', []))}<br>"
               if g.meta.get("vessels_without_contrast") else "")
            + f"Saved in {self.case.folder}")
        self._flow_text()
        if getattr(self, "sModelText", None) is not None:
            fs = (self.case.findings or {}).get("summary", {})
            self.sModelText.setHtml(("<b>Your changes from the fixing tools were used.</b><br>" if took_edits else "")
                                    + self.modelText.toHtml() + "<br><b>Abnormal-looking places:</b> "
                                    + (", ".join(f"{v} {k.replace('_', ' ')}" for k, v in fs.items()) or "none found")
                                    + " (see step 4)")
            self._mark_done(2)
            self._centre_3d()

    def _model(self, key, pd, color=(1, 0, 0), opacity=1.0, ras=True):
        old = self.models.get(key)
        if old is not None and slicer.mrmlScene.IsNodePresent(old):
            slicer.mrmlScene.RemoveNode(old)
        m = slicer.modules.models.logic().AddModel(_to_ras_polydata(pd) if ras else pd)
        m.SetName("VP " + key)
        d = m.GetDisplayNode()
        d.SetColor(*color)
        d.SetOpacity(opacity)
        try:
            d.SetVisibility2D(True)
        except Exception:
            pass
        self.models[key] = m
        return m

    def _show_surface(self):
        seg = slicer.mrmlScene.GetFirstNodeByName("VP vessels")
        if seg is not None and seg.GetDisplayNode():
            seg.GetDisplayNode().SetVisibility3D(False)
        self._model("vessel surface", self.case.surface, (0.9, 0.45, 0.45), self.opacity.value / 100.0)

    def onOpacity(self, v):
        m = self.models.get("vessel surface")
        if m is not None and m.GetDisplayNode():
            m.GetDisplayNode().SetOpacity(v / 100.0)

    def _show_network(self):
        if self.case is None or self.case.graph is None:
            return
        g = self.case.graph
        pts = vtk.vtkPoints()
        lines = vtk.vtkCellArray()
        val = vtk.vtkFloatArray()
        val.SetName("value")
        mode = self.colorCombo.currentIndex
        for e in g.edges.values():
            ids = [pts.InsertNextPoint(*_ras(p)) for p in e.pts]
            pl = vtk.vtkPolyLine()
            pl.GetPointIds().SetNumberOfIds(len(ids))
            for k, i in enumerate(ids):
                pl.GetPointIds().SetId(k, i)
            lines.InsertNextCell(pl)
            if mode == 0:
                val.InsertNextValue(SYSTEM_CODES.get(e.system, 0))
            elif mode == 1:
                val.InsertNextValue(2 * float(np.median(e.radius)))
            else:
                val.InsertNextValue(float(e.flow_fraction or 0.0))
        pd = vtk.vtkPolyData()
        pd.SetPoints(pts)
        pd.SetLines(lines)
        pd.GetCellData().SetScalars(val)
        m = self._model("network", pd, (0.1, 0.1, 0.8), 1.0, ras=False)
        d = m.GetDisplayNode()
        d.SetLineWidth(3)
        d.SetScalarVisibility(True)
        d.SetActiveScalarName("value")
        d.SetActiveAttributeLocation(vtk.vtkAssignAttribute.CELL_DATA)
        if mode == 0:
            ct = self.logic.system_color_table()
            d.SetAndObserveColorNodeID(ct.GetID())
            d.SetScalarRangeFlag(slicer.vtkMRMLDisplayNode.UseManualScalarRange)
            d.SetScalarRange(0, len(SYSTEM_CODES) - 1)
        else:
            d.SetAndObserveColorNodeID("vtkMRMLColorTableNodeRainbow")
            d.SetScalarRangeFlag(slicer.vtkMRMLDisplayNode.UseDataScalarRange)
        self._show_flow_arrows()

    def _show_flow_arrows(self):
        g = self.case.graph
        P = vtk.vtkPoints()
        V = vtk.vtkFloatArray()
        V.SetNumberOfComponents(3)
        V.SetName("dir")
        S = vtk.vtkFloatArray()
        S.SetName("size")
        for e in g.edges.values():
            if e.flow == 0 or len(e.pts) < 3 or e.length < 3:
                continue
            k = len(e.pts) // 2
            t = e.pts[min(k + 1, len(e.pts) - 1)] - e.pts[max(k - 1, 0)]
            t = t / (np.linalg.norm(t) or 1) * e.flow
            P.InsertNextPoint(*_ras(e.pts[k]))
            V.InsertNextTuple3(-t[0], -t[1], t[2])
            S.InsertNextValue(max(1.0, 1.2 * float(e.radius[k])))
        pd = vtk.vtkPolyData()
        pd.SetPoints(P)
        pd.GetPointData().AddArray(V)
        pd.GetPointData().AddArray(S)
        pd.GetPointData().SetActiveVectors("dir")
        pd.GetPointData().SetActiveScalars("size")
        arrow = vtk.vtkArrowSource()
        gl = vtk.vtkGlyph3D()
        gl.SetInputData(pd)
        gl.SetSourceConnection(arrow.GetOutputPort())
        gl.SetVectorModeToUseVector()
        gl.SetScaleModeToScaleByScalar()
        gl.OrientOn()
        gl.Update()
        self._model("flow arrows", gl.GetOutput(), (1.0, 0.85, 0.0), 1.0, ras=False)

    # ------------------------------------------------------------------ 5. flow
    def onFlow(self):
        if not self._need_graph():
            return

        def go():
            self.case.estimate_flow(self._points_lps(self.inflowNode), self.kindCombo.currentText,
                                    self.exponent.value, self.inflowRate.value or None)
            self._show_network()
            self._fill_names()
            self._flow_text()

        self._run("Estimating flow", go)

    def _flow_text(self):
        rep = self.case.flow_report or {}
        pieces = rep.get("pieces", [])
        big = sorted(pieces, key=lambda p: -p["nodes"])[:3]
        self.flowText.setHtml(
            f"<b>Flow direction estimated for {len(pieces)} vessel piece(s)</b> - {rep.get('heart_hint') or 'heart position unknown'}.<br>"
            "Yellow arrows show the estimated direction. Segments in loops are marked 'LOOP - uncertain'.<br>"
            + "<br>".join(f"piece with {p['nodes']} nodes: blood enters at node(s) {p['inflow_nodes']} "
                          f"({'automatic guess' if p['auto'] else 'your point'}, {p.get('kind')})" for p in big)
            + "<br><i>This is an estimate from vessel sizes and anatomy; a CT/MR angiogram does not measure flow.</i>")

    # ------------------------------------------------------------------ 6. names
    def _fill_names(self):
        g = self.case.graph
        edges = sorted(g.edges.values(), key=lambda e: (e.name_source not in ("user", "AI label"), -float(np.median(e.radius))))
        self.review_ids = [e.id for e in edges]
        t = self.namesTable
        t.setRowCount(len(edges))
        for r, e in enumerate(edges):
            fl = "unknown" if e.flow == 0 else (f"{100 * (e.flow_fraction or 0):.1f}%" + (" LOOP?" if "loop" in e.flags else ""))
            vals = [str(e.id), e.name, e.name_source + (" (confirmed)" if e.name_confirmed else ""), e.system,
                    f"{2 * float(np.median(e.radius)):.2f}", fl, e.name_reason]
            for c, v in enumerate(vals):
                t.setItem(r, c, qt.QTableWidgetItem(v))
        t.resizeColumnsToContents()

    def _focus(self, p_lps, eid=None):
        r = _ras(p_lps)
        slicer.modules.markups.logic().JumpSlicesToLocation(r[0], r[1], r[2], True)
        try:
            v = slicer.app.layoutManager().threeDWidget(0).threeDView()
            v.setFocalPoint(r[0], r[1], r[2])
        except Exception:
            pass
        if eid is not None:
            e = self.case.graph.edges[eid]
            pd = self._tube(e.pts, max(0.6, 0.35 * float(np.median(e.radius))))
            self._model("selected segment", pd, (0.0, 1.0, 1.0), 1.0)

    def _tube(self, P, radius):
        pts = vtk.vtkPoints()
        for p in P:
            pts.InsertNextPoint(*p)
        pl = vtk.vtkPolyLine()
        pl.GetPointIds().SetNumberOfIds(len(P))
        for k in range(len(P)):
            pl.GetPointIds().SetId(k, k)
        ca = vtk.vtkCellArray()
        ca.InsertNextCell(pl)
        pd = vtk.vtkPolyData()
        pd.SetPoints(pts)
        pd.SetLines(ca)
        tf = vtk.vtkTubeFilter()
        tf.SetInputData(pd)
        tf.SetRadius(radius)
        tf.SetNumberOfSides(12)
        tf.Update()
        return tf.GetOutput()

    def _describe(self, e):
        fl = {1: "a -> b", -1: "b -> a", 0: "unknown"}[e.flow]
        return (f"<b>#{e.id}: {e.name}</b><br>Name source: <b>{e.name_source}</b> - {e.name_reason}<br>"
                f"Type: {e.system} ({e.system_source})<br>Diameter (median): {2 * float(np.median(e.radius)):.2f} mm"
                + (f" \u00b1{2 * e.radius_uncertainty_mm:.2f} mm ({e.voxels_across} voxels across"
                   + ("" if e.resolved else " - under 3, size less certain") + ")"
                   if getattr(e, "radius_uncertainty_mm", None) is not None else "")
                + f", length {e.length:.1f} mm<br>Flow: {fl}, share {100 * (e.flow_fraction or 0):.2f}%"
                + (f" (range {100 * e.flow_fraction_range[0]:.2f}-{100 * e.flow_fraction_range[1]:.2f}%)"
                   if getattr(e, "flow_fraction_range", None) else "")
                + f" - {e.flow_source}<br>"
                f"AI labels along it: {e.labels}<br>Flags: {', '.join(e.flags) or 'none'}")

    def onInspect(self):
        if self._busy or self.case is None or self.case.graph is None or self.inspectNode.GetNumberOfControlPoints() == 0:
            return
        p = self._points_lps(self.inspectNode)[-1]
        eid, k, d = self.case.graph.nearest(p)
        e = self.case.graph.edges[eid]
        html = self._describe(e) + f"<br><i>(your click was {d:.1f} mm from this vessel's centreline)</i>"
        self.nameText.setHtml(html)
        self._inspected = eid
        if getattr(self, "sInspectText", None) is not None:
            self.sInspectText.setHtml(html)
        self._focus(e.pts[k], eid)

    def onNameRowSelected(self):
        rows = self.namesTable.selectionModel().selectedRows()
        if not rows:
            return
        eid = int(self.namesTable.item(rows[0].row(), 0).text())
        self.review_pos = self.review_ids.index(eid) if eid in self.review_ids else -1
        e = self.case.graph.edges[eid]
        self.nameText.setHtml(self._describe(e))
        self._focus(e.pts[len(e.pts) // 2], eid)

    def onReview(self, step):
        if not self.review_ids:
            return
        self.review_pos = (self.review_pos + step) % len(self.review_ids)
        self.namesTable.selectRow(self.review_pos)

    def _selected_edge(self):
        rows = self.namesTable.selectionModel().selectedRows()
        if not rows:
            slicer.util.infoDisplay("Select a vessel in the table (or click one with 'What is this vessel?').")
            return None
        return int(self.namesTable.item(rows[0].row(), 0).text())

    def onConfirmName(self):
        eid = self._selected_edge()
        if eid is None:
            return
        e = self.case.graph.edges[eid]
        self.case.set_user_name(eid, e.name, e.system)
        self._fill_names()

    def onRename(self):
        eid = self._selected_edge()
        if eid is None:
            return
        self._rename(eid)

    def _rename(self, eid):
        e = self.case.graph.edges[eid]
        name = qt.QInputDialog.getText(None, "Rename vessel", "Name for this vessel segment:", qt.QLineEdit.Normal, e.name)
        if name:
            systems = list(SYSTEM_CODES)
            sys_ = qt.QInputDialog.getItem(None, "Vessel type", "Type:", systems, max(0, systems.index(e.system) if e.system in systems else 0), False)
            self.case.set_user_name(eid, name, sys_ or None)
            self._fill_names()
            return True
        return False

    # ------------------------------------------------------------------ 7. path
    def onFindings(self):
        if not self._need_graph():
            return

        def go():
            self.case.find_abnormalities()
            self._fill_findings()

        self._run("Looking for abnormal places", go)

    def _fill_findings(self):
        res = self.case.findings or {}
        F = res.get("findings", [])
        t = self.findTable
        t.setRowCount(len(F))
        for r, f in enumerate(F):
            size = ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in list(f["size"].items())[:3])
            vals = [str(f["id"]), f["title"], f["vessel"], f["confidence"], size, f["rule"][:120]]
            for c, v in enumerate(vals):
                t.setItem(r, c, qt.QTableWidgetItem(str(v)))
        t.resizeColumnsToContents()
        sm = res.get("summary", {})
        html = (("<b>" + (", ".join(f"{v} {k.replace('_', ' ')}" for k, v in sm.items()) or "nothing found")
                 + "</b><br>" + "<br>".join(res.get("notes", []))))
        self.findText.setHtml(html)
        if getattr(self, "sFindTable", None) is not None:
            st = self.sFindTable
            st.setRowCount(len(F))
            self._sFindIds = [f["id"] for f in F]
            for r, f in enumerate(F):
                size = ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in list(f["size"].items())[:2])
                for c, v in enumerate((f["title"], f["vessel"], f["confidence"], size)):
                    st.setItem(r, c, qt.QTableWidgetItem(str(v)))
            st.resizeColumnsToContents()
            self.sFindText.setHtml(html + "<br><i>Click a row to fly to the place in 3D.</i>")

    def onFindingSelected(self):
        rows = self.findTable.selectionModel().selectedRows()
        if not rows or not self.case or not self.case.findings:
            return
        self._show_finding(int(self.findTable.item(rows[0].row(), 0).text()), self.findText)

    def onSimpleFindingSelected(self):
        rows = self.sFindTable.selectionModel().selectedRows()
        if not rows or not self.case or not self.case.findings:
            return
        r = rows[0].row()
        if 0 <= r < len(self._sFindIds):
            self._show_finding(self._sFindIds[r], self.sFindText)

    def _show_finding(self, fid, text):
        f = next((x for x in self.case.findings["findings"] if x["id"] == fid), None)
        if f is None:
            return
        src = "".join(f"<li>{s['what']}" + (f" - <a href='{s['url']}'>{s['url']}</a>" if s["url"] else "") + "</li>"
                      for s in f["sources"])
        text.setHtml(
            f"<b>{f['title']}</b> ({f['confidence']} confidence)<br>Where: {f['vessel']} at LPS {f['where_lps']}<br>"
            f"Numbers: {f['size']}<br><b>Rule:</b> {f['rule']}<br><b>Check:</b> {f['check']}<br>"
            + ("Notes: " + "; ".join(f["notes"]) + "<br>" if f.get("notes") else "") + f"<b>Sources:</b><ul>{src}</ul>")
        self._focus(np.array(f["where_lps"]), f["edges"][0] if f.get("edges") and f["edges"][0] in self.case.graph.edges else None)
        self._marker(np.array(f["where_lps"]), f"#{f['id']}")

    def _marker(self, p_lps, label):
        node = slicer.mrmlScene.GetFirstNodeByName("VP finding")
        if node is None:
            node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", "VP finding")
            node.CreateDefaultDisplayNodes()
            if node.GetDisplayNode():
                node.GetDisplayNode().SetSelectedColor(1.0, 0.2, 1.0)
        node.RemoveAllControlPoints()
        r = _ras(p_lps)
        node.AddControlPoint(vtk.vtkVector3d(r[0], r[1], r[2]), label)

    def onFindRoutes(self):
        if not self._need_graph():
            return
        if self.startNode.GetNumberOfControlPoints() == 0 or self.endNode.GetNumberOfControlPoints() == 0:
            slicer.util.infoDisplay("Place a start point and an end point on the vessels first.")
            return
        self._run("Finding routes", self._find_routes)

    def _find_routes(self):
        a = self._points_lps(self.startNode)[-1]
        b = self._points_lps(self.endNode)[-1]
        avoid = ("heart",) if self.avoidHeart.checked else ()
        rs = self.case.find_routes(a, b, max_routes=20, avoid=avoid)
        self.routes = rs.routes
        snap = f"(your points were {rs.snap_distance[0]:.1f} and {rs.snap_distance[1]:.1f} mm from the nearest vessel centreline)"
        if not rs.connected:
            gp = rs.gap or {}
            self.routeText.setText(f"NO PATH: the two points are on separate pieces of the vessel model {snap}. "
                                   f"Closest approach between the pieces: {gp.get('wall_to_wall_gap_mm')} mm wall to wall "
                                   f"near {gp.get('point_on_start_piece')} (LPS mm). {gp.get('hint', '')}")
            if gp.get("point_on_start_piece"):
                self._focus(np.array(gp["point_on_start_piece"]))
        else:
            self.routeText.setText(f"{rs.message} {snap}. Pick one in the table.")
        t = self.routesTable
        t.setRowCount(len(rs.routes))
        for r, rt in enumerate(rs.routes):
            notes = ", ".join(rt.flags)
            from vesselpath import findings as fnd

            on = fnd.findings_on_route(self.case.findings, rt, self.case.graph) if self.case.findings else None
            ab = "not checked" if on is None else (", ".join(sorted(set(x["kind"] for x in on))) or "none")
            vals = [str(r + 1), f"{rt.length:.1f}", f"{2 * rt.min_radius:.2f}", str(len(rt.node_ids)), ab,
                    " > ".join(rt.names), notes]
            for c, v in enumerate(vals):
                t.setItem(r, c, qt.QTableWidgetItem(v))
        t.resizeColumnsToContents()
        if getattr(self, "sRoutes", None) is not None:
            st_ = self.sRoutes
            st_.setRowCount(len(rs.routes))
            for r in range(len(rs.routes)):
                for c, col in enumerate((0, 1, 2, 4, 5)):
                    st_.setItem(r, c, qt.QTableWidgetItem(t.item(r, col).text() if t.item(r, col) else ""))
            st_.resizeColumnsToContents()
            self.sRouteText.setText(self.routeText.text)
        if rs.routes:
            t.selectRow(0)
            if getattr(self, "sRoutes", None) is not None:
                self.sRoutes.selectRow(0)

    def onRouteSelected(self):
        rows = self.routesTable.selectionModel().selectedRows()
        if not rows or not self.routes:
            return
        rt = self.routes[rows[0].row()]
        self._model("route", self._tube(rt.pts, 0.8), (0.1, 0.9, 0.2), 1.0)

    def onMakeDomain(self):
        rows = self.routesTable.selectionModel().selectedRows()
        if not rows or not self.routes:
            slicer.util.infoDisplay("Find routes and select one first.")
            return
        rt = self.routes[rows[0].row()]
        self._run("Cutting the CFD domain", lambda: self._make_domain(rt))

    def _make_domain(self, rt):
        boundary = "wall" if self.stubEnd.currentIndex == 0 else "opening"
        d = self.case.make_domain(rt, self.stubLen.value, boundary)
        self.domain = d
        from vesselpath import export

        export.opening_flow(d, self.case.graph)
        self.logic.show_domain(self, d)
        t = self.branchTable
        t.setRowCount(len(d.side_branches))
        for r, b in enumerate(d.side_branches):
            flow = ""
            for p in d.patches:
                if p.get("cut") == b.get("cut"):
                    flow = p.get("blood_flow", "")
            vals = [b["name"], b["name_source"], str(b["angle_to_path_deg"]), str(b["stub_requested_mm"]),
                    str(b.get("stub_actual_mm")), str(b.get("diameter_at_cut_mm", "")), flow, "; ".join(b["notes"])]
            for c, v in enumerate(vals):
                t.setItem(r, c, qt.QTableWidgetItem(v))
        t.resizeColumnsToContents()
        ck = d.checks
        ok = ck.get("ok")
        def _pm(p):
            u = p.get("radius_uncertainty_mm")
            return "" if u is None else f" \u00b1{2 * u:.2f}"

        def _rg(p):
            r = p.get("flow_fraction_range_5_95")
            return "" if not r else f" (range {r[0]:.3f}-{r[1]:.3f})"
        bounds = "".join(f"<li>{p['cfd_name']}: {p['role']}, d_eq {p['diameter_equivalent_mm']:.2f}{_pm(p)} mm, "
                         f"blood flow {p.get('blood_flow')}, share {p.get('flow_fraction_of_inflow')}{_rg(p)}, "
                         f"vessel: {p.get('vessel_name', '')}</li>"
                         for p in d.patches if p["id"])
        self.domainText.setHtml(
            f"<b style='color:{'green' if ok else 'red'}'>{'READY FOR CFD' if ok else 'NOT READY - see problems'}</b> - "
            f"watertight {ck.get('watertight')}, one piece {ck.get('pieces') == 1}, normals outward {ck.get('normals_outward')}, "
            f"self-intersections {'not checked (too large)' if ck.get('self_intersecting_pairs') == -1 else ck.get('self_intersecting_pairs')}, clean flat cuts {ck.get('cuts_planned_clean')}/{ck.get('cuts_total')}"
            f"<ul>{bounds}</ul>" + "".join(f"<p style='color:red'>{w}</p>" for w in d.warnings))
        if getattr(self, "sDomainText", None) is not None:
            self.sDomainText.setHtml(self.domainText.toHtml())
            if ok:
                self._mark_done(4)

    def onExport(self):
        if self.domain is None:
            slicer.util.infoDisplay("Make a CFD domain first.")
            return

        def go():
            res = self.case.export(self.domain, self.exportName.text or "path")
            folder = os.path.dirname(res["files"][0])
            self.domainText.append(f"<p><b>Exported {len(res['files'])} files to:</b> {folder}</p>")
            self._last_export = folder
            if getattr(self, "sDomainText", None) is not None:
                self.sDomainText.append(f"<p><b>Exported {len(res['files'])} files to:</b> {folder}</p>")

        self._run("Exporting", go)

    def onOpenFolder(self):
        folder = getattr(self, "_last_export", None) or (self.case.folder if self.case else OUTPUT)
        qt.QDesktopServices.openUrl(qt.QUrl.fromLocalFile(folder))

    # ------------------------------------------------------------------ 8. dataset
    def onDataset(self):
        if not self._need_graph():
            return

        def go():
            from vesselpath.dataset import DatasetSettings

            st = DatasetSettings(n_samples=self.dsN.value, length_mm=self.dsLen.value, length_tolerance_mm=self.dsTol.value,
                                 direction=self.dsDir.currentText, branch_choice=self.dsBranch.currentText,
                                 min_diameter_mm=self.dsMinD.value, max_diameter_mm=self.dsMaxD.value or 1e9,
                                 systems=["systemic artery", "pulmonary artery"] if self.dsArteries.checked else None,
                                 max_overlap=self.dsOverlap.value, stub_mm=self.stubLen.value,
                                 stub_boundary="wall" if self.stubEnd.currentIndex == 0 else "opening", seed=self.dsSeed.value,
                                 abnormal=("any", "only_abnormal", "only_normal")[self.dsAbn.currentIndex])
            if st.abnormal != "any" and not self.case.findings:
                self.case.find_abnormalities()
            summ = self.case.make_dataset(st)
            self.dsText.setHtml(
                f"<b>{summ['samples_made']} of {summ['requested']} paths made</b> in {summ['seconds']} s "
                f"({summ['attempts']} attempts).<br>Folder: {os.path.dirname(summ['manifest'])}<br>"
                f"Rejected attempts by reason: {summ['rejected_by_reason']}<br><i>{summ['note']}</i>")
            self._last_export = os.path.dirname(summ["manifest"])
            if getattr(self, "sDsText", None) is not None:
                self.sDsText.setHtml(self.dsText.toHtml())
                if summ["samples_made"]:
                    self._mark_done(5)

        self._run("Generating dataset", go)

    # ------------------------------------------------------------------ 9. self-test
    def onSelfTest(self):
        def go():
            from vesselpath import selftest

            rep = selftest.run()
            rows = "".join(f"<li style='color:{'green' if r['ok'] else 'red'}'>{'PASS' if r['ok'] else 'FAIL'} - "
                           f"{r['test']} <i>({r['detail'][:160]})</i></li>" for r in rep["results"])
            self.testText.setHtml(f"<b>{rep['summary']}</b><ul>{rows}</ul>")
            with open(os.path.join(OUTPUT, "selftest_report.json"), "w", encoding="utf-8") as f:
                json.dump(rep, f, indent=2)
            fails = [r["test"] for r in rep["results"] if not r["ok"]]
            slicer.util.infoDisplay(f"Self-test: {rep['summary']}" + ("\n\nFailed: " + "; ".join(fails) +
                                    "\n\nPlease send output\\selftest_report.json." if fails else ""))

        os.makedirs(OUTPUT, exist_ok=True)
        self._run("Self-test", go)

    # ------------------------------------------------------------------ guards
    def _need_case(self):
        if self.case is None or self.case.image is None:
            slicer.util.infoDisplay("Load a scan first (step 1).")
            return False
        return True

    def _need_graph(self):
        if self.case is None or self.case.graph is None:
            slicer.util.infoDisplay(f"Build the 3D model first (step {3 if self._simple else 4}).")
            return False
        return True


class VesselPathLogic(ScriptedLoadableModuleLogic):
    def segmentation_to_labels(self, segNode, refVolume, offset=0):
        """AI segmentation node -> (label array on the scan grid, {label value: class name}).

        Bones, muscles, enhancing organs, heart and lungs are exported as groups; every vessel class and a few
        body-region landmarks individually.  Each export is binarised, so it does not matter how Slicer numbers
        segments inside an export."""
        from vesselpath import naming

        seg = segNode.GetSegmentation()
        by_class = {}
        for i in range(seg.GetNumberOfSegments()):
            sid = seg.GetNthSegmentID(i)
            name = seg.GetSegment(sid).GetName()
            cls = sid if ("_" in sid or sid.islower()) else name.lower().replace(" ", "_")
            by_class.setdefault(cls, []).append(sid)
        groups = {}
        for cls, sids in by_class.items():
            if cls in naming.TS_VESSELS and naming.TS_VESSELS[cls][1] != "heart":
                groups[cls] = sids
            elif cls in ("hip_left", "hip_right", "femur_left", "femur_right", "sacrum", "skull", "humerus_left",
                         "humerus_right", "brain", "liver", "kidney_left", "kidney_right", "thyroid_gland",
                         "urinary_bladder", "spleen"):
                groups[cls] = sids          # landmarks for 'which body regions are in the scan' (+ bone/organ role)
            elif naming.is_bone(cls):
                groups.setdefault("bone_union", []).extend(sids)
            elif cls in naming.MUSCLE_CLASSES:
                groups.setdefault("muscle_union", []).extend(sids)
            elif cls in naming.HEART_CLASSES:
                groups.setdefault("heart", []).extend(sids)
            elif cls.startswith("lung_"):
                groups.setdefault("lung_union", []).extend(sids)
            elif cls in naming.ENHANCING_ORGANS:
                groups.setdefault("organ_union", []).extend(sids)
        arr = None
        cmap = {}
        # paint groups first, individual classes last (they win where they overlap)
        order = sorted(groups, key=lambda k: (not k.endswith("_union"), k))
        for k, cls in enumerate(order):
            ids = vtk.vtkStringArray()
            for sid in groups[cls]:
                ids.InsertNextValue(sid)
            lab = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLabelMapVolumeNode", "VP AI tmp")
            slicer.modules.segmentations.logic().ExportSegmentsToLabelmapNode(segNode, ids, lab, refVolume)
            a = slicer.util.arrayFromVolume(lab) > 0
            slicer.mrmlScene.RemoveNode(lab)
            if arr is None:
                arr = np.zeros(a.shape, np.uint16)
            value = offset + k + 1
            arr[a] = value
            cmap[value] = cls
        if arr is None:
            arr = np.zeros(slicer.util.arrayFromVolume(refVolume).shape, np.uint16)
        return arr, cmap

    def system_color_table(self):
        node = slicer.mrmlScene.GetFirstNodeByName("VP vessel types")
        if node is None:
            node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLColorTableNode", "VP vessel types")
            node.SetTypeToUser()
            node.SetNumberOfColors(len(SYSTEM_CODES))
            for name, code in SYSTEM_CODES.items():
                c = SYSTEM_COLORS[code]
                node.SetColor(code, name, c[0], c[1], c[2], 1.0)
        return node

    def show_domain(self, widget, d):
        import vtk as _v

        colors = {"inlet": (0.1, 0.4, 1.0), "outlet": (0.1, 0.8, 0.2), "opening": (0.9, 0.9, 0.1), "wall": (1.0, 0.65, 0.0)}
        for key in list(widget.models):
            if key.startswith("domain"):
                n = widget.models.pop(key)
                if slicer.mrmlScene.IsNodePresent(n):
                    slicer.mrmlScene.RemoveNode(n)
        from vesselpath.export import _patch_polydata

        for p in d.patches:
            sub = _patch_polydata(d.surface, p["id"])
            if p["id"] == 0:
                widget._model("domain wall", sub, (0.85, 0.2, 0.2), 0.8)
            else:
                widget._model(f"domain {p.get('cfd_name', p['name'])}", sub, colors.get(p.get("role", "wall"), (1, 1, 0)), 1.0)
        vs = widget.models.get("vessel surface")
        if vs is not None and vs.GetDisplayNode():
            vs.GetDisplayNode().SetOpacity(0.12)
