# VesselPath setup helper - runs INSIDE 3D Slicer:
#   Slicer.exe --no-splash --no-main-window --python-script install_parts.py "<VesselPath folder>" <stage>
# stage 1: Slicer extensions (SlicerVMTK, TotalSegmentator, SegmentEditorExtraEffects) + Python packages
# stage 2: PyTorch + TotalSegmentator Python package + AI model weights + VesselPath self-test
# Everything goes inside the VesselPath folder. Every step is written to setup\logs\.
import json
import os
import subprocess
import sys
import sysconfig
import time
import traceback

ROOT = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STAGE = sys.argv[2] if len(sys.argv) > 2 else "1"
LOGDIR = os.path.join(ROOT, "setup", "logs")
os.makedirs(LOGDIR, exist_ok=True)
LOG = os.path.join(LOGDIR, f"install_stage{STAGE}.log")
STATUS = os.path.join(LOGDIR, f"install_stage{STAGE}_status.json")
status = {"stage": STAGE, "ok": False, "steps": {}}


def log(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + str(msg)
    print(line)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def step(name, ok, detail=""):
    status["steps"][name] = {"ok": bool(ok), "detail": str(detail)}
    log(("OK   " if ok else "FAIL ") + name + (": " + str(detail) if detail else ""))


exit_code = 1
try:
    import slicer

    log(f"=== stage {STAGE} | Slicer {slicer.app.applicationVersion} rev {slicer.app.revision} | home {slicer.app.slicerHome}")
    log(f"Python {sys.version.split()[0]} | VesselPath folder {ROOT}")

    # Keep Slicer's temporary + cache files on this drive (C: may be nearly full)
    tmp = os.path.join(ROOT, "setup", "tmp")
    cache = os.path.join(ROOT, "setup", "cache")
    os.makedirs(tmp, exist_ok=True)
    os.makedirs(cache, exist_ok=True)
    slicer.app.temporaryPath = tmp
    slicer.app.cachePath = cache
    step("temporary/cache folders", True, f"{tmp} | {cache}")

    # Never block on a confirmation dialog during unattended setup: the user already approved this install.
    slicer.util.confirmOkCancelDisplay = lambda *a, **k: True
    slicer.util.confirmYesNoDisplay = lambda *a, **k: True

    if STAGE == "1":
        em = slicer.app.extensionsManagerModel()
        em.interactive = False
        step("extensions folder", True, em.extensionsInstallPath())
        ok = em.updateExtensionsMetadataFromServer(True, True)
        step("contact Slicer extensions server", ok)
        for name in ["SlicerVMTK", "TotalSegmentator", "SegmentEditorExtraEffects"]:
            if em.isExtensionInstalled(name):
                step(f"extension {name}", True, "already installed")
                continue
            ok = em.installExtensionFromServer(name, False)  # restart=False
            try:
                em.waitForAllTasksCompletion()
            except Exception:
                pass
            step(f"extension {name}", ok and em.isExtensionInstalled(name))
        for module, package in [("scipy", "scipy"), ("skimage", "scikit-image"), ("networkx", "networkx"),
                                ("pydicom", "pydicom")]:
            try:
                __import__(module)
                step(f"python package {package}", True, "already available")
            except ImportError:
                slicer.util.pip_install(package)
                __import__(module)
                step(f"python package {package}", True, "installed")
        status["ok"] = all(s["ok"] for s in status["steps"].values())

    elif STAGE == "2":
        # PyTorch (GPU build if an NVIDIA driver is present, otherwise CPU build)
        import PyTorchUtils

        tl = PyTorchUtils.PyTorchUtilsLogic()
        if not tl.torchInstalled():
            log("installing PyTorch (this is the big download)...")
            tl.installTorch(askConfirmation=False)
        import torch

        gpu = torch.cuda.is_available()
        step("PyTorch", True, f"{torch.__version__} | GPU: " + (torch.cuda.get_device_name(0) if gpu else "none (CPU only - AI step will be slow)"))
        status["gpu"] = torch.cuda.get_device_name(0) if gpu else None

        # TotalSegmentator python package (+ nnunetv2)
        import TotalSegmentator as TSModule

        tsl = TSModule.TotalSegmentatorLogic()
        tsl.setupPythonRequirements()
        step("TotalSegmentator python package", True)

        # Model weights -> VesselPath\models\totalsegmentator
        env = dict(os.environ)
        env["TOTALSEG_HOME_DIR"] = os.path.join(ROOT, "models", "totalsegmentator")
        env["TOTALSEG_WEIGHTS_PATH"] = os.path.join(ROOT, "models", "totalsegmentator", "weights")
        os.makedirs(env["TOTALSEG_WEIGHTS_PATH"], exist_ok=True)
        exe = os.path.join(sysconfig.get_path("scripts"), "totalseg_download_weights" + (".exe" if os.name == "nt" else ""))
        tasks = ["total", "total_fast", "headneck_bones_vessels", "lung_vessels", "total_mr"]
        for task in tasks:
            try:
                r = subprocess.run([exe, "-t", task], env=env, capture_output=True, text=True, timeout=3 * 3600)
                step(f"AI model '{task}'", r.returncode == 0, (r.stdout + r.stderr)[-300:].strip())
            except Exception as e:
                step(f"AI model '{task}'", False, e)

        # VesselPath self-test (core engine on known tube shapes) - only if the add-on is already in place
        addon = os.path.join(ROOT, "addon", "VesselPath")
        required = ["PyTorch", "TotalSegmentator python package", "AI model 'total'"]
        if os.path.isdir(os.path.join(addon, "vesselpath")):
            sys.path.insert(0, addon)
            try:
                from vesselpath import selftest

                report = selftest.run()
                step("VesselPath self-test", report["ok"], report["summary"])
                with open(os.path.join(LOGDIR, "selftest_report.json"), "w", encoding="utf-8") as f:
                    json.dump(report, f, indent=2)
            except Exception as e:
                step("VesselPath self-test", False, repr(e))
                log(traceback.format_exc())
            required.append("VesselPath self-test")
        else:
            log("VesselPath add-on not copied yet - self-test skipped (it can be run later from the add-on).")

        # model download failures for optional tasks do not block the program
        status["ok"] = all(status["steps"].get(k, {}).get("ok") for k in required)
        if status["ok"]:
            with open(os.path.join(LOGDIR, "SETUP_OK.txt"), "w") as f:
                f.write(time.strftime("%Y-%m-%d %H:%M:%S") + " setup completed\n")
    exit_code = 0 if status["ok"] else 1
except Exception as e:
    log("ERROR " + repr(e))
    log(traceback.format_exc())
    status["error"] = repr(e)
finally:
    with open(STATUS, "w", encoding="utf-8") as f:
        json.dump(status, f, indent=2)
    log(f"=== stage {STAGE} finished, ok={status['ok']}")
    try:
        import slicer

        slicer.util.exit(exit_code)
    except Exception:
        sys.exit(exit_code)
