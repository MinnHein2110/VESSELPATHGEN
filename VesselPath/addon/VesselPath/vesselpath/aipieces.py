"""Run the AI labelling (TotalSegmentator) in memory-sized pieces and put the pieces back together.

A whole-body scan can need more memory for the AI than the computer has free.  Then the scan is cut along its
slices into pieces.  Each piece is labelled together with extra scan above and below it (context), and only its
middle part (the core) is kept, so no kept voxel sits at a cut and the AI always sees the anatomy around it.  The
kept parts are put back in order: every slice of the scan is labelled exactly once, by one piece.

How many pieces: the first try is the whole scan at once, exactly as before - unless the free memory is far too
small for it by a rough estimate, then pieces twice as long as the estimate allows.  (Each piece costs the AI's
start-up of several minutes, and a try that does not fit fails within a minute or two, so trying big first is
quicker than cutting too finely.)  The memory a piece
needs grows with its length (kept part + extra scan on both sides), so if a piece still fails (runs out of
memory) the next try uses pieces HALF as long, and so on down to 80 mm.  The extra scan around each piece is
80 mm when the piece is long enough; shorter pieces get a third of their length on each side (at least 30 mm), so
at least a third of every piece is kept, and the kept part is never shorter than MIN_CORE_MM.  Only when even the shortest pieces fail does the caller fall back to the fast AI.
Shorter pieces take longer in total (each piece also labels its extra scan): time is traded for memory.

Nothing here changes the scan: pieces are read-only views of it, and only labels are written.
"""
from __future__ import annotations

import math
import os
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

CONTEXT_STEPS_MM = (80.0, 50.0, 30.0)   # extra scan above and below each piece; reduced only as a last resort
MIN_CORE_MM = 20.0                      # shortest kept part of a piece
# AI memory: base + per million voxels at the AI's own resolution. Measured on a 16 GB laptop: whole scans of up to
# about 42 million voxels (at 1.5 mm) ran at full resolution, 45-48 million ran out of memory; 0.15 GB per million
# still leaves a margin. If the estimate is too high or too low, the halving below corrects it.
GB_BASE, GB_PER_MVOX = 1.5, 0.15
RESERVE_GB = 1.5                        # kept free for the program itself and the operating system
OPTIMISM = 4.0                          # first try: the whole scan if it is at most 4x what the estimate allows

RULE = ("The AI labelling ran in pieces cut along the scan's slices, as short as the free memory needed. Each piece "
        "was labelled with extra scan above and below it and only its middle part was kept, so no kept voxel sits "
        "at a cut; the kept parts were put back in order, every slice labelled exactly once. A piece that ran out "
        "of memory made the next try use pieces half as long.")


class StopPieces(Exception):
    """Raised by run_piece for a failure that smaller pieces cannot fix (e.g. the AI is not installed, or the user
    cancelled): label_in_pieces stops at once instead of trying smaller pieces."""


def free_memory_gb() -> Optional[float]:
    """Memory free for new programs right now (GB), or None if it cannot be read."""
    try:
        if os.name == "nt":
            import ctypes

            class _MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = _MS()
            m.dwLength = ctypes.sizeof(_MS)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                return round(m.ullAvailPhys / 1024.0 ** 3, 2)
            return None
        if os.path.exists("/proc/meminfo"):
            with open("/proc/meminfo") as f:
                for ln in f:
                    if ln.startswith("MemAvailable:"):
                        return round(int(ln.split()[1]) / 1024.0 ** 2, 2)
        import subprocess                                   # macOS
        page = int(subprocess.check_output(["sysctl", "-n", "hw.pagesize"]).strip())
        vm = subprocess.check_output(["vm_stat"]).decode()
        free_pages = sum(int(ln.split(":")[1].strip().rstrip(".")) for ln in vm.splitlines()
                         if ln.startswith(("Pages free", "Pages inactive", "Pages speculative")))
        return round(free_pages * page / 1024.0 ** 3, 2)
    except Exception:  # noqa: BLE001 - unknown: the caller assumes a moderate amount
        return None


def _ai_voxel_mm(fast: bool) -> float:
    return 3.0 if fast else 1.5          # TotalSegmentator works on this voxel size


def estimated_piece_mm(size_xyz: Sequence[int], spacing_xyz: Sequence[float], fast: bool,
                       free_gb: Optional[float]) -> float:
    """Longest piece (mm along the slices, extra scan included) that the free memory suggests."""
    nx, ny, nz = [int(v) for v in size_xyz]
    sx, sy, sz = [float(v) for v in spacing_xyz]
    res = _ai_voxel_mm(fast)
    vox_per_mm = (nx * sx / res) * (ny * sy / res) / res
    free = free_gb if free_gb is not None else 6.0
    budget = max(free - RESERVE_GB - GB_BASE, 0.3) / GB_PER_MVOX * 1e6
    return budget / vox_per_mm


def _pieces_for_length(length_mm: float, piece_mm: float) -> Tuple[int, float]:
    """(number of pieces, extra scan mm) for pieces at most piece_mm long."""
    if piece_mm >= length_mm:
        return 1, 0.0
    # extra scan: 80 mm when the piece is long enough, otherwise a third of the piece on each side (at least 30 mm),
    # so at least a third of every piece is kept - very short kept parts would multiply the number of pieces
    ctx = float(math.floor(min(CONTEXT_STEPS_MM[0], max(CONTEXT_STEPS_MM[-1], piece_mm / 3.0))))
    core = max(piece_mm - 2.0 * ctx, MIN_CORE_MM)
    return max(2, int(math.ceil(length_mm / core - 1e-6))), ctx


def plan(nz: int, sz: float, n: int, context_mm: float) -> List[Tuple[int, int, int, int]]:
    """n pieces of (first slice, end slice, first kept slice, end kept slice); kept parts cover 0..nz once."""
    n = max(1, min(int(n), nz))
    if n == 1:
        return [(0, nz, 0, nz)]
    ctx = int(math.ceil(context_mm / sz))
    out = []
    for i in range(n):
        k0, k1 = int(round(i * nz / n)), int(round((i + 1) * nz / n))
        out.append((max(k0 - ctx, 0), min(k1 + ctx, nz), k0, k1))
    return out


def schedule(size_xyz: Sequence[int], spacing_xyz: Sequence[float], fast: bool, free_gb: Optional[float],
             min_pieces: int = 1) -> List[Tuple[int, float]]:
    """The tries, in order: (number of pieces, extra scan mm).  First pieces as long as the free memory suggests,
    then half as long each time, down to the shortest pieces."""
    nz, sz = int(size_xyz[2]), float(spacing_xyz[2])
    length = nz * sz
    shortest = MIN_CORE_MM + 2.0 * CONTEXT_STEPS_MM[-1]
    est = estimated_piece_mm(size_xyz, spacing_xyz, fast, free_gb)
    # every piece costs the AI's start-up (several minutes), and a try that does not fit fails within a minute or
    # two, so the first try is the whole scan unless the estimate says it is far too big (then twice the estimate)
    piece = length if length <= OPTIMISM * est else OPTIMISM / 2.0 * est
    if min_pieces > 1:
        piece = min(piece, length / min_pieces + 2.0 * CONTEXT_STEPS_MM[0])
    piece = max(piece, shortest)
    tries: List[Tuple[int, float]] = []
    while True:
        n, ctx = _pieces_for_length(length, piece)
        n = min(max(n, int(min_pieces)), max(1, nz))
        if n > 1 and ctx == 0.0:
            ctx = CONTEXT_STEPS_MM[0]
        if not tries or (n, ctx) != tries[-1]:
            tries.append((n, ctx))
        if piece <= shortest or n >= nz:
            break
        piece = max(piece / 2.0, shortest)
    return tries


def label_in_pieces(size_xyz: Sequence[int], spacing_xyz: Sequence[float], fast: bool,
                    run_piece: Callable[[int, int], np.ndarray], min_pieces: int = 1,
                    log: Callable[[str], None] = lambda m: None,
                    free_memory: Callable[[], Optional[float]] = free_memory_gb):
    """Label the scan with run_piece(first slice, end slice) -> labels of those slices (array z, y, x, the same
    label values in every piece), in as many pieces as needed (see the module text).
    Returns (labels for the whole scan, info).  Raises RuntimeError when every try failed (info in the message)."""
    nx, ny, nz = [int(v) for v in size_xyz]
    sz = float(spacing_xyz[2])
    free0 = free_memory()
    tries: List[str] = []
    mode = "fast" if fast else "full resolution"
    for n, ctx in schedule(size_xyz, spacing_xyz, fast, free0, min_pieces):
        p = plan(nz, sz, n, ctx)
        if len(p) > 1:
            log(f"AI ({mode}) in {len(p)} pieces, {ctx:.0f} mm of extra scan around each "
                f"({free_memory() or float('nan'):.1f} GB free)")
        out = None
        try:
            for i, (k0, k1, c0, c1) in enumerate(p):
                if len(p) > 1:
                    log(f"AI piece {i + 1} of {len(p)}: slices {k0}-{k1 - 1}, keeping {c0}-{c1 - 1}")
                lab = np.asarray(run_piece(k0, k1))
                if lab.shape != (k1 - k0, ny, nx):
                    raise RuntimeError(f"the AI returned labels of shape {lab.shape} for a piece of "
                                       f"{(k1 - k0, ny, nx)}")
                if out is None:
                    out = np.zeros((nz, ny, nx), lab.dtype)
                out[c0:c1] = lab[c0 - k0:c1 - k0]
                del lab
        except StopPieces:
            raise
        except Exception as e:  # noqa: BLE001 - most often out of (GPU) memory: try smaller pieces
            msg = str(e).strip().splitlines()
            tries.append(f"{mode} in {len(p)} piece(s), {ctx:.0f} mm context: failed "
                         f"({(msg[-1] if msg else type(e).__name__)[:200]})")
            log(tries[-1])
            del out
            continue
        cuts = [c0 for (_k0, _k1, c0, _c1) in p[1:]]
        info = {"pieces": len(p), "context_mm": ctx if len(p) > 1 else 0.0, "free_memory_gb_at_start": free0,
                "plan_slices": [list(map(int, q)) for q in p], "cut_slices": cuts, "failed_tries": tries,
                "rule": RULE}
        return out, info
    raise RuntimeError("the AI labelling did not fit in memory even in the smallest pieces: " + "; ".join(tries))
