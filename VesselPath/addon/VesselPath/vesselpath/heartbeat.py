"""Lets a long calculation keep the program window alive.

The app registers a callback (in Slicer: process pending window events).  The engine calls tick() inside long loops;
tick() calls the callback at most every 0.3 s, so the window keeps repainting and Windows does not report the program
as 'Not Responding'.  Without a registered callback tick() does nothing (tests, command line)."""
import time

_callback = None
_last = 0.0


def set_callback(fn):
    global _callback
    _callback = fn


def tick():
    global _last
    if _callback is None:
        return
    t = time.monotonic()
    if t - _last < 0.3:
        return
    _last = t
    try:
        _callback()
    except Exception:
        pass
