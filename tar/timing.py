"""Presentation times and slot grid of every frame, read from the MP4/QuickTime container (stts and ctts)."""
import numpy as np

from .container import analyse, expand, read_track


def frame_times(path):
    """Return the timing of every frame of a clip, in presentation order.

    Keys:
        t:     presentation timestamps in container ticks (sorted)
        ts:    container timescale (ticks per second)
        med:   median frame interval in ticks (one nominal slot)
        slot:  index of each frame on the nominal slot grid; a held interval of
               two slots means one frame was not recorded
    """
    trk = read_track(str(path))
    if not trk or "stts" not in trk:
        raise ValueError(f"no readable video track in {path}")
    dur = expand(trk["stts"])
    ctts = expand(trk.get("ctts")) if trk.get("ctts") else None
    dts = np.concatenate([[0], np.cumsum(dur)[:-1]])
    pts = dts + (ctts[:len(dts)] if ctts is not None and len(ctts) >= len(dts) else 0)
    t = np.sort(pts).astype(float)
    gaps = np.diff(t)
    med = float(np.median(gaps))
    slot = np.concatenate([[0], np.cumsum(np.maximum(1, np.rint(gaps / med)).astype(int))])
    return dict(t=t, ts=trk.get("timescale", 0), med=med, slot=slot)


def is_uniform(path):
    """True when the container durations are uniform (no frame was dropped)."""
    a = analyse(str(path))
    return a is not None and a["timing"] == "uniform"
