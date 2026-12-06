"""Blurred/sharp training pairs: conventional synthesis and timing-aware resampling (TAR)."""
import numpy as np


def conventional_pair(frames):
    """Average the recorded frames as if consecutive; label the middle recorded frame."""
    f = [np.asarray(x, np.float32) for x in frames]
    return np.mean(f, 0), f[len(f) // 2]


def tar_pair(frames, slots, interp, span=None, linear=False):
    """Timing-aware resampling of one exposure window.

    frames: recorded frames inside the window, in presentation order (H x W x 3).
    slots:  their slot indices on the nominal grid, relative to the window start
            (first slot 0, last slot `span`); missing slots are the dropped frames.
    interp: a tar.interp.Interpolator (ignored when linear=True, which blends instead).
    Returns (blurred input, sharp label, number of synthesised slots). The input
    averages all span+1 slots, recorded or synthesised at their container time; the
    label is the frame at the exposure centre, so the pair is aligned.
    """
    T = np.asarray(slots, int)
    span = int(T[-1]) if span is None else int(span)
    if T[0] != 0 or T[-1] != span:
        raise ValueError("the window must start and end on a recorded frame")
    keep = [np.asarray(x, np.float32) for x in frames]
    cache = {}

    def at(t):
        k = int(np.searchsorted(T, t))
        if k < len(T) and T[k] == t:
            return keep[k]
        a = k - 1
        tau = (t - T[a]) / (T[k] - T[a])
        if linear:
            return (1 - tau) * keep[a] + tau * keep[k]
        if a not in cache:
            cache[a] = interp.flows(keep[a].astype(np.uint8), keep[k].astype(np.uint8))
        return interp.synth(cache[a], float(tau))

    filled = [at(t) for t in range(span + 1)]
    return np.mean(filled, 0), filled[span // 2], span + 1 - len(T)


def hold_pattern(gaps, rng, span=24, max_gap=3):
    """Recorded-frame slots 0..span taken from a real sequence of frame intervals (in slots).

    Used by the hold-replay protocol: the pattern is applied to a uniformly
    recorded window, so the dropped frames remain available as an oracle.
    """
    gaps = np.asarray(gaps, int)
    while True:
        i = rng.integers(0, len(gaps) - 40)
        T = [0]
        for q in gaps[i:i + 40]:
            if q > max_gap:
                break
            T.append(T[-1] + int(q))
            if T[-1] >= span:
                break
        if T[-1] == span:
            return np.array(T)
