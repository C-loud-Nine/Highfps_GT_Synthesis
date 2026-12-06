"""Build timing-aware training pairs from a 240 fps clip.

Reads each frame's container time, places the frames on the nominal slot grid,
synthesises the dropped instants at their container times, averages all slots of
the exposure and labels the frame at its centre.

Usage:
    python scripts/make_pairs.py CLIP.MOV --out pairs/ [--span 24] [--every 48]
                                 [--crop 384] [--conventional] [--linear]
Writes <out>/<clip>_<start>_blur.png and _sharp.png (and _conv_blur/_conv_sharp
with --conventional), plus pairs.csv with the recorded and synthesised counts.
"""
import argparse
import csv
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tar import conventional_pair, frame_times, tar_pair  # noqa: E402
from tar.interp import Interpolator, decode  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clip")
    ap.add_argument("--out", default="pairs")
    ap.add_argument("--span", type=int, default=24, help="exposure length in slots (25 slots = 24 intervals)")
    ap.add_argument("--every", type=int, default=48, help="start a window every N slots")
    ap.add_argument("--crop", type=int, default=0, help="centre crop size in px (multiple of 8; 0 = full frame)")
    ap.add_argument("--conventional", action="store_true", help="also write the conventional pair")
    ap.add_argument("--linear", action="store_true", help="fill dropped slots by blending instead of flow warping")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    slot = frame_times(a.clip)["slot"]
    pos = {int(s): i for i, s in enumerate(slot)}            # slot -> presentation index of a recorded frame
    windows = []                                             # (start slot, presentation indices, relative slots)
    for s0 in range(0, int(slot[-1]) - a.span + 1, a.every):
        if s0 in pos and s0 + a.span in pos:
            idx = [i for i in range(pos[s0], pos[s0 + a.span] + 1)]
            windows.append((s0, idx, [int(slot[i]) - s0 for i in idx]))
    print(f"{len(windows)} windows; {int(np.sum(np.diff(slot) > 1))} dropped intervals in the clip")
    need = {i for _, idx, _ in windows for i in idx}
    interp = None if a.linear else Interpolator(a.device)

    frames, rows, w = {}, [], 0
    name = os.path.splitext(os.path.basename(a.clip))[0]
    for i, fr in decode(a.clip):
        if i in need:
            if a.crop:
                h0, w0 = (fr.shape[0] - a.crop) // 2, (fr.shape[1] - a.crop) // 2
                fr = fr[h0:h0 + a.crop, w0:w0 + a.crop]
            frames[i] = fr
        while w < len(windows) and windows[w][1][-1] <= i:
            s0, idx, rel = windows[w]
            blur, sharp, n_syn = tar_pair([frames[j] for j in idx], rel, interp, a.span, linear=a.linear)
            base = os.path.join(a.out, f"{name}_{s0:06d}")
            save = lambda f, im: cv2.imwrite(f, cv2.cvtColor(np.clip(np.rint(im), 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
            save(base + "_blur.png", blur); save(base + "_sharp.png", sharp)
            if a.conventional:
                cb, cs = conventional_pair([frames[j] for j in idx])
                save(base + "_conv_blur.png", cb); save(base + "_conv_sharp.png", cs)
            rows.append(dict(clip=name, start_slot=s0, recorded=len(idx), synthesised=n_syn))
            for j in idx:
                if all(j not in ww[1] for ww in windows[w + 1:w + 3]):
                    frames.pop(j, None)
            w += 1
        if w == len(windows):
            break
    with open(os.path.join(a.out, "pairs.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["clip", "start_slot", "recorded", "synthesised"])
        wr.writeheader(); wr.writerows(rows)
    print(f"wrote {len(rows)} pairs to {a.out}/")


if __name__ == "__main__":
    main()
