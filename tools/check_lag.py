#!/usr/bin/env python3
"""Check that a game render lines up in time with the footage.

Measures the global horizontal/vertical image shift from frame to frame (phase correlation)
in both clips and correlates the two motion series over a range of lags. Pans dominate the
series, so a head turn in the footage and the matching turn in the render give a sharp peak.
The best lag is what composite_replace.py / composite_element.py take as --lag
(render frame i <-> footage frame i + lag).

  check_lag.py --footage clip.mp4 --render render.mp4 [--max-lag 8] [--footage-mask exterior.mp4]
"""
import argparse

import cv2
import numpy as np

from common import iter_frames

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--footage", required=True)
ap.add_argument("--render", required=True)
ap.add_argument("--max-lag", type=int, default=8)
ap.add_argument("--width", type=int, default=320, help="analysis width (px)")
a = ap.parse_args()


def motion(src):
    prev, out, win = None, [], None
    for f in iter_frames(src, gray=True):
        h, w = f.shape
        g = cv2.resize(f, (a.width, round(h * a.width / w)), interpolation=cv2.INTER_AREA).astype(np.float32)
        if win is None:
            win = cv2.createHanningWindow(g.shape[::-1], cv2.CV_32F)
        if prev is not None:
            (dx, dy), _ = cv2.phaseCorrelate(prev, g, win)
            out.append((dx, dy))
        prev = g
    return np.array(out)


F, R = motion(a.footage), motion(a.render)
print(f"footage {len(F) + 1} frames, render {len(R) + 1} frames")
best = None
for lag in range(-a.max_lag, a.max_lag + 1):
    i0 = max(0, -lag)
    i1 = min(len(R), len(F) - lag)
    if i1 - i0 < 10:
        continue
    r = R[i0:i1].ravel()
    f = F[i0 + lag:i1 + lag].ravel()
    c = float(np.corrcoef(r, f)[0, 1])
    amp = float(np.abs(R[i0:i1, 0]).sum() / max(np.abs(F[i0 + lag:i1 + lag, 0]).sum(), 1e-6))
    print(f"lag {lag:+3d}: correlation {c:.3f}  pan amplitude render/footage {amp:.2f}")
    if best is None or c > best[1]:
        best = (lag, c)
print(f"best lag {best[0]:+d} (correlation {best[1]:.3f})")
