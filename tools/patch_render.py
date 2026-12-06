#!/usr/bin/env python3
"""Patch a deterministic glitch in a game render (blank/flash frames, geometry popping in).

--gap A B    frames strictly between A and B are rebuilt from frames A and B: both are shifted
             (phase correlation) to the in-between position and cross-faded. The speed ramps
             from the measured speed at A to the speed at B, so the camera doesn't jerk.
--popin P N  geometry that pops in at frame P: frame P, aligned to each of the N frames before
             it, is faded in over them.
Frame numbers are render indices (0-based). Works for small, mostly-translational motion.

  patch_render.py render.mp4 fixed.mp4 --gap 121 131 --popin 156 6
"""
import argparse

import cv2
import numpy as np

from common import VideoWriter, iter_frames, source_size

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("src")
ap.add_argument("dst")
ap.add_argument("--gap", nargs=2, type=int, action="append", default=[], metavar=("A", "B"))
ap.add_argument("--popin", nargs=2, type=int, action="append", default=[], metavar=("P", "N"))
ap.add_argument("--ramp", type=float, default=2.0, help="speed ramp exponent across a gap (1 = linear)")
ap.add_argument("--fps", type=float, default=30)
a = ap.parse_args()

W, H = source_size(a.src)
win = cv2.createHanningWindow((W, H), cv2.CV_32F)


def gray(x):
    return cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype(np.float32)


def corr(p, q):     # displacement that maps p onto q
    return np.array(cv2.phaseCorrelate(gray(p), gray(q), win)[0])


def shift(img, d):
    return cv2.warpAffine(img, np.float32([[1, 0, d[0]], [0, 1, d[1]]]), (W, H), borderMode=cv2.BORDER_REFLECT)


need = set()
for A, B in a.gap:
    need |= {A - 1, A, B, B + 1}
for P, N in a.popin:
    need |= set(range(P - N, P + 1))
keep = {k: f.copy() for k, f in enumerate(iter_frames(a.src)) if k in need}

plans = {}
for A, B in a.gap:
    d = corr(keep[A], keep[B])
    va = np.linalg.norm(corr(keep[A - 1], keep[A])) if A - 1 in keep else 0.0
    vb = np.linalg.norm(corr(keep[B], keep[B + 1])) if B + 1 in keep else 0.0
    ks = np.arange(A + 1, B + 1)
    vel = va + (vb - va) * ((ks - A) / (B - A)) ** a.ramp + 1e-3
    cum = np.cumsum(vel) / vel.sum()
    for k, t in zip(ks[:-1], cum[:-1]):
        plans[k] = ("gap", A, B, d, float(t))
    print(f"gap {A}->{B}: displacement {np.round(d, 1)}, speed {va:.1f} -> {vb:.1f} px/frame")
for P, N in a.popin:
    for k in range(P - N, P):
        plans[k] = ("pop", P, corr(keep[k], keep[P]), (k - (P - N) + 1) / (N + 1))
    print(f"pop-in at {P}: faded over {N} frames")

vw = VideoWriter(a.dst, W, H, a.fps, crf=14)
for k, f in enumerate(iter_frames(a.src)):
    p = plans.get(k)
    if p and p[0] == "gap":
        _, A, B, d, t = p
        wa = shift(keep[A], t * d).astype(np.float32)
        wb = shift(keep[B], -(1 - t) * d).astype(np.float32)
        f = (wa * (1 - t) + wb * t).astype(np.uint8)
    elif p and p[0] == "pop":
        _, P, d, t = p
        f = (f.astype(np.float32) * (1 - t) + shift(keep[P], -d).astype(np.float32) * t).astype(np.uint8)
    vw.write(f)
vw.close()
print("done", a.dst)
