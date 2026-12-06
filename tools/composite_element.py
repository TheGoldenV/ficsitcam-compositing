#!/usr/bin/env python3
"""Put a matted element from the footage (e.g. a car) on top of the game render.

  out = grade(render) * (1 - a) + footage * a,   a = element matte (white = keep), eroded + feathered

The render is softened a little and colour-matched (LAB mean/std, partial strength) to the
footage's background, so it sits with the real camera's look. A contact shadow (the bottom of
the silhouette pushed down and blurred) darkens the ground under the element.
--shift / --scale move the element in 2D (scale is about its time-smoothed bottom centre, so
the contact point stays put) when the game floor does not line up exactly.

Render frame index = footage frame index + --lag (e.g. a FicsIt-Cam scene with pre-roll).
The render is streamed, so long full-resolution clips fit in memory.

Example
  composite_element.py --footage frames/ --matte alpha/ --render render.mp4 --lag 91 --out comp.mp4
"""
import argparse

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from common import LabMatch, VideoWriter, iter_frames, source_size, to_lab

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--footage", required=True, help="original clip (video or image folder)")
ap.add_argument("--matte", required=True, help="element matte, white = element (video or image folder)")
ap.add_argument("--render", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--frames", type=int, default=0, help="number of frames (default: all)")
ap.add_argument("--fps", type=float, default=30)
ap.add_argument("--lag", type=int, default=0, help="render index = footage frame + lag")
ap.add_argument("--feather", type=float, default=1.5, help="Gaussian sigma (px) on the matte")
ap.add_argument("--shrink", type=int, default=1, help="erode the matte by N px before feathering")
ap.add_argument("--strength", type=float, default=0.5, help="colour-match strength 0..1")
ap.add_argument("--soften", type=float, default=0.7, help="Gaussian sigma on the render")
ap.add_argument("--shadow", type=float, default=0.45, help="contact shadow opacity (0 = off)")
ap.add_argument("--shadow-band", type=float, default=0.18, help="bottom fraction of the silhouette that casts it")
ap.add_argument("--shadow-drop", type=float, default=0.02, help="shadow offset down, fraction of element height")
ap.add_argument("--shift", type=int, default=0, help="move the element down by N px")
ap.add_argument("--scale", type=float, default=1.0, help="scale the element about its bottom centre")
a = ap.parse_args()

W, H = source_size(a.footage)
print(f"output {W}x{H}")
# pass 1 over the matte: per-frame anchor for --scale (bottom centre, smoothed later) and a small copy
anc, small = [], []
sw, sh = 480, round(480 * H / W)
for m in iter_frames(a.matte, (W, H), gray=True):
    ys, xs = np.where(m > 128)
    anc.append((0.5 * (xs.min() + xs.max()), ys.max()) if len(ys) else (W / 2, H / 2))
    small.append(cv2.resize(m, (sw, sh)))
n = min(len(anc), a.frames or len(anc))
anc = gaussian_filter1d(np.array(anc, float), 3, axis=0)

# colour statistics on small copies
Rs = list(iter_frames(a.render, (sw, sh)))
last = len(Rs) - 1
ridx = lambda i: min(max(i + a.lag, 0), last)  # noqa: E731
rpx, bpx = [], []
for i, f in enumerate(iter_frames(a.footage, (sw, sh))):
    if i >= n:
        break
    if i % 10 == 0:
        rpx.append(to_lab(Rs[ridx(i)]).reshape(-1, 3)[::2])
        bpx.append(to_lab(f)[small[i] < 20][::2])
grade = LabMatch(np.concatenate(rpx), np.concatenate(bpx), a.strength)
print(grade.describe())
del Rs

ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * a.shrink + 1,) * 2)
vw = VideoWriter(a.out, W, H, a.fps)
RS = iter_frames(a.render, (W, H))
cur, frame = -1, None
for i, (car, m8) in enumerate(zip(iter_frames(a.footage), iter_frames(a.matte, (W, H), gray=True))):
    if i >= n:
        break
    while cur < ridx(i):
        frame = next(RS)
        cur += 1
    car = car.astype(np.float32)
    if a.shift or a.scale != 1.0:
        ax, ay = anc[i]
        A = np.float32([[a.scale, 0, ax * (1 - a.scale)], [0, a.scale, ay * (1 - a.scale) + a.shift]])
        car = cv2.warpAffine(car, A, (W, H), flags=cv2.INTER_LANCZOS4)
        m8 = cv2.warpAffine(m8, A, (W, H), flags=cv2.INTER_LINEAR)
    if a.shrink > 0:
        m8 = cv2.erode(m8, ker)
    al = cv2.GaussianBlur(m8.astype(np.float32) / 255.0, (0, 0), a.feather)[..., None]
    bg = grade(frame)
    if a.soften > 0:
        bg = cv2.GaussianBlur(bg, (0, 0), a.soften)
    bg = bg.astype(np.float32)
    if a.shadow > 0:
        s = (m8 > 128).astype(np.uint8)
        rows = np.where(s.any(1))[0]
        if len(rows):
            y0, y1 = rows.min(), rows.max()
            h = y1 - y0
            low = np.zeros_like(s)
            low[int(y1 - a.shadow_band * h):, :] = 1
            shd = np.roll(s & low, int(a.shadow_drop * h), axis=0).astype(np.float32)
            shd = cv2.GaussianBlur(shd, (0, 0), max(3, 0.03 * h))
            bg *= (1 - a.shadow * np.clip(shd * 1.6, 0, 1))[..., None]
    vw.write(np.clip(bg * (1 - al) + car * al, 0, 255).astype(np.uint8))
vw.close()
print("done", a.out, n, "frames")
