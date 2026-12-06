#!/usr/bin/env python3
"""Replace part of the footage (e.g. everything outside a car's windows) with the game render.

  out = footage * (1 - m) + render * m,   m = matte (white = replace), dilated and feathered

Two grading modes:
  match  (daylight) the render is colour-matched in LAB (mean/std) to the footage pixels it
         replaces, so a darker game frame comes up to the real exposure.
  night  (dark location) the render is kept and the real foreground is graded down to it:
         linear-light exposure with highlight roll-off, cool tint, slight desaturation,
         self-lit displays keep their light, warm daylight leaks are drained, contrast
         curve, grain.

Every input is read frame by frame (video file or image folder). Render frame i goes with
footage/matte frame i + --lag. Check the lag with check_lag.py; for a 1:1 render it is 0.

Examples
  composite_replace.py --footage clip.mp4 --matte exterior_matte.mp4 --render render.mp4 --out day.mp4
  composite_replace.py --footage clip.mp4 --matte exterior_matte.mp4 --render cave.mp4 --mode night \\
      --sheet sheet.png --frames 0,40,80,120     # contact sheet to judge settings quickly
"""
import argparse

import cv2
import numpy as np

from common import LabMatch, VideoWriter, feather, read_all, source_size, to_lab

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--footage", required=True, help="original clip (video or image folder)")
ap.add_argument("--matte", required=True, help="white = replace with the render (video or image folder)")
ap.add_argument("--render", required=True, help="game render (video or image folder)")
ap.add_argument("--out", default="")
ap.add_argument("--size", nargs=2, type=int, default=None, metavar=("W", "H"),
                help="working size (default: the render's size)")
ap.add_argument("--fps", type=float, default=30)
ap.add_argument("--lag", type=int, default=0, help="render frame i <-> footage frame i + lag")
ap.add_argument("--mode", choices=("match", "night"), default="match")
ap.add_argument("--feather", type=float, default=2.2, help="Gaussian sigma (px) of the matte edge")
ap.add_argument("--grow", type=int, default=1, help="dilate the matte by N px before feathering")
ap.add_argument("--strength", type=float, default=0.85, help="[match] colour-match strength 0..1")
g = ap.add_argument_group("night mode")
g.add_argument("--gain", type=float, default=0.55, help="foreground exposure (linear)")
g.add_argument("--roll", type=float, default=9.0, help="highlight roll-off: gain / (1 + roll * luminance)")
g.add_argument("--tint", default="1.22,1.0,0.82", help="B,G,R multipliers (exposure kept)")
g.add_argument("--fill", default="0.0015,0.0010,0.0006", help="B,G,R ambient fill in linear light")
g.add_argument("--sat", type=float, default=0.92, help="saturation")
g.add_argument("--contrast", type=float, default=1.35, help="power curve around --pivot (display space)")
g.add_argument("--pivot", type=float, default=0.30)
g.add_argument("--emissive", type=float, default=0.85, help="how much displays/instrument lights keep their light")
g.add_argument("--leak-hue", default="5,26", help="OpenCV hue range of warm daylight leaking in (drained)")
g.add_argument("--rgain", type=float, default=1.10, help="render brightness")
g.add_argument("--grain", type=float, default=2.0, help="Gaussian grain sigma on the result")
ap.add_argument("--sheet", default="", help="write a contact sheet instead of / as well as the video")
ap.add_argument("--frames", default="0,40,80,120,160", help="frames for --sheet")
a = ap.parse_args()

W, H = a.size if a.size else source_size(a.render)
print(f"working size {W}x{H}, mode {a.mode}, lag {a.lag}")
R = read_all(a.render, (W, H))
O = read_all(a.footage, (W, H))
M = read_all(a.matte, (W, H), gray=True)
n = min(len(R), len(O) - a.lag, len(M) - a.lag)
print(f"frames: render {len(R)}, footage {len(O)}, matte {len(M)} -> {n}")

if a.mode == "match":
    idx = range(max(0, -a.lag), n, max(1, n // 30))
    rpx = np.concatenate([to_lab(R[i]).reshape(-1, 3)[::7] for i in idx])
    fpx = np.concatenate([to_lab(O[i + a.lag])[M[i + a.lag] > 128][::5] for i in idx])
    grade = LabMatch(rpx, fpx, a.strength)
    print(grade.describe())

tint = np.array([float(x) for x in a.tint.split(",")], np.float32)
tint /= np.exp(np.log(tint).mean())
fill = np.array([float(x) for x in a.fill.split(",")], np.float32)
h0, h1 = (int(x) for x in a.leak_hue.split(","))
rng = np.random.default_rng(1)


def luma(x):
    return x[..., 0] * 0.0722 + x[..., 1] * 0.7152 + x[..., 2] * 0.2126


def grade_night(o):
    lin = (o.astype(np.float32) / 255.0) ** 2.2
    g = lin * (a.gain / (1 + a.roll * luma(lin)))[..., None]
    gy = luma(g)[..., None]
    g = (gy + (g - gy) * a.sat) * tint + fill
    hsv = cv2.cvtColor(o, cv2.COLOR_BGR2HSV).astype(np.float32)
    hue, sat, val = hsv[..., 0], hsv[..., 1] / 255.0, hsv[..., 2] / 255.0
    warm = (hue <= 26) | (hue >= 165)                       # skin / red: needs more saturation to count as a display
    leakhue = ((hue >= h0) & (hue <= h1)).astype(np.float32)
    s0 = np.where(warm, 0.62, 0.35).astype(np.float32)
    em = np.clip((sat - s0) / 0.2, 0, 1) * np.clip((val - 0.45) / 0.2, 0, 1) * (1 - leakhue)
    em = cv2.GaussianBlur(em, (0, 0), 1.2)[..., None] * a.emissive
    g = g * (1 - em) + lin * 0.9 * em                       # self-lit parts keep their own light
    leak = cv2.GaussianBlur(leakhue * np.clip((sat - 0.45) / 0.15, 0, 1), (0, 0), 1.5)[..., None]
    g = g * (1 - leak) + luma(g)[..., None] * tint * leak    # drain warm daylight leaks
    d = np.clip(g, 0, 1) ** (1 / 2.2)
    return np.clip(a.pivot * (d / a.pivot) ** a.contrast, 0, 1) * 255.0


def comp(i):
    m = feather(M[i + a.lag], a.grow, a.feather)[..., None]
    o = O[i + a.lag]
    if a.mode == "match":
        c = o.astype(np.float32) * (1 - m) + grade(R[i]).astype(np.float32) * m
    else:
        c = grade_night(o) * (1 - m) + np.clip(R[i].astype(np.float32) * a.rgain, 0, 255) * m
        if a.grain > 0:
            c += rng.normal(0, a.grain, c[..., :1].shape).astype(np.float32)
    return np.clip(c, 0, 255).astype(np.uint8)


if a.sheet:
    tiles = []
    for f in (int(x) for x in a.frames.split(",")):
        if f >= n:
            continue
        t = cv2.resize(comp(f), (W // 2, H // 2))
        cv2.putText(t, str(f), (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        tiles.append(t)
    rows = (len(tiles) + 2) // 3
    tiles += [np.zeros_like(tiles[0])] * (3 * rows - len(tiles))
    cv2.imwrite(a.sheet, np.vstack([np.hstack(tiles[3 * r:3 * r + 3]) for r in range(rows)]))
    print("sheet", a.sheet)
if a.out:
    vw = VideoWriter(a.out, W, H, a.fps, crf=18)
    for i in range(max(0, -a.lag), n):
        vw.write(comp(i))
    vw.close()
    print("done", a.out)
