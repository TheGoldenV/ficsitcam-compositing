#!/usr/bin/env python3
"""Render a synthetic walking-camera clip with known ground truth, to test solve_colmap.py.

Scene (Blender world, metres): textured ground z=0 and three walls. The camera walks
forward ~6 m at 1.6 m height while turning and bobbing. Writes clip.mp4 and truth.csv
(Unreal-convention relative path, same columns as solve_colmap.py's camera_ue.csv).
Usage: make_synthetic.py OUTDIR [--frames 60]
"""
import argparse
import csv
import math
import os
import subprocess
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
from common import blender_to_ue_vec, ue_axes  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--frames", type=int, default=60)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
W, H, F = 640, 480, 500.0
rng = np.random.default_rng(3)
tex = sum(cv2.resize(rng.random((s, s)).astype(np.float32), (2048, 2048), interpolation=cv2.INTER_CUBIC) * w
          for s, w in ((16, 0.5), (64, 0.3), (256, 0.2), (1024, 0.15)))
tex = cv2.normalize(tex, None, 0, 255, cv2.NORM_MINMAX)
TPM = 60.0   # texture pixels per metre
# blurred copies of the texture (a poor man's mip-map) so grazing surfaces don't alias into fake features
mips = [tex] + [cv2.GaussianBlur(tex, (0, 0), 0.6 * 2 ** k, borderType=cv2.BORDER_REFLECT) for k in range(1, 8)]

# planes: (axis, value, (u axis, v axis), texture offset)
planes = [(2, 0.0, (0, 1), 0), (1, 25.0, (0, 2), 500), (0, -5.0, (1, 2), 1000), (0, 7.0, (1, 2), 1500)]
u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)

truth = []
vw = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{W}x{H}",
                       "-r", "30", "-i", "-", "-c:v", "libx264", "-crf", "8", "-pix_fmt", "yuv420p",
                       os.path.join(a.out, "clip.mp4")], stdin=subprocess.PIPE)
for i in range(a.frames):
    t = i / (a.frames - 1)
    pos = np.array([0.6 * math.sin(2.5 * t), 6.0 * t, 1.6 + 0.04 * math.sin(12 * t)])
    pitch, yaw, roll = -6 + 3 * math.sin(4 * t), -25 * t * t, 2 * math.sin(6 * t)   # UE rotator
    fw, rt, upv = (blender_to_ue_vec(x) for x in ue_axes(pitch, yaw, roll))         # UE<->Blender swap is its own inverse
    d = fw[None, None] + ((u - W / 2) / F)[..., None] * rt + ((v - H / 2) / F)[..., None] * (-upv)
    best = np.full((H, W), np.inf)
    img = np.zeros((H, W), np.float32)
    for ax, val, (ua, va), off in planes:
        with np.errstate(divide="ignore", invalid="ignore"):
            tt = (val - pos[ax]) / d[..., ax]
        ok = (tt > 0) & (tt < best)
        hit = pos + d * tt[..., None]
        mx = ((hit[..., ua] * TPM + off) % 2048).astype(np.float32)
        my = ((hit[..., va] * TPM + off) % 2048).astype(np.float32)
        nrm = np.zeros(3)
        nrm[ax] = 1.0
        cosi = np.abs(d @ nrm) / np.linalg.norm(d, axis=-1)
        foot = tt * np.linalg.norm(d, axis=-1) / F / np.maximum(cosi, 1e-3) * TPM   # texture px per image px
        lvl = np.clip(np.round(np.log2(np.maximum(foot, 1e-6))), 0, len(mips) - 1).astype(int)
        smp = np.zeros((H, W), np.float32)
        for k in np.unique(lvl[ok]) if ok.any() else []:
            sel = ok & (lvl == k)
            smp[sel] = cv2.remap(mips[k], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)[sel]
        img = np.where(ok, smp, img)
        best = np.where(ok, tt, best)
    vw.stdin.write(np.clip(img, 0, 255).astype(np.uint8).tobytes())
    truth.append((i, pos, (pitch, yaw, roll)))
vw.stdin.close()
vw.wait()
p0 = truth[0][1]
with open(os.path.join(a.out, "truth.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["frame", "time", "PosX_cm", "PosY_cm", "PosZ_cm", "Pitch_deg", "Yaw_deg", "Roll_deg", "FOV_h"])
    for i, p, r in truth:
        q = blender_to_ue_vec(p - p0) * 100
        w.writerow([i, f"{i / 30:.4f}", *(f"{x:.3f}" for x in q), *(f"{x:.4f}" for x in r),
                    f"{math.degrees(2 * math.atan(W / 2 / F)):.4f}"])
print("wrote", a.out)
