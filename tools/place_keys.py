#!/usr/bin/env python3
"""Place a solved (relative) camera path in the game world and write FicsIt-Cam keys.

Input: a relative camera CSV (from solve_colmap.py or blender/export_fic_csv.py)
  frame, PosX_cm, PosY_cm, PosZ_cm, Pitch_deg, Yaw_deg, Roll_deg [, FOV_h]
  Unreal axes (X forward, Y right, Z up, cm), position relative to the first frame.

Output: world keys for the FicsIt-Cam editor
  fic_frame, X, Y, Z, Pitch, Yaw, Roll, FOV

  X = Sx + x*cos(psi) - y*sin(psi)
  Y = Sy + x*sin(psi) + y*cos(psi)
  Z = Sz + z
  Yaw = yaw + psi,  psi = --yaw - (yaw of the first CSV frame); pitch and roll unchanged.
  FicsIt frame = CSV frame + --frame-offset (default 1: FicsIt scenes start at frame 1).

Examples
  # keys on every 2nd frame plus the last one, start pose read from the game viewport
  place_keys.py path.csv --start -73685 220304 -1837 --yaw 92.15 --frames 1-197:2,198 --out keys.csv
  # flat floor: remove the road's slope from the path, keep the bumps, lower the camera 30 cm
  place_keys.py path.csv --start ... --yaw ... --flatten-z 2 --z-offset -30
"""
import argparse
import csv
import math

import numpy as np

from common import parse_frames, unwrap_deg

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("csv", help="relative camera CSV")
ap.add_argument("--start", nargs=3, type=float, required=True, metavar=("X", "Y", "Z"),
                help="world position (cm) of the camera at the first frame")
ap.add_argument("--yaw", type=float, required=True, help="world yaw (deg) of the camera at the first frame")
ap.add_argument("--scale", type=float, default=1.0, help="multiply travelled distance (angles untouched)")
ap.add_argument("--frames", default="", help="FicsIt frames to keep, e.g. '1-197:2,198' (default: all)")
ap.add_argument("--frame-offset", type=int, default=1, help="FicsIt frame = CSV frame + offset")
ap.add_argument("--flatten-z", type=int, default=-1, metavar="DEG",
                help="replace Z by the residual of a polynomial fit of this degree (removes a slope, keeps bumps)")
ap.add_argument("--z-offset", type=float, default=0.0, help="add to Z after flattening (cm)")
ap.add_argument("--straighten", nargs=2, type=int, action="append", default=[], metavar=("A", "B"),
                help="replace positions strictly between CSV frames A and B by a straight line (repeatable)")
ap.add_argument("--fov", type=float, default=None, help="horizontal FOV to write (default: CSV FOV_h)")
ap.add_argument("--no-unwrap", action="store_true", help="keep yaw in -180..180 (default: unwrap so the "
                "camera never spins the long way round)")
ap.add_argument("--out", required=True)
a = ap.parse_args()

rows = list(csv.DictReader(open(a.csv)))
fr = np.array([int(r["frame"]) for r in rows])
P = np.array([[float(r[k]) for k in ("PosX_cm", "PosY_cm", "PosZ_cm")] for r in rows]) * a.scale
R = np.array([[float(r[k]) for k in ("Pitch_deg", "Yaw_deg", "Roll_deg")] for r in rows])
fov = [a.fov if a.fov is not None else float(r.get("FOV_h") or "nan") for r in rows]

for lo, hi in a.straighten:
    i0, i1 = int(np.where(fr == lo)[0][0]), int(np.where(fr == hi)[0][0])
    t = (fr[i0 + 1:i1] - lo) / (hi - lo)
    P[i0 + 1:i1] = P[i0] + t[:, None] * (P[i1] - P[i0])

if a.flatten_z >= 0:
    c = np.polyfit(fr, P[:, 2], a.flatten_z)
    P[:, 2] = P[:, 2] - np.polyval(c, fr)
    print(f"flattened Z: residual range {P[:, 2].min():.1f} .. {P[:, 2].max():.1f} cm")
P[:, 2] += a.z_offset

psi = a.yaw - R[0, 1]
c, s = math.cos(math.radians(psi)), math.sin(math.radians(psi))
Sx, Sy, Sz = a.start
X = Sx + P[:, 0] * c - P[:, 1] * s
Y = Sy + P[:, 0] * s + P[:, 1] * c
Z = Sz + P[:, 2]
yaw = R[:, 1] + psi
yaw = (yaw + 180.0) % 360.0 - 180.0
if not a.no_unwrap:
    yaw = np.array(unwrap_deg(list(yaw)))
    if yaw.min() < -180 or yaw.max() > 180:
        print(f"yaw crosses +-180: unwrapped to {yaw.min():.2f} .. {yaw.max():.2f}")

keep = set(parse_frames(a.frames)) if a.frames else None
n = 0
with open(a.out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["fic_frame", "X", "Y", "Z", "Pitch", "Yaw", "Roll", "FOV"])
    for i in range(len(rows)):
        ff = int(fr[i]) + a.frame_offset
        if keep is not None and ff not in keep:
            continue
        w.writerow([ff, f"{X[i]:.2f}", f"{Y[i]:.2f}", f"{Z[i]:.2f}", f"{R[i, 0]:.4f}", f"{yaw[i]:.4f}",
                    f"{R[i, 2]:.4f}", "" if math.isnan(fov[i]) else f"{fov[i]:.3f}"])
        n += 1
dist = np.linalg.norm(np.diff(P, axis=0), axis=1).sum() / 100
print(f"psi={psi:.4f} deg, scale={a.scale}, path {dist:.1f} m, wrote {n} keys to {a.out}")
