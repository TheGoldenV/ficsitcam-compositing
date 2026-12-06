#!/usr/bin/env python3
"""Compare two Unreal-convention camera CSVs (e.g. a solve against truth.csv). Exits 1 above the tolerances."""
import csv
import sys

import numpy as np

A = list(csv.DictReader(open(sys.argv[1])))
B = {r["frame"]: r for r in csv.DictReader(open(sys.argv[2]))}
pos_tol = float(sys.argv[3]) if len(sys.argv) > 3 else 5.0     # cm
ang_tol = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5     # deg
dp, da = [], []
for r in A:
    s = B.get(r["frame"])
    if s is None:
        continue
    dp.append(np.linalg.norm([float(r[k]) - float(s[k]) for k in ("PosX_cm", "PosY_cm", "PosZ_cm")]))
    da.append(max(abs((float(r[k]) - float(s[k]) + 180) % 360 - 180) for k in ("Pitch_deg", "Yaw_deg", "Roll_deg")))
dp, da = np.array(dp), np.array(da)
fov = abs(float(A[0]["FOV_h"]) - float(B[A[0]["frame"]]["FOV_h"]))
print(f"{len(dp)} frames: position error median {np.median(dp):.2f} cm, max {dp.max():.2f} cm; "
      f"angle error median {np.median(da):.3f} deg, max {da.max():.3f} deg; FOV error {fov:.3f} deg")
sys.exit(0 if dp.max() < pos_tol and da.max() < ang_tol and fov < ang_tol else 1)
