#!/usr/bin/env python3
"""Matte one object through a clip with SAM 2.1 video propagation (Ultralytics), CPU or GPU.

Draw one box around the object on the clip's FIRST frame; SAM 2 follows it through the clip.
Writes OUTDIR/0001.png, 0002.png, ... (255 = object) at the source resolution. Frames where
the object was lost are written empty: check those by eye.

  sam2_matte.py clip.mp4 OUTDIR X0 Y0 X1 Y1 [--imgsz 768] [--model sam2.1_t.pt] [--device cpu]

Trim the clip first (e.g. ffmpeg -t 15 -i full.mp4 -c copy clip.mp4) so the box is on frame 1.
Speed on 2 CPU cores: about 3.5 s/frame at imgsz 768, 6-9 s/frame at 1024. Edge detail is
limited by SAM 2's low-resolution mask (~10 px grid at 768): matte_smooth.py steadies the edge.
Needs: pip install torch torchvision ultralytics (weights download on first run).
"""
import argparse
import os
import time

import cv2
import numpy as np
from ultralytics.models.sam import SAM2VideoPredictor

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("clip")
ap.add_argument("outdir")
ap.add_argument("box", nargs=4, type=float, metavar=("X0", "Y0", "X1", "Y1"))
ap.add_argument("--imgsz", type=int, default=768)
ap.add_argument("--model", default="sam2.1_t.pt", help="sam2.1_t/s/b/l.pt")
ap.add_argument("--device", default="cpu")
a = ap.parse_args()

os.makedirs(a.outdir, exist_ok=True)
pred = SAM2VideoPredictor(overrides=dict(conf=0.25, task="segment", mode="predict", imgsz=a.imgsz,
                                         model=a.model, save=False, verbose=False, device=a.device))
t0, n, lost = time.time(), 0, []
for r in pred(source=a.clip, bboxes=[a.box], stream=True):
    n += 1
    if r.masks is not None:
        m = (r.masks.data.cpu().numpy()[0] > 0.5).astype(np.uint8) * 255
    else:
        m = np.zeros(r.orig_shape[:2], np.uint8)
        lost.append(n)
    cv2.imwrite(os.path.join(a.outdir, f"{n:04d}.png"), m)
    if n % 10 == 0:
        print(f"{n} frames, {time.time() - t0:.0f} s", flush=True)
print(f"done: {n} frames" + (f"; object lost on frames {lost}" if lost else ""))
