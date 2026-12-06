"""Paths for the car bottom-model scripts. Set with environment variables:
  CARMODEL_WORK    working folder (outputs; default ./work)
  CARMODEL_FRAMES  full-resolution source frames, named 0001.jpg ... (default WORK/frames)
  CARMODEL_MASKS   SAM 2 masks from tools/sam2_matte.py, 0001.png ... (default WORK/masks)
  CARMODEL_EXT     frame extension (default .jpg)
"""
import glob
import os

import cv2

WORK = os.environ.get("CARMODEL_WORK", "work")
FRAMES = os.environ.get("CARMODEL_FRAMES", os.path.join(WORK, "frames"))
MASKS = os.environ.get("CARMODEL_MASKS", os.path.join(WORK, "masks"))
FRAME = os.path.join(FRAMES, "{:04d}" + os.environ.get("CARMODEL_EXT", ".jpg"))
MASK = os.path.join(MASKS, "{:04d}.png")
N = len(glob.glob(os.path.join(MASKS, "*.png")))
_m = cv2.imread(MASK.format(1), 0) if N else None
H, W = _m.shape if _m is not None else (1080, 1920)
os.makedirs(WORK, exist_ok=True)
