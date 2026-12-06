#!/usr/bin/env python3
"""Solve the camera path of a clip with COLMAP (pycolmap) and export it for FicsIt-Cam and Blender.

Good for hand-held / walking shots where the camera translates (parallax). Moving objects,
the element you will cut out, and people should be masked out of the solve.

Steps: extract frames -> SIFT (masked) -> sequential matching -> incremental mapping ->
level the result (ground plane or camera up) -> metric scale -> interpolate to every frame.

Outputs in --work:
  camera_ue.csv       frame, time, PosX/Y/Z_cm, Pitch/Yaw/Roll_deg, FOV_h  (Unreal axes, relative to frame 0)
                      -> input of place_keys.py
  camera_blender.csv  frame, x_m, y_m, z_m, qw, qx, qy, qz, lens_mm, sensor_w_mm, ...  (Blender world)
                      -> blender/import_camera_csv.py
  points.ply          sparse points in the same Blender world
  solve.json          intrinsics, errors, scale, world frame

World frame: Z up, origin on the ground under the frame-0 camera (or at the camera if no
ground plane was found), +Y = frame-0 viewing direction projected on the ground, metres.

Example
  solve_colmap.py clip.mp4 --work solve/ --step 2 --exclude-masks car_matte/ --mask-grow 25 \\
      --camera-height 1.70
  # walking forward: relax the initial-pair check and fix the focal while mapping
  solve_colmap.py clip.mp4 --work solve/ --forward --focal-px 1335
"""
import argparse
import csv
import json
import math
import os
import shutil
import subprocess

import cv2
import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation, Slerp

from common import blender_to_ue_vec, list_images, ue_rotator

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("video", help="clip (video file) or a folder of frames")
ap.add_argument("--work", required=True, help="output / working folder")
ap.add_argument("--start", type=int, default=0, help="first source frame (0-based)")
ap.add_argument("--end", type=int, default=-1, help="last source frame (inclusive, default: last)")
ap.add_argument("--step", type=int, default=1, help="solve every Nth frame, interpolate the rest")
ap.add_argument("--fps", type=float, default=30.0, help="frame rate for the time column")
ap.add_argument("--exclude-masks", default="", help="folder of masks, white = ignore (e.g. the SAM2 matte); "
                "file k (sorted) belongs to source frame k")
ap.add_argument("--mask-grow", type=int, default=25, help="dilate exclusion masks by N px")
ap.add_argument("--features", type=int, default=6000, help="SIFT features per frame")
ap.add_argument("--overlap", type=int, default=15, help="sequential matching overlap")
ap.add_argument("--model", default="SIMPLE_RADIAL", help="COLMAP camera model")
ap.add_argument("--focal-px", type=float, default=0.0, help="initial focal (px); fixed while mapping, "
                "refined in a final bundle adjustment")
ap.add_argument("--fix-focal", action="store_true", help="keep --focal-px fixed (no final lens refinement)")
ap.add_argument("--forward", action="store_true", help="forward-walking shot: accept nearly forward "
                "initial pairs (init_max_forward_motion 0.999, init_min_tri_angle 4)")
ap.add_argument("--camera-height", type=float, default=0.0, help="camera height above ground at the "
                "first frame (m), sets the scale")
ap.add_argument("--scale", type=float, default=0.0, help="metres per COLMAP unit (overrides --camera-height)")
ap.add_argument("--no-ground", action="store_true", help="don't fit a ground plane; level with the cameras' up")
ap.add_argument("--keep", action="store_true", help="reuse frames/database already in --work")
a = ap.parse_args()

os.makedirs(a.work, exist_ok=True)
img_dir = os.path.join(a.work, "frames")
mask_dir = os.path.join(a.work, "masks")
db = os.path.join(a.work, "database.db")
sparse = os.path.join(a.work, "sparse")

# ---------------------------------------------------------------- frames
if not a.keep or not os.path.isdir(img_dir):
    shutil.rmtree(img_dir, ignore_errors=True)
    os.makedirs(img_dir)
    if os.path.isdir(a.video):
        src = list_images(a.video)
        last = len(src) - 1 if a.end < 0 else a.end
        for k in range(a.start, last + 1, a.step):
            cv2.imwrite(os.path.join(img_dir, f"{k:05d}.png"), cv2.imread(src[k]))
    else:
        tmp = os.path.join(a.work, "_all")
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        subprocess.run(["ffmpeg", "-v", "error", "-i", a.video, "-fps_mode", "passthrough", "-q:v", "1",
                        "-start_number", "0", os.path.join(tmp, "%05d.png")], check=True)
        src = sorted(os.listdir(tmp))
        last = len(src) - 1 if a.end < 0 else a.end
        for k in range(a.start, last + 1, a.step):
            os.replace(os.path.join(tmp, f"{k:05d}.png"), os.path.join(img_dir, f"{k:05d}.png"))
        shutil.rmtree(tmp)
names = sorted(os.listdir(img_dir))
frames = [int(os.path.splitext(n)[0]) for n in names]
H, W = cv2.imread(os.path.join(img_dir, names[0])).shape[:2]
print(f"{len(names)} frames to solve ({W}x{H}), source frames {frames[0]}..{frames[-1]} step {a.step}")

reader = pycolmap.ImageReaderOptions()
reader.camera_model = a.model
if a.exclude_masks:
    shutil.rmtree(mask_dir, ignore_errors=True)
    os.makedirs(mask_dir)
    mfiles = list_images(a.exclude_masks)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * a.mask_grow + 1,) * 2) if a.mask_grow > 0 else None
    for n, k in zip(names, frames):
        m = cv2.imread(mfiles[k], cv2.IMREAD_GRAYSCALE) if k < len(mfiles) else np.zeros((H, W), np.uint8)
        m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
        m = (m > 127).astype(np.uint8) * 255
        if ker is not None:
            m = cv2.dilate(m, ker)
        cv2.imwrite(os.path.join(mask_dir, n + ".png"), 255 - m)   # COLMAP: black = ignore
    reader.mask_path = mask_dir
if a.focal_px > 0:
    reader.camera_params = f"{a.focal_px},{W / 2},{H / 2}" + (",0" if "RADIAL" in a.model else "")

# ---------------------------------------------------------------- COLMAP
if not (a.keep and os.path.exists(db)):
    if os.path.exists(db):
        os.remove(db)
    ext = pycolmap.FeatureExtractionOptions()
    ext.sift.max_num_features = a.features
    pycolmap.extract_features(db, img_dir, camera_mode=pycolmap.CameraMode.SINGLE,
                              reader_options=reader, extraction_options=ext)
    pair = pycolmap.SequentialPairingOptions()
    pair.overlap = a.overlap
    pair.quadratic_overlap = True
    pycolmap.match_sequential(db, pairing_options=pair)

opt = pycolmap.IncrementalPipelineOptions()
opt.multiple_models = False
if a.forward:
    opt.mapper.init_max_forward_motion = 0.999
    opt.mapper.init_min_tri_angle = 4
if a.focal_px > 0:
    opt.ba_refine_focal_length = False
    opt.ba_refine_extra_params = False
shutil.rmtree(sparse, ignore_errors=True)
os.makedirs(sparse)
recs = pycolmap.incremental_mapping(db, img_dir, sparse, opt)
if not recs:
    raise SystemExit("COLMAP found no reconstruction (try --forward, --focal-px, more features or a smaller --step)")
rec = max(recs.values(), key=lambda r: r.num_reg_images())
if rec.num_reg_images() < max(3, len(names) // 2):
    raise SystemExit(f"only {rec.num_reg_images()} of {len(names)} frames registered: the solve failed. "
                     "Try --focal-px with a rough focal (px), --forward for walking shots, or a smaller --step.")
if a.focal_px > 0 and not a.fix_focal:   # free the lens in a final global bundle adjustment
    ba = pycolmap.BundleAdjustmentOptions()
    ba.refine_focal_length = True
    ba.refine_extra_params = True
    pycolmap.bundle_adjustment(rec, ba)
cam = next(iter(rec.cameras.values()))
err = rec.compute_mean_reprojection_error()
print(f"registered {rec.num_reg_images()}/{len(names)} frames, {rec.num_points3D()} points, "
      f"mean reprojection {err:.2f} px, camera {cam.model.name} {np.round(cam.params, 4).tolist()}")

# ---------------------------------------------------------------- poses
pose = {}
for im in rec.images.values():
    if not im.has_pose:
        continue
    T = im.cam_from_world().matrix() if callable(im.cam_from_world) else im.cam_from_world.matrix()
    Rcw, t = T[:, :3], T[:, 3]
    pose[int(os.path.splitext(im.name)[0])] = (Rcw, -Rcw.T @ t)       # world->cam rotation, centre
ks = sorted(pose)
C = np.array([pose[k][1] for k in ks])
pts = np.array([p.xyz for p in rec.points3D.values()])
down0 = np.mean([pose[k][0].T @ np.array([0, 1, 0]) for k in ks], 0)   # COLMAP camera y = image down
down0 /= np.linalg.norm(down0)

# level: ground plane (RANSAC on points below the cameras) or the cameras' mean down
up, ground_d = -down0, None
if not a.no_ground and len(pts) > 50:
    below = pts[((pts - C.mean(0)) @ down0) > 0]
    rng = np.random.default_rng(0)
    best, bestn = None, 0
    # tight tolerance: 0.3% of the typical camera-to-point distance (a loose one tilts the plane into the walls)
    tol = 0.003 * float(np.median(np.linalg.norm(pts - C.mean(0), axis=1)))
    for _ in range(3000 if len(below) > 3 else 0):
        s = below[rng.choice(len(below), 3, replace=False)]
        nrm = np.cross(s[1] - s[0], s[2] - s[0])
        if np.linalg.norm(nrm) < 1e-12:
            continue
        nrm /= np.linalg.norm(nrm)
        if abs(nrm @ down0) < math.cos(math.radians(30)):   # must be roughly horizontal
            continue
        inl = np.abs((below - s[0]) @ nrm) < tol
        if inl.sum() > bestn:
            best, bestn = (s[0], nrm), int(inl.sum())
    if best is not None and bestn > 30:
        cen, nrm = best
        for _ in range(3):                                  # refit on the inliers
            P_ = below[np.abs((below - cen) @ nrm) < tol]
            cen = P_.mean(0)
            nrm = np.linalg.svd(P_ - cen)[2][2]
        if nrm @ down0 > 0:
            nrm = -nrm
        if (C[0] - cen) @ nrm > 0:                          # the camera must be above its ground
            up, ground_d = nrm, cen
            tilt = math.degrees(math.acos(np.clip(-down0 @ up, -1, 1)))
            print(f"ground plane: {len(P_)} inliers, {tilt:.1f} deg from the cameras' mean up")
    if ground_d is None:
        print("no ground plane found; levelling with the cameras' up")

# Blender world axes in COLMAP coordinates
R0, C0 = pose[ks[0]]
f0 = R0.T @ np.array([0, 0, 1.0])
yb = f0 - (f0 @ up) * up
yb /= np.linalg.norm(yb)
zb = up
xb = np.cross(yb, zb)
M = np.stack([xb, yb, zb])                      # COLMAP -> Blender world rotation
origin = C0 if ground_d is None else C0 - ((C0 - ground_d) @ up) * up
h0 = None if ground_d is None else float((C0 - ground_d) @ up)

if a.scale > 0:
    scale = a.scale
elif a.camera_height > 0 and h0:
    scale = a.camera_height / h0
else:
    scale = 1.0
    print("WARNING: no metric scale (pass --camera-height or --scale); output is in COLMAP units")
print(f"scale {scale:.5f} m/unit" + (f", camera height at frame {ks[0]}: {h0 * scale:.3f} m" if h0 else ""))


def to_world(p):
    return (M @ (np.asarray(p) - origin).T).T * scale


# per solved frame: Blender position and camera rotation (columns = right, -down, -forward in world)
Pw = to_world(C)
Rb = []
for k in ks:
    Rcw = pose[k][0]
    r, d, f = (M @ (Rcw.T @ e) for e in np.eye(3))
    Rb.append(np.stack([r, -d, -f], axis=1))
Rb = Rotation.from_matrix(np.array(Rb))

# interpolate to every frame in range
allf = np.arange(ks[0], ks[-1] + 1)
Pi = np.stack([np.interp(allf, ks, Pw[:, j]) for j in range(3)], 1)
Ri = Slerp(ks, Rb)(allf)
fpx = cam.focal_length if hasattr(cam, "focal_length") else cam.params[0]
hfov = math.degrees(2 * math.atan(W / 2 / fpx))
lens = 36.0 * fpx / W
missing = sorted(set(frames) - set(ks))
if missing:
    print(f"not registered (interpolated): {missing}")

with open(os.path.join(a.work, "camera_blender.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["frame", "x_m", "y_m", "z_m", "qw", "qx", "qy", "qz", "lens_mm", "sensor_w_mm",
                "sensor_h_mm", "sensor_fit", "res_x", "res_y", "solved"])
    for i, k in enumerate(allf):
        qx, qy, qz, qw = Ri[i].as_quat()
        w.writerow([int(k), *(f"{v:.6f}" for v in Pi[i]), *(f"{v:.8f}" for v in (qw, qx, qy, qz)),
                    f"{lens:.4f}", "36.0000", f"{36.0 * H / W:.4f}", "HORIZONTAL", W, H, int(k in pose)])

with open(os.path.join(a.work, "camera_ue.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["frame", "time", "PosX_cm", "PosY_cm", "PosZ_cm", "Pitch_deg", "Yaw_deg", "Roll_deg", "FOV_h"])
    for i, k in enumerate(allf):
        m = Ri[i].as_matrix()
        right, upv, fwd = m[:, 0], m[:, 1], -m[:, 2]
        pitch, yaw, roll = ue_rotator(*(blender_to_ue_vec(v) for v in (fwd, right, upv)))
        p = blender_to_ue_vec(Pi[i] - Pi[0]) * 100
        w.writerow([int(k) - ks[0], f"{(k - ks[0]) / a.fps:.4f}", *(f"{v:.3f}" for v in p),
                    f"{pitch:.4f}", f"{yaw:.4f}", f"{roll:.4f}", f"{hfov:.4f}"])

Pp = to_world(pts)
with open(os.path.join(a.work, "points.ply"), "w") as fh:
    fh.write(f"ply\nformat ascii 1.0\nelement vertex {len(Pp)}\nproperty float x\nproperty float y\n"
             "property float z\nend_header\n")
    np.savetxt(fh, Pp, fmt="%.4f")

path_len = float(np.linalg.norm(np.diff(Pi, axis=0), axis=1).sum())
json.dump(dict(width=W, height=H, model=cam.model.name, params=[float(v) for v in cam.params],
               focal_px=float(fpx), hfov_deg=hfov, lens_mm_on_36=lens, mean_reproj_px=float(err),
               registered=len(ks), requested=len(names), points=int(rec.num_points3D()),
               scale_m_per_unit=scale, ground_plane=ground_d is not None,
               camera_height_m=None if h0 is None else h0 * scale, path_m=path_len,
               first_frame=int(ks[0]), last_frame=int(ks[-1]), missing=missing),
          open(os.path.join(a.work, "solve.json"), "w"), indent=1)
print(f"focal {fpx:.1f} px -> hFOV {hfov:.2f} deg ({lens:.2f} mm on 36 mm), path {path_len:.2f} m")
print(f"wrote camera_ue.csv, camera_blender.csv, points.ply, solve.json to {a.work}")
