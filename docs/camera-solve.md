# Camera solve

The game camera can only move like the real one if the real camera path is known: position, rotation and lens, per frame, at a real-world scale. Three kinds of shots came up, each needing a different approach.

## 1. Walking / hand-held shots: `tools/solve_colmap.py`
Structure-from-motion with [COLMAP](https://colmap.github.io/) through pycolmap.

```bash
python tools/solve_colmap.py clip.mp4 --work solve/ --step 2 \
    --exclude-masks car_matte/ --mask-grow 25 --camera-height 1.70
```

- **Mask out** everything that moves on its own: the element you will cut out (use its SAM 2 matte), other cars (e.g. YOLO detections), people, your own hands. White = ignore; masks are dilated by `--mask-grow`.
- `--step 2` solves every second frame and interpolates (positions linearly, rotations by slerp). All frames registered is the goal; the script stops if fewer than half do.
- **Scale**: SfM has none. Give the camera height at the first frame (`--camera-height`, from a ground plane fitted to the points below the camera), or `--scale` metres per unit from a measurement you trust. Good references: a car's wheelbase/track/height, a parking stall (~2.5 m), a tape measure on site. Expect ±5–10 % from a single reference; use the median of several.
- **Forward walking** (towards the subject): COLMAP's default initial-pair check rejects nearly forward motion and a free focal goes degenerate. Use `--forward` (init_max_forward_motion 0.999, init_min_tri_angle 4) and a rough `--focal-px`, which is held fixed while mapping and freed in a final bundle adjustment.
- **Telephoto**: depth along the view ray is weakly constrained; positions along it get noisy. Despike/smooth positions (not rotations) before placing, or key less often.
- **Rolling shutter** is not modelled. A phone at speed shows ~1 px of shear residual, which is usually fine.
- Outputs: `camera_ue.csv` (for `place_keys.py`), `camera_blender.csv` + `points.ply` (for `blender/import_camera_csv.py`), `solve.json` (focal, FOV, error, scale).

**Verified** on a synthetic clip with exact ground truth (`tests/`): 30 of 30 frames registered, 0.18 px reprojection, max position error 1.4 cm over a 6 m walk, max angle error 0.04°, focal within 0.2 %.

### World frame and conventions
- Solve/Blender world: Z up (ground normal), origin on the ground under the first camera, +Y = first viewing direction projected on the ground, X right, metres.
- `camera_ue.csv`: Unreal axes (X forward = Blender +Y, Y right = Blender +X, Z up), centimetres, relative to the first frame; rotation as `FRotator` degrees. Rotation is absolute in that world, so the first yaw is ~0 and pitch/roll are the real ones.

## 2. Shots from inside a car (dashboard visible)
SfM on the whole frame fails here: the car interior is rigid with the camera's car but the world outside moves. Blender's tracker on the exterior alone also failed (15–100 px solve error). What worked, in Python/OpenCV:
1. **Interior tracks** (KLT on the dashboard, pillars; reject arms, steering wheel, mirror glass) → bundle adjustment of the head's motion relative to the car, plus focal and distortion, with loop-closure matches across a head pan. ~1.3 px.
2. **Exterior tracks** → per-frame car pose given the head motion, anchored to the speedometer (speed × time = distance, read off the cluster). ~0.8 px, every frame including the pan.
3. **Gravity** from vertical lines in the scenery; check: the road should triangulate at a plausible height under the camera (1.2 m for a sedan).

Lessons:
- Smart-glasses footage had no rolling shutter (the glasses' stabilisation corrects it) and ~1 % corner distortion.
- Containers can report odd frame rates (30.307 fps) that are just timestamp jitter. Treat the clip as frame-exact 30 fps and **read every input frame by frame**; never through an `fps` filter, which silently drops or duplicates frames.
- Where the speedometer is unreadable (during the head pan), positions can jump. Replace them with a straight line between good frames (`place_keys.py --straighten A B`); leave rotations alone.

## 3. Solving in Blender
If you solve with Blender's own tracker (or adjust an imported solve), export the camera with `blender/export_fic_csv.py`. It writes the same `camera_ue.csv` format, including the horizontal FOV of the render resolution and sensor fit. Round trip import → export reproduces the solve exactly (tested).
