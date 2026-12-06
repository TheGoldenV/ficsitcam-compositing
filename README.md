# FicsIt-Cam footage compositing

Put real footage into [Satisfactory](https://www.satisfactorygame.com/), or Satisfactory into real footage, with the game camera moving exactly like the real one.

The pipeline recovers the real camera's path from a clip, places that path in the game world, drives the game camera with the [FicsIt-Cam](https://ficsit.app/mod/FicsItCam) mod, renders it, and composites the render with the footage through a matte.

Two directions are covered:

| | Keep from the footage | Replace with the game | Example |
|---|---|---|---|
| **Replace the world** | the foreground (a car interior, your arms, the mirror) | everything seen outside | a drive filmed on smart glasses, now through a factory, by day or in a dark cave |
| **Cut out an element** | one object (a parked car) | everything around it | a car filmed walking around it at night, now standing on a foundation at dawn |

<!-- Before/after GIFs: drop them in media/ (see media/README.md) and uncomment.
| Before | After |
|---|---|
| ![](media/drive-before.gif) | ![](media/drive-after.gif) |
| ![](media/cave-before.gif) | ![](media/cave-after.gif) |
| ![](media/car-before.gif) | ![](media/car-after.gif) |
-->

## How it works

```
footage ──► camera solve ──► place in world ──► FicsIt-Cam keys ──► /fic render ──┐
   │        solve_colmap.py   place_keys.py      (typed in editor)                   │
   │        or Blender                                                               ▼
   └──────► matte (SAM 2) ──► steady edges ───────────────────────────────► composite ──► out.mp4
            sam2_matte.py     matte_smooth.py                     check_lag.py, composite_*.py
```

1. **Solve the camera.** `tools/solve_colmap.py` runs COLMAP on the clip (with the moving subject masked out), levels it on the ground plane, sets the metric scale from the camera height, and writes the path in Unreal's axes and units. In-car shots need a different trick, described in [docs/camera-solve.md](docs/camera-solve.md). Blender users can solve there and export with `blender/export_fic_csv.py`.
2. **Place it in the game.** Frame the first shot in the game and read the camera position and heading. `tools/place_keys.py` rotates and moves the path there, flattens slopes for flat floors, and unwraps yaw so FicsIt-Cam never spins the long way round.
3. **Key FicsIt-Cam.** Type the keys into the FicsIt-Cam editor with Auto Keyframe on (Export/Import crashes on 1.4.0, see [docs/ficsitcam-notes.md](docs/ficsitcam-notes.md)). Keys every second frame are plenty. Set the sensor aspect to the render aspect and the FOV from the solve, then `/fic render <scene>`.
4. **Matte.** `tools/sam2_matte.py` follows the subject from one box on the first frame; `tools/matte_smooth.py` removes the edge jitter with motion-compensated temporal smoothing.
5. **Composite.** `tools/check_lag.py` confirms the render lines up in time. Then either:
   - `tools/composite_replace.py`: game behind the foreground, with a daylight colour match or a night grade that darkens the real interior to the game's light;
   - `tools/composite_element.py`: the element on top of the game, with colour matching, softening and a contact shadow.
   `tools/patch_render.py` repairs blank frames and pop-in that the game's streaming leaves in a render.

## Install

Python 3.10+ and ffmpeg on the PATH.

```bash
pip install -r requirements.txt            # numpy, scipy, opencv, pycolmap, scikit-image
pip install torch torchvision ultralytics  # only for sam2_matte.py
```

In game: Satisfactory with the FicsIt-Cam mod (installed with the Satisfactory Mod Manager).

## Quick start

```bash
# 1. camera path (mask out the car you'll keep, give the camera height for scale)
python tools/sam2_matte.py clip.mp4 car_matte/ 359 247 1361 680
python tools/solve_colmap.py clip.mp4 --work solve/ --step 2 --exclude-masks car_matte/ --camera-height 1.7

# 2. world keys: start pose read from the game, a key every 2nd frame plus the last
python tools/place_keys.py solve/camera_ue.csv --start -60000 250000 -3250 --yaw 95 \
    --frames 1-449:2,450 --out keys.csv
#    ... type keys.csv into FicsIt-Cam, /fic render myscene

# 3. composite
python tools/matte_smooth.py --frames clip.mp4 --masks car_matte/ --out car_alpha/
python tools/check_lag.py --footage clip.mp4 --render render.mp4
python tools/composite_element.py --footage clip.mp4 --matte car_alpha/ --render render.mp4 --out comp.mp4
```

Every script has `--help` with the details and options.

## What's in here

| Path | What |
|---|---|
| `tools/solve_colmap.py` | clip → camera path (Unreal CSV for FicsIt-Cam, Blender CSV, sparse points) |
| `tools/place_keys.py` | relative path → world keys; flatten Z, straighten bad stretches, unwrap yaw |
| `tools/sam2_matte.py` | object matte from one box (SAM 2.1 video propagation) |
| `tools/matte_smooth.py` | motion-compensated temporal smoothing of a matte, with a wobble report |
| `tools/check_lag.py` | time alignment of render and footage |
| `tools/composite_replace.py` | game behind the foreground (`--mode match` daylight, `--mode night`) |
| `tools/composite_element.py` | matted element over the game, contact shadow, 2D nudge |
| `tools/patch_render.py` | rebuild blank/flash frames, fade in popping geometry |
| `blender/import_camera_csv.py` | solve → animated Blender camera (+ points, footage background) |
| `blender/export_fic_csv.py` | Blender camera → FicsIt-Cam path CSV |
| `extras/car_bottom_model/` | tyre/sill model that steadies the bottom edge of a car matte |
| `tests/` | synthetic clip with ground truth; checks the solve end to end |
| `docs/` | [camera solve](docs/camera-solve.md), [FicsIt-Cam notes](docs/ficsitcam-notes.md), [matting](docs/matting.md), [compositing](docs/compositing.md) |

## Gotchas that cost the most time

- **FicsIt-Cam renders look 1–3 frames short** because the MP4 edit list hides the first frames. Decode with `ffmpeg -ignore_editlist 1`. Every tool here does.
- **Never read footage or mattes through an `fps` filter.** A clip stamped at 30.307 fps is still 30 fps frame for frame; resampling drops frames and the render drifts out of sync.
- **Yaw crossing ±180°** makes FicsIt-Cam spin 360° between two keys. Unwrap it (`place_keys.py` does).
- **Sensor aspect ≠ render aspect** gives bars and the wrong FOV.
- **Slopes:** a path solved on a downhill road goes under a flat game floor. Use `place_keys.py --flatten-z 2`.
- **Export/Import crashes** on FicsIt-Cam 1.4.0; type the keys instead (details in the notes).

## Tests

```bash
python tests/make_synthetic.py /tmp/syn
python tools/solve_colmap.py /tmp/syn/clip.mp4 --work /tmp/syn/solve --step 2 --camera-height 1.6
python tests/compare_paths.py /tmp/syn/solve/camera_ue.csv /tmp/syn/truth.csv
# 59 frames: position error max ~1.4 cm, angle error max ~0.04 deg
```

## Credits and licence

MIT licence (see `LICENSE`). Uses [COLMAP](https://colmap.github.io/)/pycolmap, [SAM 2](https://github.com/facebookresearch/sam2) through [Ultralytics](https://github.com/ultralytics/ultralytics), OpenCV and ffmpeg. FicsIt-Cam is by Panakotta00. Satisfactory is a trademark of Coffee Stain Studios; this project is not affiliated with them, and contains no game assets.
