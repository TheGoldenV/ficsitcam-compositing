# Matting

Two jobs need a matte: keeping the real foreground (a car interior) and replacing what is outside it, or cutting an element (a parked car) out of its world. Both start the same way.

## 1. SAM 2 video propagation: `tools/sam2_matte.py`
```bash
ffmpeg -t 15 -i full.mp4 -c copy clip.mp4          # the box goes on the clip's first frame
python tools/sam2_matte.py clip.mp4 sam2/ 359 247 1361 680 --imgsz 768
```
- One box on frame 1 is enough: SAM 2.1-tiny held a car through a 15 s walk-around and a 5 s walk-up, including the windows (what you see through the glass counts as car), and kept a hand and passing objects out.
- CPU speed: ~3.5 s/frame at imgsz 768, 6–9 s/frame at 1024 (2 cores).
- Weak spots: the mask is binary on a coarse grid (~10 px at 768), so edges **jitter frame to frame**, worst at tyres and the underbody; motion-blurred frames get a hard edge on a blurred object.

For "keep the inside, replace the outside" the inverse is what you want: matte the windows/exterior, or matte the interior and invert. White must mean "replace" for `composite_replace.py`.

## 2. Steadying the edge: `tools/matte_smooth.py`
```bash
python tools/matte_smooth.py --frames clip.mp4 --masks sam2/ --out smooth/
```
Tracks the object's own image motion (KLT inside the eroded matte, homography per frame with MAGSAC; a car body gave a median of 600 inliers at 0.5 px), then averages each frame's matte with its ±6 neighbours warped onto it (Gaussian weights, σ 3 frames). Chains through weakly tracked frames (motion-blur whips) are skipped. It prints the edge wobble before and after; on a real clip the frame-to-frame wobble of the outline dropped from ~0.8 px to ~0.15 px.

## 3. Optional: a model for the bottom edge of a car (`extras/car_bottom_model/`)
Tyres and the sill are where a cut-out car looks wrong first: the matte there is dark-on-dark and wobbles. This set of scripts replaces the bottom edge with a fitted model:
- each visible tyre = two equal ellipses (near and far sidewall) joined by a flat tread bottom ("a squished half circle"); the outer side and contact point are fitted both ways, the inner side (often the car's own shadow) only as an upper bound;
- the sill and bumper lip = straight lines between the tyres;
- the model is smoothed over time in car-relative coordinates (position ±8 frames, shape ±20 frames, weighted median), then rendered anti-aliased and blended into the smoothed matte.

Result on a 3/4 view of a sedan: bottom-edge wobble 0.75 → 0.19 px mean (max 3.8 → 0.9 px). **It is tuned for that one view** (rear-near, front-near and far-front tyres visible, car partly cut by the frame border at times); treat it as a starting point, not a general tool. Run order and settings are in that folder's README.

## Known limits
- Cast shadows and ground reflections of the element are not in the matte; `composite_element.py` adds a soft contact shadow instead.
- Reflections in paint and glass show the real location. That is inherent to the footage.
