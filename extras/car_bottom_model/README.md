# Car bottom-edge model (matte v2)

Replaces the jittery bottom edge of a SAM 2 car matte (tyres, sill, bumper lip) with a fitted, time-smoothed model. Tuned on one clip: a sedan seen in 3/4 view with three tyres visible (near rear R, near front F, far-side front X under the bumper corner). Expect to adapt `bottom_model.py` (tyre naming, `TW` tread/radius ratio, which side of each tyre is reliable) for other views.

Paths come from environment variables (see `config.py`):

```bash
export CARMODEL_WORK=work/          # outputs
export CARMODEL_FRAMES=frames/      # 0001.jpg ... full-resolution source frames
export CARMODEL_MASKS=sam2/         # 0001.png ... from tools/sam2_matte.py
ffmpeg -i clip.mp4 -fps_mode passthrough -start_number 1 -q:v 2 frames/%04d.jpg
```

Run in order:

1. `python track_car.py`: car-body homographies frame to frame (KLT + MAGSAC) → `H_car.npy`
2. `python mctf.py $CARMODEL_MASKS work/pooled 6 3.0`: motion-compensated temporal average of the matte → `pooled/`
3. `python fit_all.py`: per-frame bottom model (tyre ellipses, sill and lip lines) → `fits.json`
4. `python smooth_render.py`: model smoothed in car-relative coordinates, final soft matte → `alpha/`
5. `python wobble_win.py work/alpha 2-174 282-403`: QC, frame-to-frame edge wobble per window (`CARMODEL_SKIP=120-165` leaves out a motion-blur stretch)

The tyre model: two equal ellipses (near and far sidewall) offset by the tread width, joined by a flat bottom. The outer side and the contact point are fitted both ways; the inner side (often the car's own shadow) only as an upper bound. The far tyre shares the near front tyre's shape (same steering).
