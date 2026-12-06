# Tests

`make_synthetic.py` renders a 60-frame clip of a camera walking ~6 m through a textured room (ground plane + three walls), with known pose per frame, and writes `truth.csv` in the same format as `solve_colmap.py`'s `camera_ue.csv`. `compare_paths.py` compares the two and exits non-zero above the tolerances (5 cm, 0.5°).

```bash
python tests/make_synthetic.py /tmp/syn
python tools/solve_colmap.py /tmp/syn/clip.mp4 --work /tmp/syn/solve --step 2 --camera-height 1.6
python tests/compare_paths.py /tmp/syn/solve/camera_ue.csv /tmp/syn/truth.csv
```

Expected: 30/30 frames registered, ~0.2 px reprojection, position error ≤ ~1.5 cm, angle error ≤ ~0.05°.

The synthetic renderer blurs the texture with distance (a simple mip-map). Without it, the far floor aliases into features that stick to the screen, and COLMAP drifts badly; worth knowing if you ever solve footage of fine, repetitive textures at grazing angles.
