# Compositing

## Line up in time first: `tools/check_lag.py`
```bash
python tools/check_lag.py --footage clip.mp4 --render render.mp4
```
Correlates the frame-to-frame image shift of footage and render over a range of lags. A head pan gives a sharp peak (0.9–0.98 on real clips). The best lag is the `--lag` for the composite scripts: render frame i ↔ footage frame i + lag. If the render was decoded without `-ignore_editlist` it looks 1–3 frames short and the lag comes out wrong; all tools here decode correctly.

Also compare the **pan amplitude** it prints: if the render pans 10–15 % more or less than the footage, the FOV or the solve's focal is off.

## Replace the outside: `tools/composite_replace.py`
`out = footage·(1−m) + render·m` with the matte dilated by 1 px and feathered (σ 2.2 px).

**Daylight (`--mode match`)**: the game render is usually much darker than real daylight (L 123 vs 174 in one case). The render is converted to LAB and its mean/std are matched, at 85 % strength, to the footage pixels it replaces, measured over the whole clip (not per frame, which would flicker). That removes the "bright car, dark world" look.

**Dark location (`--mode night`)**: the logic flips. The render stays as it is (×1.1) and the real foreground is graded down to the game's light, in linear light:
1. exposure gain (0.55) divided by (1 + 9·luminance), so highlights roll off (dash glare, mirrors, a white sleeve);
2. 92 % saturation, cool tint (B 1.22 / G 1.0 / R 0.82, exposure-neutral), a small blue ambient fill;
3. self-lit parts keep their light: saturated and bright pixels (instrument cluster, screens) at 85 %. Warm hues need much more saturation to count, so skin doesn't glow;
4. strongly saturated orange (daylight foliage through a side window) is drained of colour;
5. a contrast curve `d' = 0.30·(d/0.30)^1.35`. Without it the result looks washed out;
6. Gaussian grain σ 2.
`--sheet sheet.png --frames 0,40,80` writes a contact sheet in seconds, for tuning.

## Put an element on the game: `tools/composite_element.py`
`out = grade(render)·(1−a) + footage·a`, matte eroded 1 px and feathered σ 1.5.
- The render is softened (σ 0.7) to match a phone telephoto and colour-matched at 50 % to the footage's background.
- **Contact shadow**: the bottom 18 % of the silhouette, pushed down 2 % of the element's height, blurred, darkens the ground by 45 %. It sells the contact more than anything else.
- `--shift` / `--scale` move the element in 2D when the game floor doesn't line up (scale is about the time-smoothed bottom centre so the tyres stay put). A constant shift worked because the needed offset was steady (230–255 px over the clip); measure it on a few frames first.
- Lighting can't be changed after the fact: pick a game time of day and location that match the footage (night footage under orange street lamps works at dawn or night, not noon).

## Patch render glitches: `tools/patch_render.py`
```bash
python tools/patch_render.py render.mp4 fixed.mp4 --gap 121 131 --popin 156 6
```
`--gap A B` rebuilds the frames between A and B from A and B (shifted to the in-between position and cross-faded, with the speed ramping from the measured speed at A to that at B). `--popin P N` fades geometry that pops in at frame P over the N frames before it.

## What's still missing (ideas welcome)
- Motion blur on the render during fast pans.
- Lens distortion of the footage applied to the render (~1 % at the corners for glasses footage).
- Grain/softness matching from measured noise rather than a fixed σ.
- Light spill from the game onto the real foreground; reflections in the windscreen.
