# Media

Before/after clips for the main README. Suggested files (keep each GIF under ~5 MB so GitHub shows it inline):

- `drive-before.gif` / `drive-after.gif`: the in-car clip, original vs. daylight composite
- `cave-before.gif` / `cave-after.gif`: same path in a dark cave (night grade)
- `car-before.gif` / `car-after.gif`: the cut-out car, original vs. composite

Make a GIF from a composite (480 px wide, 15 fps, 4 s from 2 s in):

```bash
ffmpeg -ss 2 -t 4 -i comp.mp4 -vf "fps=15,scale=480:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer" media/drive-after.gif
```

Side by side in one GIF:

```bash
ffmpeg -ss 2 -t 4 -i original.mp4 -ss 2 -t 4 -i comp.mp4 -filter_complex "[0]scale=360:-2[l];[1]scale=360:-2[r];[l][r]hstack,fps=15,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse" media/drive-side-by-side.gif
```

Blur or crop licence plates, faces and anything else private before committing.
