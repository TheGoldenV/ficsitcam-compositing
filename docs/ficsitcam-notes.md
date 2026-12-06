# FicsIt-Cam notes

What matters when you drive [FicsIt-Cam](https://github.com/Panakotta00/FicsIt-Cam) from a solved camera path. Checked on FicsIt-Cam 1.4.0 with Satisfactory 1.x (Unreal Engine 5.6); read the mod's source if your version differs.

## Units and axes
- Key values are **world centimetres** and Unreal axes: X forward, Y right, Z up. Measured in game: moving the camera 400 units shifts the view by exactly the expected amount for 4 m, and an 8 m foundation measures 800 units (±2 %). So a metric solve converts with ×100.
- Rotation keys are an Unreal `FRotator` (Pitch, Yaw, Roll in degrees). The camera pose equals the keys: the mod attaches the camera to a pawn at zero offset.
- **Yaw is interpolated per channel without wrapping.** A path that crosses ±180° spins the long way round between two keys. `place_keys.py` unwraps the yaw column (adds/subtracts 360 so each step is ≤ 180°); FicsIt-Cam is happy with values like 187°.
- Pitch is clamped at −89.9 in the editor.

## Field of view
- With *Use Cinematic Camera* (default) the camera is a `UCineCameraComponent` whose filmback is the scene's **Sensor Dimension**. FOV is horizontal across the sensor width, and the image is constrained to the sensor aspect.
- **Set the sensor aspect equal to the render aspect**, or you get bars / a wrong FOV. Example for a portrait 1408×1872 (or 704×936) render: 23.76 × 31.59 mm.
- The solve's FOV is for its own image width W and focal f (px): `hFOV = 2·atan(W / 2f)`. If you render at another width with the same framing, keep the same hFOV.

## Timing and keys
- Frames are integers; scene FPS defaults to 60. Set it to the footage rate (usually 30).
- The render evaluates each frame as `(float)FrameProgress / FPS * FPS`, which can land about 1e-5 below the integer. **Never use Step keys**; Linear or Ease are fine.
- Key types: Ease (default for new keys), Ease-In/Out, Linear, Step. The earlier key's type governs the interval. Ease/Ease-In/Out are cubic Béziers with auto tangents (⅓ of the neighbour gap).
  - With keys every 2 frames, Ease and Linear give the same in-between frame (the midpoint).
  - With sparse keys, Ease stops the camera at every key: switch to Linear (box-select the Position and Rotation rows, right-click a key, third entry; the menu may draw blank, order is Ease, Ease-In/Out, Linear, Step).
- Before the first key the first value holds; after the last key the last value holds.
- **Pre-roll**: an Animation Start below 1 (e.g. −89) with a key at the start equal to the frame-1 pose gives the world time to stream in. In the render, index k = scene frame k + (pre-roll offset); pass that offset to the composite as `--lag`. One stray player-view frame may precede the range.

## Getting keys in: Export / Import is broken on 1.4.0
- File → Export of any scene with a camera crashes the game: `FArchive does not support FObjectPtr serialization. Use FArchiveUObject instead.` The crash comes from post-process attributes (`TInstancedStruct`) written by `UFICCamera::Serialize` into the plain `FArchive` that `AFICScene::SaveToFile` uses (introduced in the "Post Process Settings Attributes" change). Import runs the same code in load direction, so it is very likely broken too, which also rules out hand-built `.fic_scene` files.
- Scenes **are** stored safely in the save game (that archive supports object pointers). Save often.
- Working method: **type the keys in the editor** with *Auto Keyframe* on (Editor Settings). For each key: set Current Frame, then type X, Y, Z, Pitch, Yaw, Roll into the camera's Details panel. Auto Keyframe keys every attribute at the edited frame, so set FOV/Aperture once at frame 1.
  - Click a field, Ctrl+A, type the value, then click the next field (focus change commits). Tab does not move between fields. Fields show truncated numbers; the stored value is exact.
  - Keys every 2 frames are plenty for 30 fps hand-held motion (100 keys for a 6.6 s clip).
  - The viewport captures the mouse when the editor opens; right-click in it once to free the cursor. A stray mouse move then rotates the camera and Auto Keyframe records it, so re-check frame 1 after opening the editor. Keep *Lock Viewport Camera* off while typing.
  - There is no "offset all keys": choose the start position and heading before typing.
- A real fix would be a mod rebuild that serialises through an `FArchiveUObject`; with that, a one-shot import of `place_keys.py` output becomes possible.

## Useful commands
- `/fic` opens the FicsIt-Cam window (create scenes there). `/fic edit <scene>` opens an existing scene. `/fic render <scene>` renders it.
- Reading the start pose: frame the shot in the game, then create a temporary scene inside the editor (`/fic create tmp`): its new camera takes the viewport pose. Read X, Y, Z and Yaw from it, then delete the scene.
- New scene objects (View menu → New Scene Object): Camera, ParticleSystem, WorldSettings.

## Time of day
- A **WorldSettings** scene object animates *Time of Day* while it is active. The value is minutes after midnight (the mod calls `SetDaySeconds(60 × value)`): 330–360 = blue night/twilight, 390 = grey pre-dawn, 420 = warm sunrise, 720 = noon.

## Renders
- Output: `%LOCALAPPDATA%\FactoryGame\Saved\SaveGames\FicsItCam\<scene>\<date-time>.mp4`, H.264 at the scene resolution and FPS, plus an AAC track of game audio. A 198-frame 704×936 render takes 15–30 s.
- **The MP4 edit list hides the first 1–3 frames.** Plain decoding reports e.g. 196 of 198 frames and makes the render look 2 frames short (and the alignment off). Decode with `ffmpeg -ignore_editlist 1 -i render.mp4 …` and no `fps` filter; every tool here does that.
- Renders are deterministic: a streaming glitch (blank/flash frames, trees popping in) happens on the same frames every time. Re-rendering won't fix it; `tools/patch_render.py` patches it.
