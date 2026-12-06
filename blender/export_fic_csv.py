"""Run inside Blender (Text Editor > Run Script): export a camera's animation as a FicsIt-Cam path.

Use it when the camera was solved in Blender (motion tracker, or a camera imported with
import_camera_csv.py and adjusted by hand). Writes the relative Unreal-convention CSV that
tools/place_keys.py reads:

  frame, time, PosX_cm, PosY_cm, PosZ_cm, Pitch_deg, Yaw_deg, Roll_deg, FOV_h

frame 0 = the scene's first frame; position relative to it; Unreal axes (X forward = Blender +Y,
Y right = Blender +X, Z up), centimetres; rotation as an Unreal FRotator in degrees.
FOV_h is the horizontal field of view of the render resolution (what FicsIt-Cam's FOV means
when its sensor aspect equals the render aspect).
"""
import csv
import math
import os

import bpy

CAMERA_NAME = ""   # empty = the scene camera
OUT_PATH = ""      # empty = <camera>_fic.csv next to the .blend

scene = bpy.context.scene
cam = bpy.data.objects[CAMERA_NAME] if CAMERA_NAME else scene.camera
out = OUT_PATH or os.path.join(bpy.path.abspath("//") or os.getcwd(), f"{cam.name}_fic.csv")
unit = scene.unit_settings.scale_length or 1.0
fps = scene.render.fps / scene.render.fps_base
rx = scene.render.resolution_x * scene.render.pixel_aspect_x
ry = scene.render.resolution_y * scene.render.pixel_aspect_y


def hfov(d):
    """Horizontal FOV (deg) of the render, honouring the sensor fit."""
    fit = d.sensor_fit
    if fit == "AUTO":
        fit = "HORIZONTAL" if rx >= ry else "VERTICAL"
    if fit == "HORIZONTAL":
        sw = d.sensor_width
    else:
        sh = d.sensor_height if d.sensor_fit == "VERTICAL" else d.sensor_width
        sw = sh * rx / ry
    return math.degrees(2 * math.atan(sw / 2 / d.lens))


def ue(v):
    return (v[1], v[0], v[2])


def rotator(fwd, right, up):
    pitch = math.degrees(math.atan2(fwd[2], math.hypot(fwd[0], fwd[1])))
    yaw = math.degrees(math.atan2(fwd[1], fwd[0]))
    roll = math.degrees(math.atan2(-right[2], up[2]))
    return pitch, yaw, roll


now = scene.frame_current
rows, p0 = [], None
for fr in range(scene.frame_start, scene.frame_end + 1):
    scene.frame_set(fr)
    m = cam.matrix_world
    loc = m.to_translation() * unit
    r = m.to_3x3().normalized()
    right, up, back = r.col[0], r.col[1], r.col[2]
    fwd = -back
    if p0 is None:
        p0 = loc.copy()
    d = loc - p0
    pitch, yaw, roll = rotator(ue(fwd), ue(right), ue(up))
    rows.append([fr - scene.frame_start, f"{(fr - scene.frame_start) / fps:.4f}",
                 *(f"{v * 100:.3f}" for v in ue(d)), f"{pitch:.4f}", f"{yaw:.4f}", f"{roll:.4f}",
                 f"{hfov(cam.data):.4f}"])
scene.frame_set(now)
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["frame", "time", "PosX_cm", "PosY_cm", "PosZ_cm", "Pitch_deg", "Yaw_deg", "Roll_deg", "FOV_h"])
    w.writerows(rows)
print(f"wrote {len(rows)} frames to {out}")
