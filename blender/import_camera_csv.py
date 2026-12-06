"""Run inside Blender: build an animated camera from tools/solve_colmap.py's camera_blender.csv.

Creates (or reuses) a camera object, keys location + rotation (quaternion) on every frame with
linear interpolation, sets lens/sensor, scene resolution, fps and frame range, and optionally
loads the sparse points (points.ply) and the footage as the camera background, so you can
check the solve by scrubbing and move/scale the path before exporting it with export_fic_csv.py.
"""
import csv
import os

import bpy

CSV_PATH = "//solve/camera_blender.csv"   # '//' = next to the .blend
PLY_PATH = "//solve/points.ply"           # empty to skip
FOOTAGE = ""                              # optional clip shown behind the camera
CAMERA_NAME = "SolvedCam"
FPS = 30
FIRST_FRAME = 1                           # Blender frame for the CSV's first row

rows = list(csv.DictReader(open(bpy.path.abspath(CSV_PATH))))
scene = bpy.context.scene
cam = bpy.data.objects.get(CAMERA_NAME)
if cam is None:
    cam = bpy.data.objects.new(CAMERA_NAME, bpy.data.cameras.new(CAMERA_NAME))
    scene.collection.objects.link(cam)
cam.animation_data_clear()
cam.rotation_mode = "QUATERNION"
r0 = rows[0]
cam.data.lens = float(r0["lens_mm"])
cam.data.sensor_width = float(r0["sensor_w_mm"])
cam.data.sensor_height = float(r0["sensor_h_mm"])
cam.data.sensor_fit = r0["sensor_fit"]
scene.render.resolution_x, scene.render.resolution_y = int(r0["res_x"]), int(r0["res_y"])
scene.render.fps = FPS
f0 = int(r0["frame"])
prefs = bpy.context.preferences.edit
old_interp = prefs.keyframe_new_interpolation_type
prefs.keyframe_new_interpolation_type = "LINEAR"
for r in rows:
    fr = int(r["frame"]) - f0 + FIRST_FRAME
    cam.location = (float(r["x_m"]), float(r["y_m"]), float(r["z_m"]))
    cam.rotation_quaternion = (float(r["qw"]), float(r["qx"]), float(r["qy"]), float(r["qz"]))
    cam.keyframe_insert("location", frame=fr)
    cam.keyframe_insert("rotation_quaternion", frame=fr)
prefs.keyframe_new_interpolation_type = old_interp
scene.frame_start, scene.frame_end = FIRST_FRAME, FIRST_FRAME + len(rows) - 1
scene.camera = cam

if PLY_PATH and os.path.exists(bpy.path.abspath(PLY_PATH)):
    verts = []
    with open(bpy.path.abspath(PLY_PATH)) as f:
        for line in f:
            if line.strip() == "end_header":
                break
        verts = [tuple(map(float, line.split()[:3])) for line in f if line.strip()]
    me = bpy.data.meshes.new("SolvePoints")
    me.from_pydata(verts, [], [])
    scene.collection.objects.link(bpy.data.objects.new("SolvePoints", me))

if FOOTAGE:
    clip = bpy.data.movieclips.load(bpy.path.abspath(FOOTAGE))
    cam.data.show_background_images = True
    bg = cam.data.background_images.new()
    bg.source = "MOVIE_CLIP"
    bg.clip = clip
    bg.frame_method = "FIT"
print(f"{CAMERA_NAME}: {len(rows)} keys, frames {scene.frame_start}-{scene.frame_end}")
