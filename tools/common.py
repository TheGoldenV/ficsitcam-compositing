"""Shared helpers: frame I/O through ffmpeg, image sequences, colour matching, Unreal rotators.

Every reader decodes frame by frame (no fps filter), so a file whose container rate is a
little off (e.g. 30.307 fps on a phone clip) still gives exactly one image per frame.
"""
import glob
import json
import math
import os
import subprocess

import cv2
import numpy as np

IMG_EXT = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".exr")


def probe_size(path):
    """(width, height) of the first video stream."""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height", "-of", "json", path],
                         capture_output=True, text=True, check=True).stdout
    s = json.loads(out)["streams"][0]
    return int(s["width"]), int(s["height"])


def list_images(path):
    """Sorted image files of a directory (or a glob pattern)."""
    files = glob.glob(path) if any(c in path for c in "*?[") else \
        [os.path.join(path, f) for f in os.listdir(path)]
    return sorted(f for f in files if f.lower().endswith(IMG_EXT))


def iter_frames(src, size=None, gray=False, ignore_editlist=True):
    """Yield frames (BGR uint8, or single-channel if gray) from a video file or an image folder.

    size=(w, h) resizes with Lanczos. ignore_editlist=True returns frames that an MP4 edit
    list would hide: FicsIt-Cam renders hide their first 1-3 frames that way.
    """
    if os.path.isdir(src) or any(c in src for c in "*?["):
        for f in list_images(src):
            im = cv2.imread(f, cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)
            if size is not None and (im.shape[1], im.shape[0]) != tuple(size):
                im = cv2.resize(im, tuple(size), interpolation=cv2.INTER_LANCZOS4)
            yield im
        return
    w, h = size if size is not None else probe_size(src)
    pix, ch = ("gray", 1) if gray else ("bgr24", 3)
    cmd = ["ffmpeg", "-v", "error"] + (["-ignore_editlist", "1"] if ignore_editlist else []) + \
          ["-i", src, "-map", "0:v:0", "-fps_mode", "passthrough"]
    if size is not None:
        cmd += ["-vf", f"scale={w}:{h}:flags=lanczos"]
    cmd += ["-f", "rawvideo", "-pix_fmt", pix, "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    n = w * h * ch
    try:
        while True:
            b = p.stdout.read(n)
            if len(b) < n:
                break
            f = np.frombuffer(b, np.uint8).reshape(h, w) if gray else np.frombuffer(b, np.uint8).reshape(h, w, 3)
            yield f
    finally:
        p.stdout.close()
        p.wait()


def read_all(src, size=None, gray=False, ignore_editlist=True):
    return np.stack(list(iter_frames(src, size, gray, ignore_editlist)))


def source_size(src):
    if os.path.isdir(src) or any(c in src for c in "*?["):
        im = cv2.imread(list_images(src)[0], cv2.IMREAD_UNCHANGED)
        return im.shape[1], im.shape[0]
    return probe_size(src)


class VideoWriter:
    """H.264 writer fed with BGR uint8 frames."""

    def __init__(self, path, w, h, fps=30, crf=17):
        self.p = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                                   "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
                                   "-crf", str(crf), "-preset", "veryfast", "-pix_fmt", "yuv420p", path],
                                  stdin=subprocess.PIPE)

    def write(self, frame):
        self.p.stdin.write(np.ascontiguousarray(frame).tobytes())

    def close(self):
        self.p.stdin.close()
        self.p.wait()


# ---------------------------------------------------------------- colour

def to_lab(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)


class LabMatch:
    """Match a layer's LAB mean/std to reference pixels, blended at `strength` (0..1)."""

    def __init__(self, layer_px, ref_px, strength=0.85):
        self.lm, self.ls = layer_px.mean(0), layer_px.std(0) + 1e-3
        self.rm, self.rs = ref_px.mean(0), ref_px.std(0)
        self.k = strength

    def __call__(self, bgr):
        lab = to_lab(bgr)
        g = (lab - self.lm) / self.ls * self.rs + self.rm
        lab = np.clip(lab * (1 - self.k) + g * self.k, 0, 255)
        return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)

    def describe(self):
        return f"layer LAB mean {self.lm.round(1)} -> reference {self.rm.round(1)}"


def feather(mask_u8, grow=0, sigma=2.0):
    """0..255 mask -> float alpha 0..1: dilate (grow > 0) or erode (grow < 0), then Gaussian blur."""
    m = mask_u8
    if grow:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * abs(grow) + 1, 2 * abs(grow) + 1))
        m = cv2.dilate(m, k) if grow > 0 else cv2.erode(m, k)
    a = m.astype(np.float32) / 255.0
    if sigma > 0:
        a = cv2.GaussianBlur(a, (0, 0), sigma)
    return a


# ---------------------------------------------------------------- Unreal rotators
# Unreal: X forward, Y right, Z up, left-handed, centimetres. FRotator(Pitch, Yaw, Roll) in degrees.
# Blender: X right, Y forward, Z up, right-handed, metres. Unreal (x, y, z) = Blender (y, x, z).

def ue_axes(pitch, yaw, roll):
    """FRotationMatrix axes (forward, right, up) in Unreal world coordinates."""
    p, y, r = (math.radians(v) for v in (pitch, yaw, roll))
    sp, cp, sy, cy, sr, cr = math.sin(p), math.cos(p), math.sin(y), math.cos(y), math.sin(r), math.cos(r)
    fwd = np.array([cp * cy, cp * sy, sp])
    right = np.array([sr * sp * cy - cr * sy, sr * sp * sy + cr * cy, -sr * cp])
    up = np.array([-(cr * sp * cy + sr * sy), cy * sr - cr * sp * sy, cr * cp])
    return fwd, right, up


def ue_rotator(fwd, right, up):
    """Inverse of ue_axes (valid for |pitch| < 90)."""
    pitch = math.degrees(math.atan2(fwd[2], math.hypot(fwd[0], fwd[1])))
    yaw = math.degrees(math.atan2(fwd[1], fwd[0]))
    roll = math.degrees(math.atan2(-right[2], up[2]))
    return pitch, yaw, roll


def blender_to_ue_vec(v):
    return np.array([v[1], v[0], v[2]], float)


def unwrap_deg(values):
    """Add/subtract 360 so each step is at most 180 degrees (FicsIt-Cam interpolates without wrapping)."""
    out = [values[0]]
    for v in values[1:]:
        out.append(v + 360.0 * round((out[-1] - v) / 360.0))
    return out


def parse_frames(spec):
    """'1-197:2,198' -> [1, 3, ..., 197, 198]."""
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        step = 1
        if ":" in part:
            part, s = part.split(":")
            step = int(s)
        if "-" in part[1:]:
            a, b = part[0] + part[1:].split("-", 1)[0], part[1:].split("-", 1)[1]
            out += list(range(int(a), int(b) + 1, step))
        else:
            out.append(int(part))
    return sorted(set(out))
