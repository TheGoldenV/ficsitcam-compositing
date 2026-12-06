#!/usr/bin/env python3
"""Steady a jittery per-frame matte (e.g. from SAM 2) with motion-compensated temporal smoothing.

1. Track the object's own image motion: KLT features inside the (eroded) matte, frame-to-frame
   homography with MAGSAC (good for a rigid object such as a car body).
2. Each output frame = Gaussian-weighted average of the neighbouring frames' mattes, warped onto
   it through the chained homographies. Edges that jitter frame to frame settle; the object's
   real motion is kept. Chains through weakly tracked frames (motion blur) are skipped.
3. Report the edge wobble before/after: each frame vs the average of its warped neighbours.

  matte_smooth.py --frames frames/ --masks sam2/ --out smooth/ [--radius 6 --sigma 3] [--hard]

Output PNGs are soft (0..255); --hard writes a 1 px anti-aliased edge instead.
Writes homographies to OUT/H_obj.npy (frame i -> i+1) for reuse.
"""
import argparse
import os

import cv2
import numpy as np

from common import iter_frames

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--frames", required=True, help="source frames (video or image folder)")
ap.add_argument("--masks", required=True, help="per-frame masks (image folder or video), white = object")
ap.add_argument("--out", required=True)
ap.add_argument("--radius", type=int, default=6, help="neighbours on each side")
ap.add_argument("--sigma", type=float, default=3.0, help="Gaussian weight sigma (frames)")
ap.add_argument("--min-inliers", type=int, default=25, help="weaker frame-to-frame tracks break the chain")
ap.add_argument("--max-rms", type=float, default=1.0, help="homography residual (px) above which a link is weak")
ap.add_argument("--hard", action="store_true")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

masks = [m for m in iter_frames(a.masks, gray=True)]
H_, W_ = masks[0].shape
N = len(masks)
ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))
crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 0.01)

# 1. object motion
Hs = np.tile(np.eye(3), (N, 1, 1))
weak = set()
g0 = None
for i, f in enumerate(iter_frames(a.frames, (W_, H_), gray=True)):
    if i >= N:
        break
    if g0 is not None:
        p0 = cv2.goodFeaturesToTrack(g0, 3000, 0.002, 5, mask=cv2.erode(masks[i - 1], ker), blockSize=7)
        ok_link = False
        if p0 is not None and len(p0) >= 8:
            p1, s1, _ = cv2.calcOpticalFlowPyrLK(g0, f, p0, None, winSize=(25, 25), maxLevel=4, criteria=crit)
            pb, s2, _ = cv2.calcOpticalFlowPyrLK(f, g0, p1, None, winSize=(25, 25), maxLevel=4, criteria=crit)
            A, B = p0.reshape(-1, 2), p1.reshape(-1, 2)
            good = (s1.ravel() == 1) & (s2.ravel() == 1) & (np.linalg.norm(A - pb.reshape(-1, 2), axis=1) < 0.5)
            if good.sum() >= 8:
                Hm, inl = cv2.findHomography(A[good], B[good], cv2.USAC_MAGSAC, 1.0)
                if Hm is not None:
                    inl = inl.ravel() == 1
                    pr = cv2.perspectiveTransform(A[good][inl][None], Hm)[0]
                    rms = float(np.sqrt(((pr - B[good][inl]) ** 2).sum(1).mean()))
                    Hs[i - 1] = Hm
                    ok_link = inl.sum() >= a.min_inliers and rms <= a.max_rms
        if not ok_link:
            weak.add(i - 1)
    g0 = f
np.save(os.path.join(a.out, "H_obj.npy"), Hs)
print(f"{N} frames tracked, weak links: {sorted(weak) or 'none'}")


def T(i, j):
    M = np.eye(3)
    for k in (range(i, j) if j > i else range(i - 1, j - 1, -1)):
        M = (Hs[k] if j > i else np.linalg.inv(Hs[k])) @ M
    return M


def chain_ok(i, j):
    return not any(k in weak for k in range(min(i, j), max(i, j)))


# 2. motion-compensated temporal average
ones = np.full((H_, W_), 255, np.uint8)
out = []
for t in range(N):
    acc = np.zeros((H_, W_), np.float32)
    wsum = np.zeros((H_, W_), np.float32)
    for j in range(max(0, t - a.radius), min(N - 1, t + a.radius) + 1):
        if not chain_ok(j, t):
            continue
        w = np.exp(-0.5 * ((j - t) / a.sigma) ** 2)
        A = T(j, t)
        mw = cv2.warpPerspective(masks[j], A, (W_, H_), flags=cv2.INTER_LINEAR).astype(np.float32) / 255
        vw = cv2.warpPerspective(ones, A, (W_, H_), flags=cv2.INTER_NEAREST).astype(np.float32) / 255
        acc += w * mw * vw
        wsum += w * vw
    P = np.where(wsum > 0, acc / np.maximum(wsum, 1e-6), masks[t] / 255.0)
    if a.hard:
        P = cv2.GaussianBlur((P > 0.5).astype(np.float32), (0, 0), 0.6)
    P8 = np.clip(P * 255 + 0.5, 0, 255).astype(np.uint8)
    out.append(P8)
    cv2.imwrite(os.path.join(a.out, f"{t + 1:04d}.png"), P8)


# 3. QC: edge wobble (pixels that change vs the warped neighbours, per edge pixel)
def wobble(ms):
    r = []
    for t in range(1, N - 1):
        if not (chain_ok(t - 1, t) and chain_ok(t, t + 1)):
            continue
        cur = ms[t] > 127
        q = (cv2.warpPerspective(ms[t - 1], Hs[t - 1], (W_, H_)).astype(np.float32) +
             cv2.warpPerspective(ms[t + 1], np.linalg.inv(Hs[t]), (W_, H_)).astype(np.float32)) / 2 > 127
        edge = cv2.morphologyEx(cur.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
        r.append((cur ^ q).sum() / max(edge.sum() / 2, 1))
    return np.array(r) if r else np.zeros(1)


b, c = wobble(masks), wobble(out)
print(f"edge wobble (px): before mean {b.mean():.2f} max {b.max():.2f} -> after mean {c.mean():.2f} max {c.max():.2f}")
print("wrote", a.out)
