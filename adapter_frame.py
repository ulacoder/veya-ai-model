"""Photos and video frames taken through the Veya smartphone adapter -> a square fundus image for the AI.

1. lens_circle(): finds the condensing lens in the phone frame. Returns None for an ordinary fundus photo (black around
   the retina), so such photos are not touched.
2. crop_lens(): keeps only the inside of the lens, black outside, square output (what the models were trained on).
3. deglare(): the LED reflections in the lens (two dots and a bluish haze) stay in place relative to the lens while the
   retina moves. Light adds up, so an "empty" frame (adapter on, dark background, no eye) is subtracted in linear light;
   clipped pixels hold no information and are filled from their neighbours, their share is reported, never hidden.
"""
from __future__ import annotations

import cv2
import numpy as np

GAMMA = 2.2


def lens_circle(rgb: np.ndarray, min_outside: float = 28.0):
    """(cx, cy, r) of the inner lens edge in pixels, or None if this is not an adapter frame."""
    h, w = rgb.shape[:2]
    f = 360 / max(h, w)
    g = cv2.GaussianBlur(cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), None, fx=f, fy=f, interpolation=cv2.INTER_AREA), (0, 0), 1.2)
    sh, sw = g.shape
    c = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1.2, minDist=8, param1=70, param2=24,
                         minRadius=int(0.22 * min(sh, sw)), maxRadius=int(0.55 * min(sh, sw)))
    if c is None:
        return None
    yy, xx = np.mgrid[0:sh, 0:sw]
    best, bs = None, 0.0
    a = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    for cx, cy, r in c[0][:40]:
        for rr in np.arange(r - 6, r + 6.1, 1):                      # the bright rim must begin right outside the circle
            p = [(cx + k * np.cos(a), cy + k * np.sin(a)) for k in (rr - 2, rr + 2)]
            v = [cv2.remap(g, x.astype(np.float32)[None], y.astype(np.float32)[None], cv2.INTER_LINEAR, borderValue=0)[0].astype(float) for x, y in p]
            inside = (p[1][0] > 0) & (p[1][0] < sw - 1) & (p[1][1] > 0) & (p[1][1] < sh - 1)
            if inside.mean() < 0.6:
                continue
            s = float(np.clip(v[1] - v[0], -40, 40)[inside].mean())
            if s > bs:
                best, bs = (cx, cy, rr), s
    if best is None or bs < 10:
        return None
    cx, cy, r = best
    d = np.hypot(xx - cx, yy - cy)
    out = (d > 1.25 * r)
    if out.sum() < 200 or g[out].mean() < min_outside:               # black surroundings = an ordinary fundus photo
        return None
    return float(cx / f), float(cy / f), float((r - 1.0) / f)


def crop_lens(rgb: np.ndarray, circle, size: int = 512) -> np.ndarray:
    cx, cy, r = circle
    s = size / (2 * r)
    im = cv2.warpAffine(rgb, np.float32([[s, 0, size / 2 - s * cx], [0, s, size / 2 - s * cy]]), (size, size),
                        flags=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    yy, xx = np.mgrid[0:size, 0:size]
    m = np.clip((size / 2 - np.hypot(xx - size / 2 + .5, yy - size / 2 + .5)) / 3, 0, 1)[..., None]
    return (im * m).astype(np.uint8)


def align(crop: np.ndarray, empty: np.ndarray, max_shift: int = 40):
    """Shift the empty frame so that its LED dots land on the dots of this frame (sub-pixel jitter of the lens circle)."""
    n = crop.shape[0]
    hp = lambda a: np.clip(a.min(2).astype(np.float32) - cv2.GaussianBlur(a.min(2).astype(np.float32), (0, 0), n / 40), 0, 60)
    c, q = n // 2, n // 7
    t = hp(empty)[c - q:c + q, c - q:c + q]
    w = hp(crop)[c - q - max_shift:c + q + max_shift, c - q - max_shift:c + q + max_shift]
    _, v, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(w, t, cv2.TM_CCOEFF_NORMED))
    dx, dy = x - max_shift, y - max_shift
    return cv2.warpAffine(empty, np.float32([[1, 0, dx], [0, 1, dy]]), (n, n), borderMode=cv2.BORDER_REPLICATE), float(v)


def deglare(crop: np.ndarray, empty: np.ndarray, clip_level: int = 248):
    """Both inputs come from crop_lens(). Returns (clean image, share of the lens area with no data that was filled in,
    match quality of the LED pattern 0..1). The phone changes exposure between frames, so the empty frame is scaled per
    channel; the scale is taken from the pixels where the reflection dominates, so that nothing goes below zero there."""
    lin = lambda a: (a.astype(np.float32) / 255) ** GAMMA
    n = crop.shape[0]
    e, q = align(crop, empty)
    c, r = lin(crop), cv2.GaussianBlur(lin(e), (0, 0), 1.0)
    yy, xx = np.mgrid[0:n, 0:n]
    rad = np.hypot(xx - n / 2, yy - n / 2) / (n / 2)
    lost = ((crop.max(2) >= clip_level) | (e.min(2) >= 150)) & (rad < 0.97)
    lost = cv2.dilate(lost.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    haze = (rad < 0.45) & ~lost & (r[..., 2] > np.percentile(r[..., 2][rad < 0.45], 50))
    ring = (rad > 0.45) & (rad < 0.65) & ~lost
    out = np.empty_like(c)
    for k in range(3):
        a = 1.0
        if ring.sum() > 200 and haze.sum() > 200:                     # otherwise the frame is overexposed: no estimate
            base = np.percentile(c[..., k][ring] - r[..., k][ring], 10)   # the darkest retina around the haze
            a = np.percentile((c[..., k][haze] - max(base, 0)) / np.maximum(r[..., k][haze], 1e-4), 15)
        out[..., k] = c[..., k] - np.clip(a, 0.3, 1.15) * r[..., k]
    out = (np.clip(out, 0, 1) ** (1 / GAMMA) * 255).astype(np.uint8)
    return cv2.inpaint(out, lost.astype(np.uint8), 7, cv2.INPAINT_TELEA), min(1.0, float(lost.sum() / (rad < 0.97).sum())), q


def steady_circles(circles, window: int = 9):
    """Video: median of the neighbours removes the frame-to-frame jitter of the lens circle."""
    a = np.array([c if c else (np.nan,) * 3 for c in circles], float)
    r = np.nanmedian(a[:, 2])
    out = []
    for i in range(len(a)):
        w = a[max(0, i - window // 2):i + window // 2 + 1]
        out.append(None if np.isnan(w[:, 0]).all() else (*np.nanmedian(w[:, :2], 0), r))
    return out
