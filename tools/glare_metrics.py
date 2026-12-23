"""Glare / image-quality metrics for photos and videos taken through the Veya adapter.

Measure the adapter before and after each optical fix (lens tilt, black interior, polarizers) and get a table
for the jury. For every video it scores all frames, keeps the 10 sharpest usable ones, and reports:
  sat_center   share of saturated pixels (any channel >= 250) in the central zone (circle, 50% of the lens diameter)
  stray        mean brightness of that zone (on black velvet with no eye = stray light inside the adapter)
  vessel_c     vessel contrast in the green channel: (background - vessel) / background (black-top-hat estimate)
  sharp        sharpness, variance of the Laplacian inside the lens circle
  lens_frac    lens circle diameter / frame width (how much of the frame the fundus fills)
  usable       share of frames that pass a simple quality gate (sat_center < 2%, sharp above threshold, lens found)

Usage:  python tools/glare_metrics.py "До (без изменений).mp4" "Наклон 10°.mp4" ... --out glare_table.md
Accepts .mp4/.mov/.avi/.gif and images (.jpg/.png/.heic needs pillow-heif).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np


def frames(path: Path, max_frames=600):
    ext = path.suffix.lower()
    if ext in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        im = cv2.imread(str(path))
        if im is not None:
            yield im
        return
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, n // max_frames) if n else 1
    i = 0
    while True:
        ok, im = cap.read()
        if not ok:
            break
        if i % step == 0:
            yield im
        i += 1
    cap.release()


def find_lens(im):
    """Circle of the condensing lens: the largest bright-ish round region. Returns (cx, cy, r) or None."""
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(g, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    blur = cv2.GaussianBlur(small, (0, 0), 3)
    h, w = small.shape
    circles = cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT, dp=1.5, minDist=w, param1=60, param2=30,
                               minRadius=int(0.15 * min(h, w)), maxRadius=int(0.55 * min(h, w)))
    if circles is not None:
        cx, cy, r = circles[0][0] * 4
        return float(cx), float(cy), float(r)
    _, th = cv2.threshold(blur, max(15, int(blur.mean())), 255, cv2.THRESH_BINARY)
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    (cx, cy), r = cv2.minEnclosingCircle(max(cnts, key=cv2.contourArea))
    return float(cx * 4), float(cy * 4), float(r * 4)


def score(im, lens):
    h, w = im.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    cx, cy, r = lens
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    inner, center = d < r * 0.95, d < r * 0.5
    sat = (im.max(2) >= 250)
    g = im[..., 1].astype(np.float32)
    lap = cv2.Laplacian(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.CV_32F)
    k = max(5, int(r * 0.06) | 1)
    tophat = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    bg = cv2.GaussianBlur(g, (0, 0), k)
    vess = inner & (tophat > np.percentile(tophat[inner], 95)) & ~sat
    vc = float(np.median(tophat[vess] / np.maximum(bg[vess], 1))) if vess.sum() > 50 else 0.0
    return {"sat_center": float(sat[center].mean()), "stray": float(im[center].mean()),
            "vessel_c": vc, "sharp": float(lap[inner].var()), "lens_frac": float(2 * r / w)}


def analyse(path: Path, top=10):
    rows = []
    for im in frames(path):
        if max(im.shape[:2]) > 1600:
            s = 1600 / max(im.shape[:2])
            im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        lens = find_lens(im)
        if lens is None:
            rows.append(None)
            continue
        rows.append(score(im, lens))
    ok = [r for r in rows if r]
    if not ok:
        return {"file": path.name, "frames": len(rows), "found": 0}
    sharp_thr = np.percentile([r["sharp"] for r in ok], 25)
    usable = [r for r in ok if r["sat_center"] < 0.02 and r["sharp"] >= sharp_thr]
    best = sorted(ok, key=lambda r: (r["sat_center"] < 0.02, r["sharp"]), reverse=True)[:top]
    agg = {k: float(np.median([b[k] for b in best])) for k in best[0]}
    agg.update(file=path.name, frames=len(rows), found=len(ok), usable=len(usable) / len(rows))
    return agg


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    res = [analyse(Path(f)) for f in a.files]
    head = "| файл | кадров | засвет центра, % | паразитный свет | контраст сосудов | резкость | линза/кадр | пригодных кадров, % |"
    lines = [head, "|---|---|---|---|---|---|---|---|"]
    for r in res:
        if not r.get("found"):
            lines.append(f"| {r['file']} | {r['frames']} | линза не найдена | | | | | |")
            continue
        lines.append(f"| {r['file']} | {r['frames']} | {100 * r['sat_center']:.1f} | {r['stray']:.0f} | {r['vessel_c']:.3f} | "
                     f"{r['sharp']:.0f} | {r['lens_frac']:.2f} | {100 * r['usable']:.0f} |")
    text = "\n".join(lines)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
