"""Sends 2, 12 and 48 MP photos to a running server. Used in CI with a 512 MB container: python tools/check_memory.py URL"""
import io
import sys
import time

import requests
from PIL import Image, ImageDraw

url = sys.argv[1]
for _ in range(60):
    try:
        if requests.get(f"{url}/health", timeout=5).ok:
            break
    except requests.RequestException:
        pass
    time.sleep(2)

for w, h in ((1600, 1200), (4000, 3000), (8000, 6000), (4000, 3000)):
    im = Image.new("RGB", (w, h))
    d = ImageDraw.Draw(im)
    d.ellipse((w * .15, h * .03, w * .85, h * .97), fill=(170, 80, 40))
    d.ellipse((w * .58, h * .42, w * .66, h * .53), fill=(245, 205, 130))
    b = io.BytesIO()
    im.save(b, "JPEG", quality=92)
    started = time.time()
    r = requests.post(f"{url}/predict", files={"file": ("photo.jpg", b.getvalue(), "image/jpeg")}, timeout=300)
    print(f"{w * h / 1e6:.0f} MP: HTTP {r.status_code}, {time.time() - started:.1f} s", flush=True)
    r.raise_for_status()
