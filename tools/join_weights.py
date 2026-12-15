"""Join <name>.weights.part-0, -1, ... into <name>.weights (GitHub caps files at 100 MB).
Re-joins when the parts are newer than the joined file or the sizes differ, so `git pull` of new weights is picked up."""
import re
import sys
from pathlib import Path

d = Path(sys.argv[1] if len(sys.argv) > 1 else "model_bundle/ensemble")
groups = {}
for p in d.glob("*.weights.part-*"):
    base, n = re.match(r"(.+)\.part-(\d+)$", p.name).groups()
    groups.setdefault(base, []).append((int(n), p))
for base, parts in groups.items():
    parts = [p for _, p in sorted(parts)]
    target = d / base
    size = sum(p.stat().st_size for p in parts)
    newest = max(p.stat().st_mtime for p in parts)
    if target.exists() and target.stat().st_size == size and target.stat().st_mtime >= newest:
        continue
    print(f"joining {len(parts)} parts -> {target.name} ({size / 2**20:.0f} MB)")
    with open(target, "wb") as out:
        for p in parts:
            out.write(p.read_bytes())
