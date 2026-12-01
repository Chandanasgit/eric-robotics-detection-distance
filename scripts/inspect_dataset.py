"""Count labels per class and save sample images with boxes drawn."""
import random
from collections import Counter
from pathlib import Path

import cv2
import yaml

ROOT = Path("data/raw")
OUT = Path("results/inspect")
OUT.mkdir(parents=True, exist_ok=True)
random.seed(0)


def parse_box(parts, w, h):
    """Return (class_id, x1, y1, x2, y2) in pixels. Handles box and polygon labels."""
    cid = int(parts[0])
    vals = list(map(float, parts[1:]))
    if len(vals) == 4:
        cx, cy, bw, bh = vals
        x1, y1, x2, y2 = cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2
    else:  # polygon: use its bounding box
        xs, ys = vals[0::2], vals[1::2]
        x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
    return cid, int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h)


for ds in sorted(p for p in ROOT.iterdir() if p.is_dir()):
    names = yaml.safe_load(open(ds / "data.yaml"))["names"]
    counts, examples, polygons = Counter(), {}, 0
    for split in ("train", "valid", "test"):
        lbl_dir = ds / split / "labels"
        if not lbl_dir.exists():
            continue
        for lf in lbl_dir.glob("*.txt"):
            seen = set()
            for line in lf.read_text().splitlines():
                parts = line.split()
                if len(parts) < 5:
                    continue
                if len(parts) > 5:
                    polygons += 1
                cid = int(parts[0])
                counts[cid] += 1
                seen.add(cid)
            for cid in seen:
                examples.setdefault(cid, []).append((split, lf.stem))

    print(f"\n=== {ds.name} ===")
    if polygons:
        print(f"  NOTE: {polygons} polygon labels (segmentation format)")
    for cid, name in enumerate(names):
        print(f"  id {cid} '{name}': {counts.get(cid, 0)} boxes, "
              f"{len(examples.get(cid, []))} images")

    # save 3 sample images per class id that has labels
    for cid, items in examples.items():
        for k, (split, stem) in enumerate(random.sample(items, min(3, len(items)))):
            img_path = next((ds / split / "images").glob(stem + ".*"), None)
            if img_path is None:
                continue
            img = cv2.imread(str(img_path))
            h, w = img.shape[:2]
            for line in (ds / split / "labels" / f"{stem}.txt").read_text().splitlines():
                parts = line.split()
                if len(parts) < 5:
                    continue
                c, x1, y1, x2, y2 = parse_box(parts, w, h)
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(img, f"{c}:{names[c]}", (x1, max(y1 - 5, 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.imwrite(str(OUT / f"{ds.name}_id{cid}_{k}.jpg"), img)