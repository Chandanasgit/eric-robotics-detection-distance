"""Merge cones/barrier/trafficsigns into data/merged with 3 classes."""
import shutil
from pathlib import Path

RAW, OUT = Path("data/raw"), Path("data/merged")
NAMES = ["cone", "barrier", "stop_sign"]
# dataset -> {old_id: new_id}; everything else is dropped
MAP = {
    "cones": {0: 0, 3: 0, 5: 0},
    "barrier": {0: 1, 1: 1},
    "trafficsigns": {0: 2},
}

if OUT.exists():
    shutil.rmtree(OUT)
stats = {}
for ds, cmap in MAP.items():
    for split in ("train", "valid", "test"):
        lbl_dir = RAW / ds / split / "labels"
        if not lbl_dir.exists():
            continue
        for lf in lbl_dir.glob("*.txt"):
            lines = []
            for line in lf.read_text().splitlines():
                p = line.split()
                if len(p) < 5 or int(p[0]) not in cmap:
                    continue
                v = list(map(float, p[1:]))
                if len(v) > 4:  # polygon -> bbox
                    xs, ys = v[0::2], v[1::2]
                    x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
                    v = [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]
                lines.append(f"{cmap[int(p[0])]} " + " ".join(f"{x:.6f}" for x in v))
            if not lines:
                continue
            img = next((RAW / ds / split / "images").glob(lf.stem + ".*"), None)
            if img is None:
                continue
            (OUT / split / "images").mkdir(parents=True, exist_ok=True)
            (OUT / split / "labels").mkdir(parents=True, exist_ok=True)
            name = f"{ds}_{lf.stem}"
            shutil.copy(img, OUT / split / "images" / (name + img.suffix))
            (OUT / split / "labels" / (name + ".txt")).write_text("\n".join(lines))
            for l in lines:
                key = (split, NAMES[int(l.split()[0])])
                stats[key] = stats.get(key, 0) + 1

(OUT / "data.yaml").write_text(
    f"path: {OUT.resolve().as_posix()}\ntrain: train/images\nval: valid/images\n"
    f"test: test/images\nnc: 3\nnames: {NAMES}\n"
)
for split in ("train", "valid", "test"):
    n = len(list((OUT / split / "images").glob("*"))) if (OUT / split).exists() else 0
    print(split, n, "images", {k[1]: v for k, v in stats.items() if k[0] == split})