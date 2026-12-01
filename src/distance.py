"""Pinhole-camera distance estimation + annotation for YOLO detections.

distance = f_px * real_height_m / box_height_px
f_px = (image_width / 2) / tan(HFOV / 2)   or   focal_mm * image_width / sensor_width_mm
"""
import argparse
import math
from pathlib import Path

import cv2
from ultralytics import YOLO

REAL_HEIGHT_M = {"cone": 0.70, "barrier": 0.80, "stop_sign": 0.75}
DISPLAY = {"cone": "Cone", "barrier": "Barrier", "stop_sign": "Stop Sign"}
COLORS = {"cone": (0, 165, 255), "barrier": (0, 0, 255), "stop_sign": (0, 200, 0)}


def focal_px(img_w, hfov_deg=70.0, focal_mm=None, sensor_w_mm=None):
    if focal_mm and sensor_w_mm:
        return focal_mm * img_w / sensor_w_mm
    return (img_w / 2) / math.tan(math.radians(hfov_deg) / 2)


def estimate_distance(cls_name, box_h_px, f_px):
    return f_px * REAL_HEIGHT_M[cls_name] / max(box_h_px, 1.0)


def annotate(img, result, names, hfov=70.0, focal_mm=None, sensor_w_mm=None):
    h, w = img.shape[:2]
    f = focal_px(w, hfov, focal_mm, sensor_w_mm)
    out = []
    for box, c, conf in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(),
                            result.boxes.conf.tolist()):
        x1, y1, x2, y2 = map(int, box)
        name = names[int(c)]
        d = estimate_distance(name, y2 - y1, f)
        text = f"{DISPLAY[name]}, {d:.1f}m"
        col = COLORS[name]
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(img, (x1, max(y1 - th - 8, 0)), (x1 + tw + 4, max(y1, th + 8)), col, -1)
        cv2.putText(img, text, (x1 + 2, max(y1 - 4, th + 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        out.append((name, d, conf))
    return img, out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="models/best.pt")
    ap.add_argument("--source", required=True, help="image or folder")
    ap.add_argument("--out", default="results/distance")
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--hfov", type=float, default=70.0)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    model = YOLO(a.weights)
    src = Path(a.source)
    files = [src] if src.is_file() else sorted(
        p for p in src.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if a.limit:
        files = files[:a.limit]
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for p in files:
        img = cv2.imread(str(p))
        res = model.predict(img, conf=a.conf, verbose=False)[0]
        img, dets = annotate(img, res, model.names, a.hfov)
        cv2.imwrite(str(Path(a.out) / p.name), img)
        print(p.name, [(n, round(d, 2)) for n, d, _ in dets])