"""Bird's-eye view via homography, with detected objects projected onto the ground plane.

A homography H maps 4 points on the ground plane in the image to a top-down
rectangle:  [u' v' w]^T = H [u v 1]^T,  (x, y) = (u'/w, v'/w).
Point order for --pts: top-left, top-right, bottom-right, bottom-left (a road trapezoid).
Use --pick to click the 4 points yourself.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

DEFAULT_FRACS = [(0.38, 0.40), (0.62, 0.40), (1.00, 0.95), (0.00, 0.95)]  # (x/W, y/H)
COLORS = {"cone": (0, 165, 255), "barrier": (0, 0, 255), "stop_sign": (0, 200, 0)}


def pick_points(img):
    pts = []

    def cb(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((x, y))
            cv2.circle(img, (x, y), 5, (0, 255, 255), -1)

    cv2.namedWindow("click TL, TR, BR, BL")
    cv2.setMouseCallback("click TL, TR, BR, BL", cb)
    while len(pts) < 4:
        cv2.imshow("click TL, TR, BR, BL", img)
        if cv2.waitKey(30) == 27:
            break
    cv2.destroyAllWindows()
    return pts


def bev_homography(src_pts, out_w, out_h, margin=0.2):
    mx = int(out_w * margin)
    dst = np.float32([[mx, 0], [out_w - mx, 0], [out_w - mx, out_h], [mx, out_h]])
    return cv2.getPerspectiveTransform(np.float32(src_pts), dst)


def project(H, pt):
    v = H @ np.array([pt[0], pt[1], 1.0])
    return int(v[0] / v[2]), int(v[1] / v[2])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--weights", default="")
    ap.add_argument("--out", default="results/birdseye")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--pick", action="store_true")
    ap.add_argument("--pts", type=float, nargs=8, help="x1 y1 ... x4 y4 in pixels")
    a = ap.parse_args()

    img = cv2.imread(a.source)
    h, w = img.shape[:2]
    if a.pick:
        src = pick_points(img.copy())
    elif a.pts:
        src = list(zip(a.pts[0::2], a.pts[1::2]))
    else:
        src = [(fx * w, fy * h) for fx, fy in DEFAULT_FRACS]

    out_w, out_h = w, h
    H = bev_homography(src, out_w, out_h)
    bev = cv2.warpPerspective(img, H, (out_w, out_h))

    marked = img.copy()
    cv2.polylines(marked, [np.int32(src)], True, (0, 255, 255), 2)

    if a.weights:
        from ultralytics import YOLO
        model = YOLO(a.weights)
        r = model.predict(img, conf=a.conf, verbose=False)[0]
        for box, c in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist()):
            x1, y1, x2, y2 = box
            foot = ((x1 + x2) / 2, y2)           # contact point with the ground
            name = model.names[int(c)]
            bx, by = project(H, foot)
            col = COLORS[name]
            cv2.circle(marked, (int(foot[0]), int(foot[1])), 5, col, -1)
            if 0 <= bx < out_w and 0 <= by < out_h:
                cv2.circle(bev, (bx, by), 8, col, -1)
                cv2.circle(bev, (bx, by), 8, (255, 255, 255), 1)

    Path(a.out).mkdir(parents=True, exist_ok=True)
    stem = Path(a.source).stem
    side = np.hstack([marked, bev])
    cv2.imwrite(str(Path(a.out) / f"{stem}_birdseye.jpg"), bev)
    cv2.imwrite(str(Path(a.out) / f"{stem}_side_by_side.jpg"), side)
    print("Saved", Path(a.out) / f"{stem}_side_by_side.jpg")
