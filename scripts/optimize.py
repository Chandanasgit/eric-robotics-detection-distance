"""Export to ONNX, INT8-quantize, and benchmark CPU FPS / mAP / size."""
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import (CalibrationDataReader, QuantFormat,
                                      QuantType, quantize_static)
from ultralytics import YOLO

PT, FP32, INT8 = "models/best.pt", "models/best.onnx", "models/best_int8.onnx"
DATA = "data/merged/data.yaml"
IMGS = sorted(Path("data/merged/valid/images").glob("*"))
N_BENCH = 50


class Reader(CalibrationDataReader):
    def __init__(self, files, name):
        self.it, self.name = iter(files), name

    def get_next(self):
        f = next(self.it, None)
        if f is None:
            return None
        img = cv2.resize(cv2.imread(str(f)), (640, 640))[:, :, ::-1]
        x = img.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        return {self.name: np.ascontiguousarray(x)}


def bench(path):
    m = YOLO(path, task="detect")
    files = [str(p) for p in IMGS[:N_BENCH]]
    for f in files[:5]:
        m.predict(f, device="cpu", imgsz=640, verbose=False)
    t = time.perf_counter()
    for f in files:
        m.predict(f, device="cpu", imgsz=640, verbose=False)
    fps = len(files) / (time.perf_counter() - t)
    r = m.val(data=DATA, device="cpu", imgsz=640, batch=1, plots=False, verbose=False)
    return fps, r.box.map50, r.box.map, Path(path).stat().st_size / 1e6


if __name__ == "__main__":
    if not Path(FP32).exists():
        YOLO(PT).export(format="onnx", imgsz=640, opset=13, simplify=True)
    if not Path(INT8).exists():
        name = ort.InferenceSession(FP32).get_inputs()[0].name
        quantize_static(FP32, INT8, Reader(IMGS[:100], name),
                        quant_format=QuantFormat.QDQ,
                        activation_type=QuantType.QUInt8,
                        weight_type=QuantType.QInt8)
    rows = []
    for label, p in [("PyTorch FP32", PT), ("ONNX FP32", FP32), ("ONNX INT8", INT8)]:
        fps, m50, m95, mb = bench(p)
        rows.append(f"| {label} | {fps:.1f} | {m50:.3f} | {m95:.3f} | {mb:.1f} |")
        print(rows[-1])
    table = ("| Model | CPU FPS | mAP50 | mAP50-95 | Size MB |\n|---|---|---|---|---|\n"
             + "\n".join(rows))
    Path("results").mkdir(exist_ok=True)
    Path("results/optimization_cpu.md").write_text(table)
    print("\n" + table)