"""INT8-quantize the backbone/neck only; keep the Detect head (/model.23) in FP32."""
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod,
                                      QuantFormat, QuantType, quantize_static)

FP32, INT8 = "models/best.onnx", "models/best_int8.onnx"
IMGS = sorted(Path("data/merged/valid/images").glob("*"))[:64]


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


model = onnx.load(FP32)
exclude = [n.name for n in model.graph.node if n.name.startswith("/model.23/")]
print("Excluded head nodes:", len(exclude), "of", len(model.graph.node))
assert exclude, "No head nodes found - paste the node names to me"

name = ort.InferenceSession(FP32).get_inputs()[0].name
quantize_static(FP32, INT8, Reader(IMGS, name),
                quant_format=QuantFormat.QDQ,
                activation_type=QuantType.QUInt8,
                weight_type=QuantType.QInt8,
                per_channel=True,
                calibrate_method=CalibrationMethod.MinMax,
                nodes_to_exclude=exclude)
print("Saved", INT8)
