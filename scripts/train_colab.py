"""Fine-tune YOLO11n (COCO-pretrained) on the merged cone/barrier/stop_sign set. Run in Colab (T4)."""
from ultralytics import YOLO

model = YOLO("yolo11n.pt")
model.train(data="/content/merged/data.yaml", epochs=50, imgsz=640, batch=16,
            project="/content/runs", name="baseline")