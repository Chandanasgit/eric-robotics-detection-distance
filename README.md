# Object Detection + Distance Estimation for Robotics Navigation

**Author:** Napa Chandana

Detects **cones, barriers and stop signs**, estimates each object's distance from the camera using pinhole geometry, and benchmarks edge-friendly optimizations (ONNX, INT8).

## Pipeline

1. **Data** (`scripts/inspect_dataset.py`, `scripts/merge_datasets.py`): three Roboflow Universe datasets (CC BY 4.0) merged into one 3-class YOLO dataset (cone, barrier, stop_sign). Extra classes (car, person, etc.) were dropped and duplicate cone class names merged. Train 1515 / valid 320 / test 103 images.
2. **Detection** (`scripts/train_colab.py`): transfer learning, YOLO11n (COCO-pretrained) fine-tuned for 50 epochs at 640px on a Colab T4.
3. **Distance** (`src/distance.py`): pinhole model `distance = f_px * H_real / h_px`, with `f_px = (W/2) / tan(HFOV/2)` and HFOV = 70 deg by default. Assumed real heights: cone 0.70 m, barrier 0.80 m, stop sign 0.75 m. Boxes are annotated like `Cone, 1.5m`.
4. **Optimization** (`scripts/optimize.py`, `scripts/quantize_int8.py`): ONNX export and static INT8 quantization of the backbone/neck. The detection head is kept in FP32, because quantizing it dropped mAP to 0.

## Detection results (validation set, 320 images)

| Class | mAP50 | mAP50-95 |
|---|---|---|
| cone | 0.961 | 0.762 |
| barrier | 0.856 | 0.626 |
| stop_sign | 0.999 | 0.945 |
| **all** | **0.939** | **0.777** |

![training](results/results.png)

![confusion](results/confusion_matrix.png)

## Distance estimation demo

![demo](results/distance/test_road.jpg)

Nearby barriers read about 1.8-1.9 m; the cones read farther (5.8 m and 8.8 m), increasing with distance as expected.

## Edge optimization: before vs after (CPU, batch 1, 640px)

| Model | CPU FPS | mAP50 | mAP50-95 | Size MB |
|---|---|---|---|---|
| PyTorch FP32 | 18.1 | 0.940 | 0.779 | 5.5 |
| ONNX FP32 | 20.8 | 0.932 | 0.771 | 10.7 |
| ONNX INT8 | 25.3 | 0.931 | 0.764 | 4.5 |

INT8 gives about 22% faster CPU inference than ONNX FP32 and a 58% smaller file, for under 0.01 mAP50 loss. Naively quantizing the whole graph (including the Detect head) gave mAP = 0.000.

## GPU vs CPU (Colab T4, 100 images, includes pre/post-processing)

| Model | FPS |
|---|---|
| PyTorch FP32 (T4 GPU) | 63.9 |
| PyTorch FP16 (T4 GPU) | 61.0 |
| PyTorch FP32 (Colab CPU) | 8.0 |

FP16 gave no gain here: with a nano model the pipeline is limited by image loading and pre/post-processing, not the network.

## Limitations

- Distances use fixed real-world object heights and an assumed 70 deg HFOV (no camera calibration), so absolute values are approximate.
- Many barrier images are product-style close-ups; the datasets are small, and the test split has no stop signs, so metrics are on the validation set.
- The same validation images were used for INT8 calibration (64 images) and for evaluation.
## Extra credit

### Epipolar geometry: disparity-depth relation
Derivation in [docs/epipolar_geometry.md](docs/epipolar_geometry.md): for a rectified stereo pair, `Z = f*B/d`, and the depth error grows as `Z^2/(f*B)` per pixel of disparity error. `scripts/epipolar_depth.py` verifies it numerically.

![disparity-depth](results/disparity_depth.png)

### Homography: bird's-eye view
Note: a homography is only valid for points on the ground plane, so objects above the ground (barrier bodies) appear stretched; only the ground-contact points (dots) are geometrically meaningful. The distant cones fall outside the warped region for this 4-point choice.
`src/birdseye.py` warps the road plane to a top-down view with a homography computed from 4 ground-plane points, and projects each detection's bottom-centre (its ground contact point) onto the bird's-eye view.

![birdseye](results/birdseye/test_road_side_by_side.jpg)

Optical flow was not attempted.
## Run

```
pip install -r requirements.txt
python src/distance.py --weights models/best.pt --source test_road.jpg
python scripts/quantize_int8.py
python scripts/optimize.py
```

`quantize_int8.py` and `optimize.py` need the merged dataset in `data/merged/`, which is not in the repo. Rebuild it with `scripts/merge_datasets.py` after downloading the three Roboflow datasets into `data/raw/`.

## Contact

- Name: Napa Chandana
- Phone: 7075669601
- Email: napachandana23@gmail.com
