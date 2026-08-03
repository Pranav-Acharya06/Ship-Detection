# 🚢 Ship Detection using YOLOv11

A computer vision project that detects and classifies different categories of ships from images and videos using the **YOLOv11** object detection framework.

---

## 📖 Overview

This project aims to build a robust deep learning model capable of detecting multiple types of maritime vessels. The complete pipeline includes:

- Dataset collection
- Dataset preprocessing
- Data annotation (if required)
- YOLOv11 model training
- Model evaluation
- Image & video inference
- Model export
- (Optional) Web application deployment

---

## 🎯 Objectives

- Detect multiple ship categories in a single image.
- Train a custom YOLOv11 model on maritime datasets.
- Evaluate detection performance using standard object detection metrics.
- Perform inference on images and videos.
- Build a reusable and well-structured computer vision project.

---

## 🛠️ Tech Stack

| Category | Technology |
|----------|------------|
| Language | Python |
| Deep Learning | YOLOv11 (Ultralytics) |
| Framework | PyTorch |
| Computer Vision | OpenCV |
| Development | Google Colab |
| Dataset Sources | Kaggle, Roboflow |
| Version Control | Git & GitHub |

---

## 📂 Project Structure

```text
Ship-Detection-YOLOv11/

├── configs/
├── datasets/
│   ├── raw/
│   ├── processed/
│   ├── final/
│   └── sample_images/
│
├── docs/
├── experiments/
│
├── models/
│   ├── checkpoints/
│   └── exported/
│
├── notebooks/
│
├── outputs/
│
├── presentation/
├── reports/
├── scripts/
│
├── src/
│   ├── preprocessing/
│   ├── training/
│   ├── inference/
│   ├── evaluation/
│   └── utils/
│
├── tests/
│
├── .gitignore
├── ProjectPlan.md
├── README.md
└── requirements.txt
```

---

## 📊 Planned Ship Categories

The final classes depend on the selected datasets, but may include:

- Aircraft Carrier
- Bulk Carrier
- Cargo Ship
- Container Ship
- Cruise Ship
- Destroyer
- Fishing Boat
- Oil Tanker
- Passenger Ship
- Patrol Boat
- Sailboat
- Submarine
- Tugboat

---

## 🚀 Roadmap

- [x] Environment setup
- [x] Project structure
- [ ] Learn YOLOv11 workflow
- [ ] Collect and evaluate datasets
- [ ] Prepare dataset in YOLO format
- [ ] Train baseline model
- [ ] Improve model performance
- [ ] Evaluate results
- [ ] Run image inference
- [ ] Run video inference
- [ ] Build demonstration application
- [ ] Final documentation

---

## 📈 Evaluation Metrics

The model will be evaluated using:

- Precision
- Recall
- mAP@50
- mAP@50-95
- Confusion Matrix

---

## 📁 Datasets

Datasets will be collected from publicly available sources such as Kaggle and Roboflow.

Large datasets and trained model weights are excluded from this repository through `.gitignore`.

---

## 🚧 Current Status

**Phase 1:** Project setup completed.

Next milestone:

> Learn the YOLOv11 workflow and prepare the dataset for training.

---

## 🤝 Contributing

This repository is currently maintained by the project owner. Contributions may be considered in the future.

---

## 📜 License

This project is intended for learning, research, and educational purposes.