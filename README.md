# 🦺 Construction Site Safety Detection using YOLOv8

## 📌 Project Overview

This project demonstrates a complete **end-to-end Machine Learning workflow** for **construction site safety monitoring** using **computer vision**.

A **YOLOv8 object detection model** is fine-tuned on a construction safety dataset to detect multiple safety-related objects such as **hardhats, workers, vehicles, and machinery**. The system can be used to automate safety compliance monitoring at construction sites.

This project was developed as part of an **AI / Machine Learning Engineering Intern assignment**.

---

## 🎯 Problem Statement

Manual monitoring of construction site safety is:
- Time-consuming  
- Prone to human error  
- Difficult to scale  

The goal of this project is to use **deep learning–based object detection** to automatically identify construction safety objects from images and help improve workplace safety.

---

## 🧠 Key Concepts Used

- Computer Vision  
- Object Detection  
- Deep Learning  
- Convolutional Neural Networks (CNNs)  
- Supervised Learning  
- Transfer Learning  
- Fine-Tuning Pretrained Models  
- Data Preprocessing  
- Model Evaluation (Precision, Recall, mAP)  
- Inference on Unseen Data  
- End-to-End Machine Learning Pipeline  

---

## 📂 Dataset

- **Source:** Construction Site Safety Dataset (Roboflow)
- **Task:** Object Detection
- **Annotations:** Bounding boxes in YOLO format
- **Number of Classes:** 25
- **Data Split:** Train / Validation / Test
- **License:** CC BY 4.0

The dataset was exported with preprocessing steps such as:
- Auto-orientation of images
- Annotation formatting
- Dataset splitting

---

## ⚙️ Model Used

- **Model:** YOLOv8s (YOLOv8 Small)
- **Framework:** Ultralytics YOLOv8
- **Pretraining:** COCO Dataset
- **Training Type:** Supervised Learning with Transfer Learning

YOLOv8s was chosen because it offers a good balance between accuracy and speed, making it suitable for real-world applications.

---

## 📁 Project Structure

```
CONSTRUCTION_SITE_SAFETY/
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
├── test/
│   ├── images/
│   └── labels/
├── runs/
├── app.py
├── infer.py
├── data.yaml
├── yolov8s.pt
├── README.dataset.txt
├── README.roboflow.txt
└── README.md
```

---

## 🔄 Machine Learning Workflow

1. Problem definition  
2. Dataset selection  
3. Data preprocessing  
4. Model selection  
5. Model training  
6. Model evaluation  
7. Inference on unseen data  
8. Real-world application  

---

## 🧪 Data Preprocessing

Data preprocessing includes:
- Organizing images and labels into train, validation, and test splits
- Ensuring YOLO annotation format consistency
- Verifying image–label alignment

Image resizing, normalization, and augmentation are handled internally by YOLOv8 during training.

---

## 🚀 Training the Model

```python
from ultralytics import YOLO

model = YOLO("yolov8s.pt")
model.train(
    data="data.yaml",
    epochs=5,
    imgsz=640,
    batch=8,
    device="cpu"
)
```

The training process fine-tunes the pretrained **YOLOv8** model on the construction safety dataset using supervised learning and transfer learning.

---

## 📊 Model Evaluation

The model is evaluated using standard object detection metrics:

- **Precision** – Measures how many predicted detections are correct  
- **Recall** – Measures how many actual objects are detected  
- **mAP (mean Average Precision)** – Overall detection performance metric  

Training results, logs, and performance graphs are automatically saved in:
```
runs/detect/train/
```

---

## 🔍 Inference (Prediction)

```python
from ultralytics import YOLO

model = YOLO("runs/detect/train/weights/best.pt")
model.predict(
    source="test/images",
    conf=0.25,
    save=True
)
```

Predicted images with bounding boxes are saved in:
```
runs/detect/predict/
```

---

## 🌍 Real-World Applications

- Automated construction site safety monitoring
- Helmet and PPE compliance detection
- CCTV-based safety alert systems
- Industrial safety audits
- Accident prevention and risk reduction
- Construction progress and compliance monitoring

---

## ⚖️ Ethical Considerations

- The project focuses on safety equipment detection, not identity recognition
- Designed for responsible and ethical use in workplace safety
- Can be deployed with proper governance and privacy safeguards

---

## ✅ Conclusion

This project showcases a complete real-world machine learning pipeline using deep learning and computer vision. By fine-tuning a pretrained YOLOv8 model, the system effectively detects construction safety objects and demonstrates how AI can be applied to improve industrial safety.

---

## 🔮 Future Improvements

- Training with larger datasets
- Real-time video-based detection
- Deployment on edge devices
- Integration with safety alert systems