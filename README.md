# 🏎️ F1 Car Detection and Tracking

### YOLOv8 · MobileNetV2 · ByteTrack · Computer Vision

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.13-blue?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/YOLOv8-Ultralytics-purple" />
  <img src="https://img.shields.io/badge/TensorFlow-MobileNetV2-orange?logo=tensorflow&logoColor=white" />
  <img src="https://img.shields.io/badge/OpenCV-Computer%20Vision-green?logo=opencv&logoColor=white" />
  <img src="https://img.shields.io/badge/Tracking-ByteTrack-red" />
  <img src="https://img.shields.io/badge/Platform-Google%20Colab-yellow?logo=googlecolab&logoColor=white" />
</p>

## 📌 About the Project

I developed this project to explore how computer vision and deep learning can be applied to Formula 1 racing footage.

The main objective is to detect racing cars, recognize their teams, track their movement across video frames, and eventually calculate unique car counts and team-wise statistics.

Instead of relying on a single model, I experimented with two different deep learning approaches:

- **MobileNetV2:** Image classification for recognizing eight Formula 1 teams.
- **YOLOv8:** Real-time object detection for locating and identifying four team classes.
- **ByteTrack:** Multi-object tracking to maintain object identities across consecutive video frames.

I also experimented with processing actual racing footage to understand how models trained on annotated datasets perform in real-world video conditions.

## 🎯 Project Objectives

- Detect Formula 1 cars in images and videos.
- Identify racing teams using deep learning.
- Draw bounding boxes around detected vehicles.
- Assign tracking IDs to detected cars.
- Maintain object identities across video frames.
- Calculate unique vehicle counts.
- Explore team-wise racing statistics.
- Build a foundation for a future F1 race analytics system.

## 🏗️ System Architecture

The project follows a multi-stage computer vision architecture.

```mermaid
flowchart TD
    A["🏁 F1 Racing Images and Videos"]:::input

    A --> B["Dataset Preparation"]:::process

    B --> C["MobileNetV2 Classification"]:::model1
    B --> D["YOLOv8 Object Detection"]:::model2

    C --> E["8-Team Image Classification"]:::result
    D --> F["4-Class Car Detection"]:::result

    F --> G["ByteTrack Multi-Object Tracking"]:::tracking

    G --> H["Tracking IDs Across Frames"]:::process
    H --> I["Unique Car Counting"]:::output
    H --> J["Team-wise Statistics"]:::output

    E -. "Separate classification experiment" .-> K["Future Model Integration"]:::future

    classDef input fill:#172554,stroke:#60a5fa,color:#fff,stroke-width:2px;
    classDef process fill:#312e81,stroke:#a78bfa,color:#fff;
    classDef model1 fill:#7c2d12,stroke:#fb923c,color:#fff;
    classDef model2 fill:#064e3b,stroke:#34d399,color:#fff;
    classDef result fill:#164e63,stroke:#22d3ee,color:#fff;
    classDef tracking fill:#581c87,stroke:#c084fc,color:#fff;
    classDef output fill:#14532d,stroke:#4ade80,color:#fff;
    classDef future fill:#78350f,stroke:#fbbf24,color:#fff;
```

**Important:** The MobileNetV2 classifier and YOLOv8 detector are currently separate model experiments. Their class mappings are not yet unified.

## 🧠 Technical Approach

### 1. Dataset Collection and Preparation

I used two datasets for different computer vision tasks.

**Dataset A — Formula One Cars Classification**

Source: Kaggle – [Formula One Box Dataset](https://www.kaggle.com/datasets/gazeux330000/formula1-box)

The dataset contains images belonging to eight teams:

| Team | Images |
|---|---:|
| Ferrari | 365 |
| McLaren | 365 |
| Red Bull Racing | 326 |
| Williams | 331 |
| Mercedes | 316 |
| Renault | 310 |
| Racing Point | 273 |
| AlphaTauri | 123 |

The images were checked for corrupted files, converted into consistent RGB JPEG format, and divided into training, validation, and testing sets.

**Dataset B — F1 Car Object Detection**

Source: [Roboflow Universe – Formula One Car Detection](https://universe.roboflow.com/machine-learning-intro/formula-one-car-detection-ekcdu)

Dataset version: 1

Annotation format: YOLOv8

Classes:

- Ferrari
- McLaren
- Mercedes
- Red Bull

Dataset distribution:

| Split | Images |
|---|---:|
| Training | 2,219 |
| Validation | 633 |
| Testing | 317 |
| **Total** | **3,169** |

The Roboflow dataset uses bounding-box annotations in YOLO format.

### 2. MobileNetV2 — Team Classification

For the classification experiment, I implemented a transfer learning approach using MobileNetV2 pretrained on ImageNet.

**Architecture:**

```mermaid
flowchart TD
    A["Input Image<br/>224 × 224 × 3"]:::input
    B["Data Augmentation<br/>Flip, Rotation, Zoom"]:::prep
    C["MobileNetV2<br/>Pretrained ImageNet Weights"]:::model
    D["Global Average Pooling"]:::layer
    E["Dropout — 0.30"]:::layer
    F["Dense Layer — 8 Classes"]:::output
    G["Predicted Team"]:::result

    A --> B --> C --> D --> E --> F --> G

    classDef input fill:#172554,stroke:#60a5fa,color:#fff;
    classDef prep fill:#78350f,stroke:#fbbf24,color:#fff;
    classDef model fill:#064e3b,stroke:#34d399,color:#fff;
    classDef layer fill:#312e81,stroke:#a78bfa,color:#fff;
    classDef output fill:#164e63,stroke:#22d3ee,color:#fff;
    classDef result fill:#14532d,stroke:#4ade80,color:#fff;
```

**Training configuration:**

- Input resolution: 224 × 224
- Backbone: MobileNetV2
- Transfer learning with frozen pretrained backbone
- Optimizer: Adam
- Initial learning rate: 0.001
- Loss function: Sparse Categorical Crossentropy
- Dropout: 0.30
- Batch size: 32
- Maximum epochs: 20
- Early stopping and learning-rate reduction callbacks
- Model checkpointing based on validation accuracy

**Classification results:**

| Metric | Result |
|---|---:|
| Training Accuracy | 79.67% |
| Validation Accuracy | 75.90% |
| Test Accuracy | 74.18% |
| Macro F1-score | 70.59% |
| Weighted F1-score | 73.25% |

The classification experiment helped me understand transfer learning, image augmentation, class imbalance, and multi-class evaluation.

### 3. YOLOv8 — F1 Car Detection

For object detection, I selected the pretrained YOLOv8n model and fine-tuned it using the Roboflow dataset.

YOLO predicts:

- Bounding-box coordinates
- Object confidence scores
- Team class labels

**Training configuration:**

| Parameter | Value |
|---|---|
| Model | YOLOv8n |
| Epochs | 50 |
| Image Size | 640 × 640 |
| Batch Size | 16 |
| Optimizer | Auto |
| Device | NVIDIA Tesla T4 GPU |
| Early Stopping Patience | 10 |
| Dataset Format | YOLOv8 |

**Final test evaluation:**

| Metric | Score |
|---|---:|
| Precision | 95.25% |
| Recall | 93.95% |
| mAP@50 | 96.45% |
| mAP@50–95 | 77.32% |

These metrics were obtained using the held-out test split of the Roboflow dataset.

### 4. ByteTrack — Multi-Object Tracking

Detection alone cannot determine whether a car in the current frame is the same car detected in the previous frame.

To address this, I integrated ByteTrack with the trained YOLOv8 model.

The tracking pipeline:

1. YOLOv8 detects cars in each frame.
2. Bounding boxes and confidence scores are passed to the tracker.
3. ByteTrack associates detections across consecutive frames.
4. Each tracked object receives a tracking ID.
5. Persistent IDs can be used to calculate unique vehicle counts.

```mermaid
flowchart TD
    A["🎥 Video Input"]:::input
    B["Extract Video Frames"]:::process
    C["YOLOv8 Detection"]:::model
    D["Bounding Boxes + Confidence"]:::process
    E["ByteTrack Association"]:::tracking
    F["Assign / Maintain Track IDs"]:::tracking
    G["Annotated Video"]:::output
    H["Unique Vehicle Count"]:::result

    A --> B --> C --> D --> E --> F
    F --> G
    F --> H

    classDef input fill:#172554,stroke:#60a5fa,color:#fff;
    classDef process fill:#312e81,stroke:#a78bfa,color:#fff;
    classDef model fill:#064e3b,stroke:#34d399,color:#fff;
    classDef tracking fill:#581c87,stroke:#c084fc,color:#fff;
    classDef output fill:#164e63,stroke:#22d3ee,color:#fff;
    classDef result fill:#14532d,stroke:#4ade80,color:#fff;
```

**Tracking configuration:**

- Tracker: ByteTrack
- Confidence threshold: 0.35
- IoU threshold: 0.50
- Persistent tracking: Enabled
- Video processing: Frame-by-frame streaming

I tested the tracking pipeline on racing footage, including a Las Vegas Grand Prix video.

One test processed **12,331 video frames** successfully.

## 📊 Model Performance Summary

| Component | Model | Evaluation |
|---|---|---|
| Team Classification | MobileNetV2 | 74.18% test accuracy |
| Car Detection | YOLOv8n | 96.45% mAP@50 |
| Object Tracking | ByteTrack | Successfully processed 12,331 frames |

These are separate evaluations and should not be interpreted as one combined end-to-end accuracy score.

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| TensorFlow / Keras | Image classification |
| MobileNetV2 | Team classification |
| PyTorch | Deep learning framework |
| Ultralytics YOLOv8 | Object detection |
| ByteTrack | Multi-object tracking |
| OpenCV | Video and image processing |
| NumPy | Numerical operations |
| Matplotlib | Visualization and evaluation |
| Scikit-learn | Classification metrics |
| Roboflow | Annotated detection dataset |
| Kaggle | Classification dataset |
| Google Colab | GPU-based development |

## 📁 Repository Structure

```text
F1-Car-Detection-and-Tracking/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── models/
│   ├── best.pt
│   └── best_f1_model.keras
│
├── notebooks/
│   ├── F1_Team_Classification.ipynb
│   └── F1_Car_Detection_and_Tracking.ipynb
│
├── outputs/
│   ├── detection/
│   └── training/
│       ├── results.csv
│       ├── results.png
│       ├── confusion_matrix.png
│       ├── confusion_matrix_normalized.png
│       ├── BoxF1_curve.png
│       ├── BoxP_curve.png
│       ├── BoxR_curve.png
│       └── BoxPR_curve.png
│
└── docs/
```

*The structure represents the intended organization of the project. Notebook filenames and optional files may differ depending on the final repository contents.*

## 🚀 Running the Project

### 1. Clone the repository

```bash
git clone https://github.com/Chaki34/F1-Car-Detection-and-Tracking.git

cd F1-Car-Detection-and-Tracking
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Load the YOLO model

```python
from ultralytics import YOLO

model = YOLO("models/best.pt")
```

### 4. Run image detection

```python
results = model.predict(
    source="path/to/racing_image.jpg",
    conf=0.35,
    save=True
)
```

### 5. Run video tracking

```python
results = model.track(
    source="path/to/racing_video.mp4",
    tracker="bytetrack.yaml",
    conf=0.35,
    iou=0.5,
    persist=True,
    save=True,
    stream=True
)

for result in results:
    pass
```

**Dataset note:** The original datasets are not included in this repository. Download them from their respective sources and configure the dataset paths before training or evaluation. The classification and detection models can be used independently with their corresponding preprocessing and class mappings.

## ⚠️ Current Limitations

I also identified some important limitations during experimentation:

- The MobileNetV2 classifier supports eight teams, while the current YOLO detector supports only four classes.
- The two models have not yet been unified into a single classification and detection pipeline.
- Some real-world racing footage may contain teams that are not represented in the YOLO training dataset.
- Detection and tracking performance can vary with camera angles, occlusion, lighting, motion blur, and video quality.
- Tracking IDs can occasionally change when cars become heavily occluded or leave and re-enter the frame.
- Reliable team-wise unique counting requires associating each track ID with a consistent team prediction.

## 🔮 Future Improvements

My next goals for this project are:

- Integrate the eight-team classifier with the YOLO detection pipeline.
- Expand the detection dataset to cover all Formula 1 teams.
- Implement robust unique car counting using persistent tracking IDs.
- Generate team-wise vehicle statistics.
- Implement lap and movement analysis.
- Add race analytics visualizations and an interactive dashboard.
- Evaluate performance on more diverse, officially sourced racing footage.

## 📚 What I Learned

Working on this project helped me gain practical experience with:

- Transfer learning using MobileNetV2.
- Training custom YOLO object detection models.
- Preparing and validating annotated datasets.
- Evaluating classification and object detection performance.
- Integrating ByteTrack with YOLO.
- Processing long videos using streaming inference.
- Managing deep learning models and outputs in Google Colab.
- Understanding the challenges of applying computer vision models to real-world footage.

## 👨‍💻 Developed By

**Debmalya Chaki**

B.Tech Computer Science and Engineering

I built this project as a practical exploration of computer vision, deep learning, and real-world object tracking. My goal was not just to train a model, but to understand how different components work together to transform racing footage into meaningful visual information.

**Connect with me:**

- GitHub: [@Chaki34](https://github.com/Chaki34)
- LinkedIn: [Debmalya Chaki](https://www.linkedin.com/in/debmalya-chaki-12m2005/)

---

⭐ If you find this project interesting, feel free to explore the repository and share your feedback.

*Built with curiosity, experimentation, and a passion for technology and Formula 1.*
