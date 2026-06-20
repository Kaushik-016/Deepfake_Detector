# 🎭 Deepfake Detection System

A deep learning system to detect AI-generated fake faces using EfficientNet-B4 and a mini DCGAN.

## 🧠 Architecture

Input Image → Face Detection (MTCNN) → EfficientNet-B4 → Real / Fake

## 🗂️ Project Structure

```text
deepfake-detector/
├── data/                     # Dataset (not tracked)
├── models/
│   ├── model.py              # EfficientNet-B4 classifier
│   ├── train.py              # Training pipeline
│   └── gan.py                # Mini DCGAN architecture
├── utils/
│   ├── preprocess.py         # Image transforms
│   └── dataset.py            # Custom PyTorch Dataset
├── api/
│   └── app.py                # Flask REST API
└── README.md
```

## ⚙️ Setup

```bash
python -m venv venv
venv\Scripts\activate
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install facenet-pytorch --no-deps
pip install opencv-python scikit-learn matplotlib flask pillow tqdm requests
```

## 🏋️ Training

```bash
python models/train.py
```

## 🌐 API Usage

```bash
python api/app.py
```

```bash
curl -X POST -F "image=@face.jpg" http://localhost:5000/predict
```

Response:
```json
{
  "prediction": "FAKE",
  "confidence": "94.3%",
  "face_detected": true
}
```

## 🧱 Tech Stack

- PyTorch + EfficientNet-B4 (Transfer Learning)
- DCGAN (Generative Adversarial Network)
- MTCNN (Face Detection)
- Flask REST API
- Dataset: 140k Real and Fake Faces (Kaggle)

## 📊 Target Metrics

| Metric | Target |
|--------|--------|
| Accuracy | ≥ 92% |
| AUC-ROC | ≥ 0.95 |
