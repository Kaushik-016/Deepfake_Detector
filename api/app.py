import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

import torch
import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from flask import Flask, request, jsonify
from PIL import Image
from facenet_pytorch import MTCNN
from models.model import DeepfakeDetector
from utils.preprocess import val_transforms

app = Flask(__name__)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load model
model = DeepfakeDetector(freeze_backbone=False)
model.load_state_dict(torch.load('models/best_model.pth', map_location=DEVICE))
model.eval().to(DEVICE)

# Face detector
mtcnn = MTCNN(image_size=224, device=DEVICE)

@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "running"})

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({"error": "No image provided"}), 400

    file = request.files['image']
    img  = Image.open(file.stream).convert('RGB')

    face = mtcnn(img)
    if face is not None:
        tensor = face.unsqueeze(0).to(DEVICE)
    else:
        tensor = val_transforms(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        prob = torch.sigmoid(model(tensor)).item()

    return jsonify({
        "prediction":   "FAKE" if prob > 0.5 else "REAL",
        "confidence":   f"{round(prob * 100, 2)}%",
        "face_detected": face is not None
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)