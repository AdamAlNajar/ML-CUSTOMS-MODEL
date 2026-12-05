import os
import shutil
from ultralytics import YOLO

def train_model():
    # Ensure the models directory exists
    os.makedirs("models", exist_ok=True)

    # Load pretrained YOLOv8 Small model (PyTorch backend)
    model = YOLO("yolov8s.pt")

    # Train on your X-ray dataset
    results = model.train(
        data="data/xray.yaml",
        epochs=30,
        imgsz=640,
        batch=16,
        name="customs_xray_v1"
    )

    # Copy the best weights into models/ for easy deployment
    best_weights = "runs/detect/customs_xray_v1/weights/best.pt"
    if os.path.exists(best_weights):
        shutil.copy(best_weights, "models/best.pt")
        print("Training complete! Saved best model to models/best.pt")
    else:
        print("Training finished, check runs/detect/customs_xray_v1/weights/ for weights.")

if __name__ == "__main__":
    train_model()
