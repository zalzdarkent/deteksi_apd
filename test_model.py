import cv2
from ultralytics import YOLO
import os

def test_inference():
    model_path = 'model/best.pt'
    if not os.path.exists(model_path):
        print(f"Error: {model_path} not found.")
        return

    model = YOLO(model_path)
    cap = cv2.VideoCapture(0)
    ret, frame = cap.read()
    cap.release()

    if not ret:
        print("Error: Could not read from webcam.")
        return

    # Test with different imagesz
    print("Testing with imgsz=640...")
    results = model(frame, conf=0.01, imgsz=640)
    for r in results:
        print(f"Detections (640): {len(r.boxes)}")
        for box in r.boxes:
            print(f" - {model.names[int(box.cls[0])]} ({float(box.conf[0]):.2f})")

    print("\nTesting with imgsz=320...")
    results = model(frame, conf=0.01, imgsz=320)
    for r in results:
        print(f"Detections (320): {len(r.boxes)}")

if __name__ == "__main__":
    test_inference()
