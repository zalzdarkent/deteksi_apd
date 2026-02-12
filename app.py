import cv2
from ultralytics import YOLO

# ini model sebelumnya yang epoch cuma 5
# model = YOLO('archive/runs/detect/yolov8_cpu_test2/weights/best.pt')

# ini model yang epoch nya 20 tapi pas dipake web cam kgk muncul bounding box label nya
model = YOLO('model/best.pt')

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, conf=0.1)[0] 

    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        cls = int(box.cls[0])
        label = model.names[cls] if hasattr(model, 'names') else str(cls)

        if label.startswith("NO-"):
            color = (0, 0, 255) 
        else:
            color = (0, 255, 0) 

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)        
        label_y = y1 - 10 if "Hardhat" in label else y1 + 20
        cv2.putText(frame, f"{label} {conf:.2f}", (x1, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    cv2.imshow("APD Check", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
