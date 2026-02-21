import torch
import cv2

# Load YOLOv5 model (custom smoke model)
model = torch.hub.load(
    'ultralytics/yolov5',
    'custom',
    path='models/best.pt',
    force_reload=False
)

# Open webcam
cap = cv2.VideoCapture(0)

print("🚀 Smoke detection started. Press Q to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # YOLO detection
    results = model(frame)

    # Draw bounding boxes
    annotated_frame = results.render()[0]

    cv2.imshow("🔥 Smoke Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
