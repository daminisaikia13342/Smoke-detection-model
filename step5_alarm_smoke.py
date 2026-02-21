import cv2
import torch
import time
from playsound import playsound

# ===============================
# LOAD YOLOv5 MODEL
# ===============================
model = torch.hub.load(
    'ultralytics/yolov5',
    'custom',
    path='best.pt',      # make sure best.pt is in same folder
    force_reload=False
)

# ===============================
# SETTINGS
# ===============================
CONF_THRESH = 0.4        # confidence threshold
ALARM_GAP = 5            # seconds between alarm sounds
last_alarm_time = 0

# ===============================
# ALARM FUNCTION
# ===============================
def play_alarm():
    global last_alarm_time
    current_time = time.time()
    if current_time - last_alarm_time > ALARM_GAP:
        playsound("alarm.wav.mp3")   # ✅ correct filename
        last_alarm_time = current_time

# ===============================
# CAMERA START
# ===============================
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # YOLO inference
    results = model(frame)
    detections = results.pandas().xyxy[0]

    smoke_detected = False

    for _, row in detections.iterrows():
        label = row['name']
        confidence = row['confidence']

        if label.lower() in ['smoke', 'fire', 'smoke_fire'] and confidence > CONF_THRESH:
            smoke_detected = True

            x1, y1 = int(row['xmin']), int(row['ymin'])
            x2, y2 = int(row['xmax']), int(row['ymax'])

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(
                frame,
                f"{label.upper()} {confidence:.2f}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

    # ALERT + SOUND
    if smoke_detected:
        cv2.putText(
            frame,
            "SMOKE ALERT!",
            (50, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 0, 255),
            3
        )
        play_alarm()

    cv2.imshow("Smoke Detection Alert System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
