import cv2
import numpy as np
import winsound
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Webcam not detected!")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    lower_fire = np.array([0, 120, 120])
    upper_fire = np.array([35, 255, 255])

    mask = cv2.inRange(hsv, lower_fire, upper_fire)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    fire_pixels = cv2.countNonZero(mask)
    fire_detected = fire_pixels > 4000

    results = model(frame)
    human_detected = False

    for result in results:
        for box in result.boxes:
            cls = int(box.cls[0])

            if model.names[cls] == "person":
                confidence = float(box.conf[0])
                if confidence > 0.5:
                    human_detected = True
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cv2.rectangle(frame, (x1, y1), (x2, y2),
                                  (0, 255, 0), 2)
                    cv2.putText(frame, "Human Detected",
                                (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.6, (0, 255, 0), 2)

    if fire_detected:
        cv2.putText(frame, "FIRE DETECTED",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 0, 255), 3)

    if fire_detected and human_detected:
        cv2.putText(frame, "ALERT! HUMAN IN FIRE",
                    (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 0, 255), 3)

    cv2.imshow("Human Detection in Fire", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    if fire_detected and human_detected:
     cv2.putText(frame, "ALERT! HUMAN IN FIRE",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 0, 255), 3)
    
    winsound.Beep(1000, 500)  # frequency=1000Hz, duration=500ms

cap.release()
cv2.destroyAllWindows()
