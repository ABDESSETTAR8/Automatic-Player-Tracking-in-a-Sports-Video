import cv2
import math
import pandas as pd
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

# -------------------
# CONFIG
# -------------------
VIDEO_PATH = "input_video.mp4"
OUTPUT_VIDEO_PATH = "output_video.mp4"
CSV_PATH = "player_stats.csv"

# -------------------
# INITIALIZATION
# -------------------
model = YOLO("yolov8n.pt")
tracker = DeepSort(max_age=30)

cap = cv2.VideoCapture(VIDEO_PATH)
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(OUTPUT_VIDEO_PATH, fourcc, fps, (width, height))

positions = []
total_distance = 0
data = []
frame_id = 0

# -------------------
# SELECT PLAYER MANUALLY
# -------------------
ret, first_frame = cap.read()
if not ret:
    print("Error reading video")
    exit()

bbox = cv2.selectROI("Select Player", first_frame, False)
cv2.destroyWindow("Select Player")

x, y, w, h = bbox
selected_center = (x + w/2, y + h/2)

target_track_id = None

# Reset video to beginning
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

# -------------------
# MAIN LOOP
# -------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Detection
    results = model(frame)[0]
    detections = []

    for box in results.boxes:
        cls = int(box.cls[0])
        if cls == 0:  # person class
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            detections.append(([x1, y1, x2 - x1, y2 - y1], conf, "person"))

    # Tracking
    tracks = tracker.update_tracks(detections, frame=frame)

    for track in tracks:
        if not track.is_confirmed():
            continue

        x1, y1, x2, y2 = track.to_ltrb()
        x_center = (x1 + x2) / 2
        y_center = (y1 + y2) / 2

        # First time: find the closest track to manual selection
        if target_track_id is None:
            distance = math.sqrt(
                (x_center - selected_center[0])**2 +
                (y_center - selected_center[1])**2
            )
            if distance < 50:  # threshold
                target_track_id = track.track_id

        # Track selected player
        if track.track_id == target_track_id:

            # Speed calculation
            if positions:
                prev_x, prev_y = positions[-1]
                distance = math.sqrt((x_center - prev_x)**2 +
                                     (y_center - prev_y)**2)
                speed = distance * fps
                total_distance += distance
            else:
                speed = 0

            positions.append((x_center, y_center))
            data.append([frame_id, x_center, y_center, speed, total_distance])

            # Draw bounding box
            cv2.rectangle(frame, (int(x1), int(y1)),
                          (int(x2), int(y2)), (0,255,0), 2)

            # 🔵 Draw GREEN DOT on player center
            cv2.circle(frame,
                       (int(x_center), int(y_center)),
                       6,
                       (0,255,0),
                       -1)

            cv2.putText(frame,
                        f"Speed:{speed:.2f}px/s",
                        (int(x1), int(y1)-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0,255,0),
                        2)

    out.write(frame)
    frame_id += 1

# -------------------
# SAVE RESULTS
# -------------------
df = pd.DataFrame(data,
                  columns=["Frame","X","Y","Speed(px/s)","TotalDistance(px)"])
df.to_csv(CSV_PATH, index=False)

cap.release()
out.release()
cv2.destroyAllWindows()

print("Processing completed.")