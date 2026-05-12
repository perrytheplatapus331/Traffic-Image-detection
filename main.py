import cv2
import csv
import os
from collections import deque
from ultralytics import YOLO

# Load YOLO model
model = YOLO("yolov8n.pt")

video_path = "Test 1.mp4"
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: Could not open video.")
    raise SystemExit

# Output video settings
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

# Fallback FPS if video metadata is weird
if fps <= 0:
    fps = 30

out = cv2.VideoWriter(
    "output_tracked.mp4",
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (frame_width, frame_height)
)

# Vehicle classes from COCO
VEHICLE_CLASSES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck"
}

# Stop line coordinates
stop_line = ((250, 660), (1720, 800))

# Store previous anchor positions for each tracked vehicle
track_history = {}
crossed_ids = set()

# Frame counter
frame_count = 0

# Create output folders
os.makedirs("violations/crops", exist_ok=True)
os.makedirs("violations/full_frames", exist_ok=True)
os.makedirs("violations/clips", exist_ok=True)

# CSV log file
csv_path = "violations/violations_log.csv"

# Write CSV header only if file does not already exist
if not os.path.exists(csv_path):
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "track_id",
            "vehicle_class",
            "frame_number",
            "timestamp_seconds",
            "crop_image_path",
            "full_frame_path",
            "clip_video_path"
        ])

# ----- Clip settings -----
PRE_EVENT_SECONDS = 2
POST_EVENT_SECONDS = 2

pre_event_frames = int(PRE_EVENT_SECONDS * fps)
post_event_frames = int(POST_EVENT_SECONDS * fps)

# Buffer for previous annotated frames
pre_event_buffer = deque(maxlen=pre_event_frames)

# Active event recordings
# key = f"{track_id}_{frame_count}"
# value = {
#   "frames": [...],
#   "frames_remaining": int,
#   "clip_path": str
# }
active_events = {}

def get_side_of_line(point, line_start, line_end):
    x, y = point
    x1, y1 = line_start
    x2, y2 = line_end
    return (x - x1) * (y2 - y1) - (y - y1) * (x2 - x1)

def save_event_clip(frames, clip_path, fps, width, height):
    if not frames:
        return

    writer = cv2.VideoWriter(
        clip_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    for f in frames:
        writer.write(f)

    writer.release()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    pending_new_events = []

    # Run tracking
    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        conf=0.48,
        verbose=False
    )

    result = results[0]

    # Draw stop line
    cv2.line(frame, stop_line[0], stop_line[1], (0, 0, 255), 3)
    cv2.putText(
        frame,
        "STOP LINE",
        (stop_line[0][0], stop_line[0][1] - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2
    )

    if result.boxes is not None:
        boxes = result.boxes

        for i in range(len(boxes)):
            cls_id = int(boxes.cls[i].item())
            conf = float(boxes.conf[i].item())

            if cls_id not in VEHICLE_CLASSES:
                continue

            x1, y1, x2, y2 = map(int, boxes.xyxy[i].tolist())

            if boxes.id is None:
                continue

            track_id = int(boxes.id[i].item())

            # Bottom-center anchor point
            anchor_x = (x1 + x2) // 2
            anchor_y = y2
            anchor_point = (anchor_x, anchor_y)

            # Store recent history for this vehicle
            if track_id not in track_history:
                track_history[track_id] = []

            track_history[track_id].append(anchor_point)

            if len(track_history[track_id]) > 2:
                track_history[track_id].pop(0)

            # Check crossing
            if len(track_history[track_id]) == 2:
                prev_point = track_history[track_id][0]
                curr_point = track_history[track_id][1]

                prev_side = get_side_of_line(prev_point, stop_line[0], stop_line[1])
                curr_side = get_side_of_line(curr_point, stop_line[0], stop_line[1])

                # If sign changes, vehicle crossed the line
                if prev_side * curr_side < 0 and track_id not in crossed_ids:
                    crossed_ids.add(track_id)
                    print(f"Vehicle ID {track_id} crossed the stop line!")

                    timestamp = frame_count / fps if fps > 0 else 0

                    # Clamp bounding box coordinates to frame size
                    x1_crop = max(0, x1)
                    y1_crop = max(0, y1)
                    x2_crop = min(frame.shape[1], x2)
                    y2_crop = min(frame.shape[0], y2)

                    vehicle_crop = frame[y1_crop:y2_crop, x1_crop:x2_crop]

                    crop_filename = f"violations/crops/car_{track_id}_frame_{frame_count}.jpg"
                    full_frame_filename = f"violations/full_frames/full_frame_{track_id}_frame_{frame_count}.jpg"
                    clip_filename = f"violations/clips/clip_{track_id}_frame_{frame_count}.mp4"

                    # Save crop only if valid
                    if vehicle_crop.size > 0:
                        cv2.imwrite(crop_filename, vehicle_crop)
                    else:
                        crop_filename = "INVALID_CROP"

                    # Save full frame
                    cv2.imwrite(full_frame_filename, frame)

                    # Log to CSV now
                    with open(csv_path, "a", newline="") as f:
                        writer = csv.writer(f)
                        writer.writerow([
                            track_id,
                            VEHICLE_CLASSES[cls_id],
                            frame_count,
                            round(timestamp, 2),
                            crop_filename,
                            full_frame_filename,
                            clip_filename
                        ])

                    # Queue a new event clip recording
                    event_key = f"{track_id}_{frame_count}"
                    pending_new_events.append({
                        "event_key": event_key,
                        "track_id": track_id,
                        "clip_path": clip_filename
                    })

            # Set box color: green before crossing, red after crossing
            if track_id in crossed_ids:
                box_color = (0, 0, 255)   # Red
            else:
                box_color = (0, 255, 0)   # Green

            # Draw box
            label = f"{VEHICLE_CLASSES[cls_id]} ID:{track_id}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

            # Draw label
            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                box_color,
                2
            )

            # Draw anchor point
            cv2.circle(frame, anchor_point, 5, box_color, -1)

            # Show violation text if crossed
            if track_id in crossed_ids:
                cv2.putText(
                    frame,
                    "LINE CROSSED",
                    (x1, y2 + 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )

    # Make a copy of the fully annotated frame
    annotated_frame = frame.copy()

    # Update already-active events with the current frame
    finished_event_keys = []
    for event_key, event_data in active_events.items():
        event_data["frames"].append(annotated_frame.copy())
        event_data["frames_remaining"] -= 1

        if event_data["frames_remaining"] <= 0:
            save_event_clip(
                event_data["frames"],
                event_data["clip_path"],
                fps,
                frame_width,
                frame_height
            )
            finished_event_keys.append(event_key)

    # Remove finished events
    for event_key in finished_event_keys:
        del active_events[event_key]

    # Start any newly triggered events
    for event in pending_new_events:
        active_events[event["event_key"]] = {
            "track_id": event["track_id"],
            "clip_path": event["clip_path"],
            "frames": list(pre_event_buffer) + [annotated_frame.copy()],
            "frames_remaining": post_event_frames
        }

    # Add current annotated frame to rolling pre-event buffer
    pre_event_buffer.append(annotated_frame.copy())

    cv2.imshow("Vehicle Tracking + Stop Line", frame)
    out.write(frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Save any unfinished event clips at the end
for event_key, event_data in active_events.items():
    save_event_clip(
        event_data["frames"],
        event_data["clip_path"],
        fps,
        frame_width,
        frame_height
    )

cap.release()
out.release()
cv2.destroyAllWindows()