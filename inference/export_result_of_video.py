from ultralytics import YOLO
import cv2
import os
import warnings
import joblib
import numpy as np

warnings.filterwarnings('ignore')
os.environ['OPENCV_FFMPEG_LOGLEVEL'] = '-8'
os.environ['OPENCV_LOG_LEVEL'] = 'OFF'
cv2.setLogLevel(0)

model = YOLO('model/best_model.pt')
rf_model = joblib.load('model/rf_model.joblib')
video_path = "video/P3_VIDEO.mp4"

cap = cv2.VideoCapture(video_path)

track_id_map = {}
next_stable_id = 1

drone_paths = {1: [], 2: []}

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = cv2.VideoWriter(
    'output_detected2.avi', 
    fourcc,
    fps,
    (1920, 1080) 
)

if not out.isOpened():
    print("Error : Can't open video writer")
    exit()


while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (1920, 1080))

    results = model.track(frame, conf=0.01, verbose=False,
                          persist=True, max_det=2)

    annotated_frame = frame.copy()

    if results[0].boxes is not None and results[0].boxes.id is not None:
        boxes_xyxy = results[0].boxes.xyxy.cpu().numpy()
        boxes_xywh = results[0].boxes.xywh.cpu().numpy()
        track_ids = results[0].boxes.id.cpu().numpy().astype(int) 
        confidences = results[0].boxes.conf.cpu().numpy() 

        for idx, (box_xyxy, box_xywh, track_id, conf) in enumerate(zip(boxes_xyxy, boxes_xywh, track_ids, confidences)):
            if track_id not in track_id_map:
                
                used_ids = set(track_id_map.values())
                for candidate_id in [1, 2]:
                    if candidate_id not in used_ids:
                        track_id_map[track_id] = candidate_id
                        break
                else:
                    # If both IDs 1 and 2 are used, assign based on index
                    track_id_map[track_id] = (idx % 2) + 1

            stable_id = track_id_map[track_id]

            # Drone 1 : Blue, Drone 2 : Green
            if stable_id == 1:
                color = (255, 0, 0)  # Blue (BGR)
            else:  # stable_id == 2
                color = (0, 255, 0)  # Green (BGR)
           
            # Output model YOLO, after this process we sent output to RF model
            x1, y1, x2, y2 = map(int, box_xyxy)
            center_x, center_y, width, height = box_xywh

            
            center_point = (int(center_x), int(center_y))
            drone_paths[stable_id].append(center_point)

            # Limit length of path to last 40 points
            if len(drone_paths[stable_id]) > 40:
                drone_paths[stable_id].pop(0)

            # Predict lat, long, alt from bounding box using Random Forest
            features = np.array([[center_x, center_y, width, height]])
            prediction = rf_model.predict(features)[0]
            lat, long, alt = prediction[0], prediction[1], prediction[2]

            # Show output in terminal
            print(
                f"Drone ID: {stable_id} | center_x: {int(center_x)}, center_y: {int(center_y)}, width: {int(width)}, height: {int(height)}")
            print(
                f"  → Predicted: lat={lat:.6f}, long={long:.6f}, alt={alt:.2f}")

            # Draw bounding box
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)

            # Set ID
            label = f"Drone ID: {stable_id}"

            # Draw background for ID text (use same color as bounding box)
            (text_width, text_height), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(annotated_frame, (x1, y1 - text_height - 10),
                          (x1 + text_width, y1), color, -1)

            # Show ID
            cv2.putText(annotated_frame, label, (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

            # Show lat, long, alt on video
            location_text = f"Lat: {lat:.6f}"
            location_text2 = f"Long: {long:.6f}"
            location_text3 = f"Alt: {alt:.2f}m"

            cv2.putText(annotated_frame, location_text, (x1, y1 - 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            cv2.putText(annotated_frame, location_text2, (x1, y1 - 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            cv2.putText(annotated_frame, location_text3, (x1, y1 - 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # Draw tracking paths with fading effect
    for drone_id in [1, 2]:
        if len(drone_paths[drone_id]) > 1:
            base_color = (255, 0, 0) if drone_id == 1 else (
                0, 255, 0) 

            # Draw lines connecting points with fading effect (older points are more transparent)
            num_points = len(drone_paths[drone_id])
            for i in range(1, num_points):
                # Calculate transparency (alpha) where older points are more transparent and newer points are more opaque
                # Use distance from the current point (last position)
                distance_from_current = num_points - i
                alpha = max(0.2, 1.0 - (distance_from_current / num_points))

                # ปรับสีตาม alpha
                if drone_id == 1:
                    line_color = (int(255 * alpha), 0, 0)
                else: 
                    line_color = (0, int(255 * alpha), 0)

                # Draw line from previous point to current point
                cv2.line(annotated_frame,
                         drone_paths[drone_id][i-1],
                         drone_paths[drone_id][i],
                         line_color,
                         2)  # Line thickness

            if drone_paths[drone_id]:
                cv2.circle(annotated_frame,
                           drone_paths[drone_id][-1],
                           5,
                           base_color,
                           -1) 

    # Show output video
    # cv2.imshow('Annotated Video', annotated_frame)
    out.write(annotated_frame)
    # Show progress (optional)
    frame_count = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count % 30 == 0:  # Show every 30 frames
        print(
            f"Progress: {frame_count}/{total_frames} frames ({(frame_count/total_frames)*100:.1f}%)")

    # Press q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("\nEND")
        break

out.release()

