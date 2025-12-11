from ultralytics import YOLO
import cv2
import os
import warnings
import joblib
import numpy as np

# 🔹 ปิด warning ทั้งหมด
warnings.filterwarnings('ignore')
os.environ['OPENCV_FFMPEG_LOGLEVEL'] = '-8'
os.environ['OPENCV_LOG_LEVEL'] = 'OFF'
cv2.setLogLevel(0)

model = YOLO('best_model.pt')

rf_model = joblib.load('rf_model.joblib')

video_path = "video/P3_VIDEO.mp4"

if not os.path.exists(video_path):
    print(f"ไม่พบไฟล์วิดีโอ: {video_path}")
    print(f"กำลังอยู่ที่: {os.getcwd()}")
    print("\nกรุณาตรวจสอบ path ของไฟล์วิดีโอ")
    exit()

print(f"✅ พบไฟล์วิดีโอ: {video_path}")

cap = cv2.VideoCapture(video_path)

# ตรวจสอบว่าเปิดวิดีโอต้นฉบับได้
if not cap.isOpened():
    print(f"ไม่สามารถเปิดไฟล์วิดีโอได้: {video_path}")
    exit()

# 🔹 สร้าง dictionary สำหรับแมป tracking ID เป็น stable ID (1, 2)
track_id_map = {}
next_stable_id = 1

# 🔹 สร้าง dictionary สำหรับเก็บประวัติตำแหน่งของแต่ละ qq
drone_paths = {1: [], 2: []}  # เก็บจุดกึ่งกลางของ drone แต่ละลำ

# ดึงข้อมูล FPS และขนาดวิดีโอต้นฉบับ
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))


print("เริ่มประมวลผลวิดีโอ...")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (1920, 1080))

    # 🔹 รัน tracking เพื่อได้ ID ของแต่ละ drone
    results = model.track(frame, conf=0.01, verbose=False,
                          persist=True, max_det=2)

    # 🔹 วาดกรอบและ ID ด้วยตัวเอง
    annotated_frame = frame.copy()

    if results[0].boxes is not None and results[0].boxes.id is not None:
        boxes_xyxy = results[0].boxes.xyxy.cpu().numpy()  # [x1, y1, x2, y2]
        # [center_x, center_y, width, height]
        boxes_xywh = results[0].boxes.xywh.cpu().numpy()
        track_ids = results[0].boxes.id.cpu(
        ).numpy().astype(int)  # tracking IDs
        confidences = results[0].boxes.conf.cpu().numpy()  # confidence scores

        for idx, (box_xyxy, box_xywh, track_id, conf) in enumerate(zip(boxes_xyxy, boxes_xywh, track_ids, confidences)):
            # 🔹 แมป tracking ID เป็น stable ID (1 หรือ 2)
            # ถ้าเจอ tracking ID ใหม่ ให้หา stable ID ที่ว่าง
            if track_id not in track_id_map:
                # หา ID ที่ยังไม่ถูกใช้งาน (1 หรือ 2)
                used_ids = set(track_id_map.values())
                for candidate_id in [1, 2]:
                    if candidate_id not in used_ids:
                        track_id_map[track_id] = candidate_id
                        break
                else:
                    # ถ้าทั้ง ID 1 และ 2 ถูกใช้แล้ว ให้ใช้ตามลำดับ (เผื่อ tracking เก่าหาย)
                    track_id_map[track_id] = (idx % 2) + 1

            stable_id = track_id_map[track_id]

            # 🔹 กำหนดสีสำหรับแต่ละ drone: Drone 1 = สีน้ำเงิน, Drone 2 = สีเขียว
            if stable_id == 1:
                color = (255, 0, 0)  # สีน้ำเงิน (BGR)
            else:  # stable_id == 2
                color = (0, 255, 0)  # สีเขียว (BGR)

            # แยกข้อมูล bounding box
            x1, y1, x2, y2 = map(int, box_xyxy)
            center_x, center_y, width, height = box_xywh

            # 🔹 เก็บตำแหน่งกึ่งกลางของ drone สำหรับวาดเส้น tracking
            center_point = (int(center_x), int(center_y))
            drone_paths[stable_id].append(center_point)

            # จำกัดจำนวนจุดที่เก็บไว้ (เก็บแค่ 40 จุดล่าสุด เพื่อให้เส้นสั้นลง 20%)
            if len(drone_paths[stable_id]) > 40:
                drone_paths[stable_id].pop(0)

            # 🔹 ทำนาย lat, long, alt จาก bounding box ด้วย Random Forest
            features = np.array([[center_x, center_y, width, height]])
            prediction = rf_model.predict(features)[0]
            lat, long, alt = prediction[0], prediction[1], prediction[2]

            # 🔹 แสดงข้อมูล bounding box และ prediction ใน terminal
            print(
                f"Drone ID: {stable_id} | center_x: {int(center_x)}, center_y: {int(center_y)}, width: {int(width)}, height: {int(height)}")
            print(
                f"  → Predicted: lat={lat:.6f}, long={long:.6f}, alt={alt:.2f}")

            # วาดกรอบตามสีของ drone
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)

            # แสดง ID ของ drone แบบคงที่ (1 หรือ 2)
            label = f"Drone ID: {stable_id}"

            # วาดพื้นหลังสำหรับข้อความ ID (ใช้สีเดียวกับกรอบ)
            (text_width, text_height), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(annotated_frame, (x1, y1 - text_height - 10),
                          (x1 + text_width, y1), color, -1)

            # แสดงข้อความ ID
            cv2.putText(annotated_frame, label, (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

            # 🔹 แสดงข้อมูล lat, long, alt บนวิดีโอ (มุมบนซ้ายของกรอบ)
            location_text = f"Lat: {lat:.6f}"
            location_text2 = f"Long: {long:.6f}"
            location_text3 = f"Alt: {alt:.2f}m"

            # วาดข้อความ lat, long, alt ที่มุมบนซ้ายของกรอบ (ใช้สีเดียวกับกรอบ)
            cv2.putText(annotated_frame, location_text, (x1, y1 - 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            cv2.putText(annotated_frame, location_text2, (x1, y1 - 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            cv2.putText(annotated_frame, location_text3, (x1, y1 - 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # 🔹 วาดเส้น tracking สำหรับแต่ละ drone
    for drone_id in [1, 2]:
        if len(drone_paths[drone_id]) > 1:
            # กำหนดสีเส้น tracking ตาม drone ID
            base_color = (255, 0, 0) if drone_id == 1 else (
                0, 255, 0)  # น้ำเงินหรือเขียว

            # วาดเส้นเชื่อมจุดต่างๆ พร้อมไล่ระดับความเข้ม (ยิ่งไกลยิ่งจาง)
            num_points = len(drone_paths[drone_id])
            for i in range(1, num_points):
                # คำนวณความโปร่งใส (alpha) โดยจุดเก่าจะจาง จุดใหม่จะเข้ม
                # ใช้ระยะห่างจากจุดปัจจุบัน (ตำแหน่งสุดท้าย)
                distance_from_current = num_points - i
                alpha = max(0.2, 1.0 - (distance_from_current / num_points))

                # ปรับสีตาม alpha
                if drone_id == 1:  # สีน้ำเงิน
                    line_color = (int(255 * alpha), 0, 0)
                else:  # สีเขียว
                    line_color = (0, int(255 * alpha), 0)

                # วาดเส้นจากจุดก่อนหน้าไปยังจุดปัจจุบัน
                cv2.line(annotated_frame,
                         drone_paths[drone_id][i-1],
                         drone_paths[drone_id][i],
                         line_color,
                         2)  # ความหนาของเส้น

            # วาดจุดเล็กๆ ที่ตำแหน่งปัจจุบัน (สีเข้มเต็มที่)
            if drone_paths[drone_id]:
                cv2.circle(annotated_frame,
                           drone_paths[drone_id][-1],
                           5,
                           base_color,
                           -1)  # วงกลมทึบ

    # 🔹 แสดงผลหน้าจอ
    cv2.imshow('Annotated Video', annotated_frame)

    # แสดง progress (optional)
    frame_count = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count % 30 == 0:  # แสดงทุก 30 frames
        print(
            f"Progress: {frame_count}/{total_frames} frames ({(frame_count/total_frames)*100:.1f}%)")

    # 🔹 กด q เพื่อออก (IMPORTANT: ต้องมี waitKey เพื่อให้หน้าต่างตอบสนอง)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("\n⏹️  ผู้ใช้กดหยุด")
        break

print("\n🔹 กำลังปิดไฟล์วิดีโอ...")
cap.release()
cv2.destroyAllWindows()

