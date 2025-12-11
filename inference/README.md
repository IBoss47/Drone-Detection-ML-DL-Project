# Inference Scripts

สคริปต์สำหรับการ detect และแสดงผลลัพธ์

## Files

### detect_image.py
- **วัตถุประสงค์**: ตรวจจับ drone ในภาพนิ่งเดี่ยว
- **การใช้งาน**:
  ```ps1
  python inference/detect_image.py
  ```
- **หมายเหตุ**: แก้ path ของโมเดลและรูปภาพในไฟล์ก่อนรัน

### detect_video.py
- **วัตถุประสงค์**: ตรวจจับ drone ในวิดีโอแบบ realtime พร้อม tracking
- **ฟีเจอร์**: 
  - YOLO tracking พร้อม stable ID
  - ทำนาย lat/long/alt ด้วย Random Forest
  - แสดงเส้น tracking แบบ fade
  - บันทึกภาพแต่ละเฟรมและข้อมูลเป็น CSV
- **การใช้งาน**:
  ```ps1
  python inference/detect_video.py
  ```
- **Output**: 
  - ภาพทุกเฟรมใน `output_frames/`
  - ไฟล์ `frame_data.csv` มีข้อมูล lat/long/alt

### export_result_of_video.py
- **วัตถุประสงค์**: ประมวลผลวิดีโอและ export เป็นไฟล์วิดีโอใหม่พร้อม annotation
- **การใช้งาน**:
  ```ps1
  python inference/export_result_of_video.py
  ```
- **Output**: ไฟล์วิดีโอ `.avi` ที่มีกรอบและข้อมูล detection

## Dependencies
- ultralytics (YOLO)
- opencv-python
- joblib (สำหรับโหลด RF model)
- numpy

## Model Requirements
ต้องมีไฟล์โมเดลใน `model/`:
- `best_model.pt` - น้ำหนัก YOLO
- `rf_model.joblib` - น้ำหนัก Random Forest Regressor
