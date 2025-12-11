# Utility Scripts

สคริปต์เสริมสำหรับเตรียมข้อมูลและประมวลผล

## Files

### create_feature_for_ML.py
- **วัตถุประสงค์**: สร้าง feature ข้อมูลจาก bounding box สำหรับ training Random Forest
- **กระบวนการ**:
  1. ใช้ YOLO detect บน dataset ทดสอบ
  2. ดึงค่า bounding box (center_x, center_y, width, height)
  3. บันทึกลงไฟล์ CSV สำหรับ train RF model

- **การใช้งาน**:
  ```ps1
  python utils/create_feature_for_ML.py
  ```

- **Output**: `result_for_ML.csv` มีคอลัมน์ `[image_file, center_x, center_y, width, height]`

## Configuration
แก้ไข path ในสคริปต์ตามต้องการ:
- `model = YOLO('path/to/model.pt')`
- `test_folder = "path/to/test/images"`
- `output_csv = "output_filename.csv"`
