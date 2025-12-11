# Training Scripts

สคริปต์และ notebook สำหรับ training โมเดล

## Files

### train_model.ipynb
- **วัตถุประสงค์**: Jupyter Notebook สำหรับ training YOLO และ Random Forest models
- **ขั้นตอน**:
  1. เตรียม dataset ในโฟลเดอร์ที่กำหนด (ตาม `.gitignore` จะไม่ถูก track)
  2. เปิด notebook และรันทีละเซลล์
  3. บันทึกน้ำหนักที่ได้ลง `model/`

- **การใช้งาน**:
  ```ps1
  jupyter notebook training/train_model.ipynb
  ```

## Dataset Structure (local only)
ควรจัดโครงสร้าง dataset ดังนี้:
```
datasets/
├── images/
│   ├── train/
│   └── val/
└── labels/
    ├── train/
    └── val/
```

หรือใช้โฟลเดอร์:
- `P2_DATA_TRAIN/`
- `P2_DATA_TEST/`

## Output Models
บันทึกลง `model/` (ignored by Git):
- `best_model.pt` - YOLO weights
- `rf_model.joblib` - Random Forest weights
