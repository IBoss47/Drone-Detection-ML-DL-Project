from ultralytics import YOLO
import numpy as np
import glob
import os
import csv

model = YOLO('last_best.pt')

test_folder = "P2_DATA_TEST"

image_paths = glob.glob(os.path.join(test_folder, "*.jpg"))

output_csv = "result_for_ML.csv"

with open(output_csv, mode="w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["image_file", "center_x", "center_y", "width", "height"])

    for img_path in image_paths:

        results = model(img_path, conf=0.4, verbose=False, max_det=2)
        result = results[0]

        boxes_xywh = result.boxes.xywh.cpu().numpy()

        for box in boxes_xywh:
            center_x, center_y, width, height = box
            writer.writerow([
                os.path.basename(img_path),
                int(center_x),
                int(center_y),
                int(width),
                int(height)
            ])

