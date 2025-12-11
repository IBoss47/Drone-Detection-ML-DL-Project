from ultralytics import YOLO

model = YOLO('best_model.pt')  # load a pretrained model (recommended for training)

results = model("P2_DATA_TRAIN/img_0438.jpg", conf = 0.58)  # predict on an image file

result = results[0]
class_ids = result.boxes.cls.cpu().numpy().astype(int)

class_names = [model.names[c] for c in class_ids]

# show object name
print("Detected objects:")
for name in class_names:
    print("-", name)

result.show()

orig_height, orig_width = result.orig_shape

print(f"Original Image Width: {orig_width} pixels")
print(f"Original Image Height: {orig_height} pixels")
