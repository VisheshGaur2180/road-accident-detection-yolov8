import os
import cv2
from tqdm import tqdm
from ultralytics import YOLO
from utils import extract_frames

# Paths
VIDEO_PATH = "../input.mp4"
FRAMES_DIR = "../frames"
RESULTS_DIR = "../results"
SUMMARY_FILE = "../summary.txt"
MODEL_PATH = "../best.pt"  # Path to your custom weights

# Load your custom YOLO model
model = YOLO(MODEL_PATH)
print("Model class names:", model.names)

# Accident-related classes in your model
ACCIDENT_CLASSES = ['accident', 'moderate', 'severe']
CONFIDENCE_THRESHOLD = 0.3  # Adjust if needed

frames = extract_frames(VIDEO_PATH, FRAMES_DIR)
os.makedirs(RESULTS_DIR, exist_ok=True)
summary_lines = []

for frame_path in tqdm(frames, desc="Processing frames"):
    frame = cv2.imread(frame_path)
    results = model(frame)[0]
    detected_accident = False

    # Check for accident-related detections
    if results.boxes is not None:
        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            cls = int(box.cls[0].cpu().numpy())
            label = model.names[cls]
            conf = float(box.conf[0].cpu().numpy())
            print(f"Detected label: {label}, confidence: {conf:.2f}")  # Debug print
            if label in ACCIDENT_CLASSES and conf > CONFIDENCE_THRESHOLD:
                detected_accident = True
                # Draw red box for accident
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
                cv2.putText(frame, f"{label} {conf:.2f}", (int(x1), int(y1)-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
            else:
                # Draw green box for non-accident (if any)
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                cv2.putText(frame, f"{label} {conf:.2f}", (int(x1), int(y1)-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

    result_path = os.path.join(RESULTS_DIR, os.path.basename(frame_path))
    cv2.imwrite(result_path, frame)

    if detected_accident:
        summary_lines.append(f"Accident detected in frame {os.path.basename(frame_path)}")

# Write summary.txt
with open(SUMMARY_FILE, "w") as f:
    for line in summary_lines:
        f.write(line + "\n")

print("Processing complete. Check summary.txt for results.")
