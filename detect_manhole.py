from ultralytics import YOLO
import cv2

# ✅ Load the trained YOLOv8 model (update path if needed)
model = YOLO('drainage_detection/yolov8n_custom32/weights/best.pt')

# ✅ Open webcam (0 = default camera)
# To use a video file instead, comment the line below and uncomment the next one
cap = cv2.VideoCapture(0)
# cap = cv2.VideoCapture("test_video.mp4")

# ✅ Check if the video source is available
if not cap.isOpened():
    print("❌ Error: Could not open video source.")
    exit()

# ✅ Set resolution (optional)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("✅ Starting Manhole Detection... Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("⚠️ No frame captured. Exiting...")
        break

    # ✅ Run YOLO prediction
    results = model(frame, verbose=False)

    # ✅ Draw bounding boxes and labels on the frame
    annotated_frame = results[0].plot()

    # ✅ Display output
    cv2.imshow("🚧 Manhole Detection", annotated_frame)

    # ✅ Exit when 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ✅ Cleanup
cap.release()
cv2.destroyAllWindows()

print("✅ Detection stopped. Resources released.")
