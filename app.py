import cv2
import subprocess
import yt_dlp
from ultralytics import YOLO
import numpy as np

# Consts
YOUTUBE_URL = "https://www.youtube.com/watch?v=5WN2PJ_Qxjs" # City of Auburn, Alabama, USA
FRAME_WIDTH = 640
FRAME_HEIGHT = 360
MODEL = "yolov8n.pt"

# Stream direct link
def get_stream_url(youtube_url):
    ydl_opts = {"format": "best[height<=480]", "quiet": True}
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(youtube_url, download=False)
        return info["url"]
stream_url = get_stream_url(YOUTUBE_URL)

# Test code (webcam stream)
# cap = cv2.VideoCapture(0)
# cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
# cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

# ffmpeg subprocess
cmd = [
    "ffmpeg",
    "-reconnect", "1",
    "-reconnect_streamed", "1",
    "-reconnect_delay_max", "5",
    "-i", stream_url,
    "-fflags", "nobuffer",
    "-flags", "low_delay",
    "-vf", f"scale={FRAME_WIDTH}:{FRAME_HEIGHT}",
    "-f", "rawvideo",
    "-pix_fmt", "bgr24",
    "-vsync", "0",
    "pipe:1",
]
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=10**8)

# YOLO Model (for traffic identification)
model = YOLO(MODEL)

# Video loop
bytes_per_frame = FRAME_WIDTH * FRAME_HEIGHT * 3

while True:
    # Read raw bytes from ffmpeg
    raw_frame = proc.stdout.read(bytes_per_frame)
    if len(raw_frame) != bytes_per_frame:
        continue

    frame = np.frombuffer(raw_frame, np.uint8).reshape((FRAME_HEIGHT, FRAME_WIDTH, 3))

    if frame is None:
        continue

    # ret, frame = cap.read()
    # if not ret:
    #     continue

    results = model(frame, verbose=False)[0]

    vehicle_classes = ["car", "motorbike", "bus", "truck", "person"]
    counts = {cls: 0 for cls in vehicle_classes}

    for box in results.boxes:
        cls_id = int(box.cls[0])
        label = model.names[cls_id]
        if label in counts:
            counts[label] += 1

    # Annotate frame
    annotated_frame = results.plot()
    y_offset = 30
    for cls, cnt in counts.items():
        cv2.putText(
            annotated_frame,
            f"{cls}: {cnt}",
            (10, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )
        y_offset += 25

    cv2.imshow("Traffic AI", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# cap.release()
proc.terminate()
cv2.destroyAllWindows()
