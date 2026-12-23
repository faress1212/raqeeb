"""Fire/Smoke subagent.

Receives frames (one per second from the backend), runs the adopted
v2 YOLOv8s model, confirms detections over time (2 of last 3 frames),
and emits a JSON event for the Master Agent. It does not decide alerts;
it only reports what it saw.
"""
import json
import time
import uuid
from collections import deque
from pathlib import Path

from ultralytics import YOLO

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "fire_smoke" / "v2_dfire_fasdd" / "weights" / "best.pt"
CONF_THRESHOLD = 0.40
IMG_SIZE = 960


class FireSmokeSubagent:
    def __init__(self, site_id="site_1", zone_id="zone_1", camera_id="cam_1"):
        self.model = YOLO(str(MODEL_PATH))
        self.site_id = site_id
        self.zone_id = zone_id
        self.camera_id = camera_id
        self.recent = deque(maxlen=3)  # last 3 frames: detections list per frame
        self.cooldown_until = 0

    def process_frame(self, frame, snapshot_path=None):
        """Run one frame. Returns an event dict or None."""
        result = self.model.predict(frame, imgsz=IMG_SIZE, conf=CONF_THRESHOLD, verbose=False)[0]
        detections = []
        for box in result.boxes:
            detections.append({
                "class": result.names[int(box.cls)],
                "confidence": round(float(box.conf), 3),
                "bbox": [round(float(v), 1) for v in box.xyxy[0]],
            })
        self.recent.append(detections)

        # smarter confirmation: same class seen in 2 of last 3 frames,
        # in roughly the same place (bbox overlap), not random flickers
        def iou(a, b):
            x1, y1 = max(a[0], b[0]), max(a[1], b[1])
            x2, y2 = min(a[2], b[2]), min(a[3], b[3])
            inter = max(0, x2 - x1) * max(0, y2 - y1)
            area = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
            return inter / area if area else 0

        confirmed = False
        frames_with = 0
        if detections:
            best_now = max(detections, key=lambda d: d["confidence"])
            for past in self.recent:
                if any(d["class"] == best_now["class"] and iou(d["bbox"], best_now["bbox"]) > 0.1 for d in past):
                    frames_with += 1
            confirmed = frames_with >= 2
        if not confirmed or not detections:
            return None
        if time.time() < self.cooldown_until:
            return None
        self.cooldown_until = time.time() + 30  # one event per 30s per camera

        best = max(detections, key=lambda d: d["confidence"])
        return {
            "event_id": str(uuid.uuid4()),
            "site_id": self.site_id,
            "zone_id": self.zone_id,
            "camera_id": self.camera_id,
            "subagent": "fire_smoke",
            "event_type": best["class"],
            "confidence": best["confidence"],
            "bbox": best["bbox"],
            "detections": detections,
            "frames_seen": frames_with,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "snapshot_path": snapshot_path,
        }


if __name__ == "__main__":
    # quick smoke test on a sample video if given, else just load the model
    import sys
    agent = FireSmokeSubagent()
    print("model loaded:", MODEL_PATH.name)
    if len(sys.argv) > 1:
        import cv2
        cap = cv2.VideoCapture(sys.argv[1])
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        frame_no = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_no += 1
            if frame_no % int(fps) != 0:
                continue  # one frame per second
            event = agent.process_frame(frame)
            if event:
                print(json.dumps(event, ensure_ascii=False))
        cap.release()
        print("done")
