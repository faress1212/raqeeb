"""Log per-frame max confidence for every video (run once, analyse offline).

Output: events/frame_log.csv with one row per processed frame:
video, frame_idx, src_fps, stride, max_fire, max_smoke
We run at a LOW conf (0.25) so any higher threshold can be simulated later.
"""
import csv
from pathlib import Path

import cv2
from ultralytics import YOLO

PROJECT = Path(r"F:\LECTURES\IT\semester7\IT Project 1\Multi-Site-Surveillance")
MODEL = PROJECT / "models" / "fire_smoke" / "weights" / "best.pt"
VIDEOS = PROJECT / "videos"
OUT = PROJECT / "events" / "frame_log.csv"
MIN_CONF = 0.25
STRIDE = 3
MAX_VIDEOS = None  # None = all videos

if __name__ == "__main__":
    model = YOLO(str(MODEL))
    files = sorted(VIDEOS.glob("*.mp4"))[:MAX_VIDEOS]
    print(f"Found {len(files)} videos in {VIDEOS}")
    assert files, "No videos found, check VIDEOS path"
    OUT.parent.mkdir(parents=True, exist_ok=True)

    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["video", "frame_idx", "src_fps", "stride",
                    "max_fire", "max_smoke"])
        for v in files:
            cap = cv2.VideoCapture(str(v))
            fps = cap.get(cv2.CAP_PROP_FPS) or 0
            cap.release()
            n = 0
            for i, r in enumerate(model.predict(
                    source=str(v), conf=MIN_CONF, device="cpu",
                    vid_stride=STRIDE, stream=True, verbose=False)):
                mf = ms = 0.0
                for c, s in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist()):
                    if int(c) == 0:
                        mf = max(mf, s)
                    else:
                        ms = max(ms, s)
                w.writerow([v.name, i, round(fps, 2), STRIDE,
                            round(mf, 3), round(ms, 3)])
                n += 1
            f.flush()
            print(f"{v.name}: {n} frames")
    print("Saved:", OUT)