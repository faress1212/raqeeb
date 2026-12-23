from pathlib import Path
from ultralytics import YOLO

PROJECT = Path(r"F:\LECTURES\IT\semester7\IT Project 1\Multi-Site-Surveillance")
MODEL = PROJECT / "models" / "fire_smoke" / "weights" / "best.pt"
VIDEO = PROJECT / "videos" / "FP17.mp4"   # change to test other videos
CONF = 0.40                              # detection threshold, tune this

if __name__ == "__main__":
    model = YOLO(str(MODEL))
    model.predict(
        source=str(VIDEO),
        conf=CONF,
        device="cpu",      # local torch is CPU-only, fine for testing
        vid_stride=3,      # process every 3rd frame to speed up on CPU
        save=True,
        project=str(PROJECT / "events"),
        name=f"test_{VIDEO.stem}",
        exist_ok=True,
    )
    print("Done:", PROJECT / "events" / f"test_{VIDEO.stem}")