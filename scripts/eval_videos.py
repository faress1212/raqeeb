import csv
from pathlib import Path
from ultralytics import YOLO

PROJECT = Path(r"F:\LECTURES\IT\semester7\IT Project 1\Multi-Site-Surveillance")
MODEL = PROJECT / "models" / "fire_smoke" / "weights" / "best.pt"
VIDEOS = PROJECT / "videos"
OUT = PROJECT / "events" / "video_eval.csv"
CONF = 0.40          # detection threshold
STRIDE = 3           # process every 3rd frame
MAX_VIDEOS = None      # set to None to run on all videos

if __name__ == "__main__":
    model = YOLO(str(MODEL))
    files = sorted(VIDEOS.glob("*.mp4"))[:MAX_VIDEOS]
    print(f"Found {len(files)} videos in {VIDEOS}")
    assert files, "No videos found, check VIDEOS path / MAX_VIDEOS"
    OUT.parent.mkdir(parents=True, exist_ok=True)

    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["video", "frames", "frames_with_det",
                    "max_conf_fire", "max_conf_smoke"])
        for v in files:
            frames = hits = 0
            best = {0: 0.0, 1: 0.0}  # 0 = fire, 1 = smoke
            for r in model.predict(source=str(v), conf=CONF, device="cpu",
                                   vid_stride=STRIDE, stream=True, verbose=False):
                frames += 1
                if len(r.boxes):
                    hits += 1
                    for c, s in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist()):
                        best[int(c)] = max(best[int(c)], s)
            w.writerow([v.name, frames, hits,
                        round(best[0], 2), round(best[1], 2)])
            f.flush()
            print(f"{v.name}: {hits}/{frames} frames, "
                  f"fire={best[0]:.2f}, smoke={best[1]:.2f}")
    print("Saved:", OUT)