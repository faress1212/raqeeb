import csv, collections
from pathlib import Path
import cv2
from ultralytics import YOLO

PROJECT = Path(r"F:\LECTURES\IT\semester7\IT Project 1\Multi-Site-Surveillance")
MODEL = PROJECT / "models" / "fire_smoke" / "v2_steam_ft" / "weights" / "best.pt"
VIDEOS = PROJECT / "videos"
OUT = PROJECT / "events" / "frame_log_v2_steam_ft_960.csv"
MIN_CONF = 0.25
STRIDE = 3
IMGSZ = 960

if __name__ == "__main__":
    model = YOLO(str(MODEL))
    files = sorted(VIDEOS.glob("*.mp4"))
    print(f"Found {len(files)} videos", flush=True)
    fps_by = {}
    rows_by = collections.defaultdict(list)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["video", "frame_idx", "max_fire", "max_smoke"])
        for v in files:
            cap = cv2.VideoCapture(str(v))
            fps = cap.get(cv2.CAP_PROP_FPS) or 0
            cap.release()
            fps_by[v.name] = fps
            n = 0
            for i, r in enumerate(model.predict(
                    source=str(v), conf=MIN_CONF, imgsz=IMGSZ, device=0,
                    vid_stride=STRIDE, stream=True, verbose=False)):
                mf = ms = 0.0
                for c, s in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist()):
                    if int(c) == 0:
                        mf = max(mf, s)
                    else:
                        ms = max(ms, s)
                w.writerow([v.name, i, round(mf, 3), round(ms, 3)])
                rows_by[v.name].append((mf, ms))
                n += 1
            f.flush()
            print(f"{v.name}: {n} frames fps={fps}", flush=True)
    print("Saved:", OUT)
    print("total rows", sum(len(v) for v in rows_by.values()))

    def gate(fire_t, smoke_t):
        fp = vp = 0
        fp_list, vp_miss = [], []
        for v in sorted(rows_by):
            step = max(1, round(fps_by[v] / STRIDE))
            s = [f >= fire_t or sm >= smoke_t for f, sm in rows_by[v][::step]]
            alarm = any(sum(s[i:i+3]) >= 2 for i in range(len(s) - 2))
            if v.startswith("FP"):
                fp += alarm
                if alarm: fp_list.append(v)
            else:
                vp += alarm
                if not alarm: vp_miss.append(v)
        return vp, fp, fp_list, vp_miss

    vp, fp, fp_list, vp_miss = gate(0.40, 0.40)
    print(f"GATE conf0.40 imgsz960 1fps-sim 2-of-3: VP {vp}/50 FP {fp}/50")
    print("FP false alarms:", fp_list)
    print("VP missed:", vp_miss)
    vp2, fp2, _, _ = gate(0.85, 0.35)
    print(f"SEP fire0.85/smoke0.35 (info only): VP {vp2}/50 FP {fp2}/50")
    raw_fp = sum(any(f >= 0.4 or s >= 0.4 for f, s in rows_by[v]) for v in rows_by if v.startswith("FP"))
    raw_vp = sum(any(f >= 0.4 or s >= 0.4 for f, s in rows_by[v]) for v in rows_by if v.startswith("VP"))
    print(f"RAW any-frame conf0.40: VP {raw_vp}/50 FP {raw_fp}/50")
