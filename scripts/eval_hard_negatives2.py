from ultralytics import YOLO
import glob, os
root = r"F:\LECTURES\IT\semester7\IT Project 1\Multi-Site-Surveillance"
m = YOLO(root + r"\models\fire_smoke\v2_dfire_fasdd\weights\best.pt")
for cat in ["steam_distant", "fog", "steam_distant"]:
    fs = sorted(glob.glob(root + rf"\events\hard_negatives2\{cat}\*.jpg"))
    if not fs:
        print(cat, "no images"); continue
    res = m.predict(fs, imgsz=960, conf=0.10, device=0, verbose=False)
    alarms = 0
    for f, r in zip(fs, res):
        h = [(m.names[int(c)], round(float(s), 2)) for c, s in zip(r.boxes.cls, r.boxes.conf) if float(s) >= 0.40]
        if h:
            alarms += 1
            print(cat, os.path.basename(f), h)
    print(cat, "total", len(fs), "false_alarm", alarms)
