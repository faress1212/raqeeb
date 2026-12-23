from ultralytics import YOLO
import glob, os
root = r"F:\LECTURES\IT\semester7\IT Project 1\Multi-Site-Surveillance"
m = YOLO(root + r"\models\fire_smoke\v2_dfire_fasdd\weights\best.pt")
fs = sorted(glob.glob(root + r"\events\steam_test\images\*.jpg"))
res = m.predict(fs, imgsz=960, conf=0.10, device=0, verbose=False)
hits = []
for f, r in zip(fs, res):
    h = [(m.names[int(c)], round(float(s), 2)) for c, s in zip(r.boxes.cls, r.boxes.conf) if float(s) >= 0.40]
    hits.append((os.path.basename(f), h))
print("total", len(fs))
print("false_alarm_at_0.40", sum(1 for _, h in hits if h))
for x in hits:
    if x[1]:
        print(x)
