from ultralytics import YOLO
import glob, os, json
root = r"F:\LECTURES\IT\semester7\IT Project 1\Multi-Site-Surveillance"
m = YOLO(root + r"\models\fire_smoke\v2_steam_ft\weights\best.pt")
out = {}
for cat in ["fog", "steam_distant"]:
    fs = sorted(glob.glob(root + rf"\events\hard_negatives_curated\{cat}\*.jpg"))
    res = m.predict(fs, imgsz=960, conf=0.10, device=0, verbose=False)
    rows = []
    for f, r in zip(fs, res):
        hits = [(m.names[int(c)], round(float(s), 3)) for c, s in zip(r.boxes.cls, r.boxes.conf) if float(s) >= 0.40]
        if hits:
            rows.append({"file": os.path.basename(f), "hits": hits})
            print(cat, os.path.basename(f), hits)
    out[cat] = {"total": len(fs), "false_alarm": len(rows), "rows": rows}
    print(cat, "total", len(fs), "false_alarm", len(rows))
json.dump(out, open(root + r"\events\hard_negatives_curated\results_v2_steam_ft.json", "w"), indent=1)
