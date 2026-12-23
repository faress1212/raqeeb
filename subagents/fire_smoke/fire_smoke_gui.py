"""Simple test window for the Fire/Smoke subagent.

Run it, pick a video or image from your phone/computer, and it shows
what the model sees frame by frame (1 fps) with boxes drawn.
"""
import tkinter as tk
from tkinter import filedialog, messagebox
from pathlib import Path

import cv2

from fire_smoke_subagent import FireSmokeSubagent

agent = FireSmokeSubagent()


def draw(frame, detections):
    for d in detections:
        x1, y1, x2, y2 = [int(v) for v in d["bbox"]]
        color = (0, 0, 255) if d["class"] == "fire" else (255, 180, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f'{d["class"]} {d["confidence"]:.2f}', (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    return frame


def check_image(path):
    frame = cv2.imread(path)
    if frame is None:
        messagebox.showerror("Error", "Could not open this image")
        return
    result = agent.model.predict(frame, imgsz=960, conf=0.25, verbose=False)[0]
    dets = [{"class": result.names[int(b.cls)], "confidence": float(b.conf),
             "bbox": [float(v) for v in b.xyxy[0]]} for b in result.boxes]
    frame = draw(frame, dets)
    text = ", ".join(f'{d["class"]} {d["confidence"]:.2f}' for d in dets) or "nothing detected"
    status.config(text=f"Image result: {text}")
    cv2.imshow("Fire/Smoke test - press any key to close", frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def check_video(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frame_no = 0
    events = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_no += 1
        if frame_no % int(fps) != 0:
            continue
        event = agent.process_frame(frame)
        result = agent.model.predict(frame, imgsz=960, conf=0.25, verbose=False)[0]
        dets = [{"class": result.names[int(b.cls)], "confidence": float(b.conf),
                 "bbox": [float(v) for v in b.xyxy[0]]} for b in result.boxes]
        frame = draw(frame, dets)
        if event:
            events += 1
            cv2.putText(frame, f'EVENT: {event["event_type"]} {event["confidence"]:.2f}',
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
        cv2.imshow("Fire/Smoke test - press q to stop", frame)
        if cv2.waitKey(400) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()
    status.config(text=f"Video done. Events detected: {events}")


def pick():
    path = filedialog.askopenfilename(
        title="Pick a video or image",
        filetypes=[("Videos and images", "*.mp4 *.avi *.mov *.mkv *.jpg *.jpeg *.png")])
    if not path:
        return
    status.config(text=f"Checking: {Path(path).name} ...")
    root.update()
    if Path(path).suffix.lower() in {".jpg", ".jpeg", ".png"}:
        check_image(path)
    else:
        check_video(path)


root = tk.Tk()
root.title("Fire/Smoke Subagent Test")
root.geometry("420x220")
tk.Label(root, text="Fire/Smoke Subagent", font=("Arial", 16, "bold")).pack(pady=15)
tk.Label(root, text="Pick a video or photo and see what the model detects").pack()
tk.Button(root, text="Choose video / image", font=("Arial", 12), command=pick).pack(pady=20)
status = tk.Label(root, text="Ready", wraplength=380)
status.pack()
root.mainloop()
