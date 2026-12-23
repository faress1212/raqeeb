"""RAQEEB Fire/Smoke test window.

Pick a video or image and watch what the subagent sees: live preview
with boxes, confidence bars, event log, and the JSON event it would
send to the Master Agent.
"""
import json
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog

import cv2
from PIL import Image, ImageTk

from fire_smoke_subagent import FireSmokeSubagent

BG = "#0b1220"
PANEL = "#111a2e"
CARD = "#16233d"
TEXT = "#e8eef7"
MUTED = "#8fa3bf"
TEAL = "#2dd4bf"
FIRE = "#f87171"
SMOKE = "#fbbf24"

agent = FireSmokeSubagent()
stop_flag = threading.Event()


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("RAQEEB | رقيب — Fire/Smoke Subagent")
        self.geometry("1180x720")
        self.minsize(980, 600)
        self.configure(bg=BG)
        self.photo = None
        self.events = 0
        self.frames = 0
        self.build()

    def build(self):
        header = tk.Frame(self, bg=BG)
        header.pack(fill="x", padx=20, pady=(16, 8))
        tk.Label(header, text="RAQEEB | رقيب", bg=BG, fg=TEXT,
                 font=("Segoe UI", 20, "bold")).pack(side="left")
        tk.Label(header, text="  Fire/Smoke Subagent — model v2@960 · conf 0.40 · 1 fps · 2-of-3",
                 bg=BG, fg=MUTED, font=("Segoe UI", 11)).pack(side="left", pady=(6, 0))
        self.status = tk.Label(header, text="● Ready", bg=BG, fg=TEAL,
                               font=("Segoe UI", 11, "bold"))
        self.status.pack(side="right", pady=(6, 0))

        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True, padx=20, pady=8)

        left = tk.Frame(body, bg=PANEL, highlightbackground=CARD, highlightthickness=1)
        left.pack(side="left", fill="both", expand=True)
        self.preview = tk.Label(left, bg="#060b16", fg=MUTED,
                                text="Pick a video or image to start",
                                font=("Segoe UI", 13))
        self.preview.pack(fill="both", expand=True, padx=10, pady=10)
        bar = tk.Frame(left, bg=PANEL)
        bar.pack(fill="x", padx=10, pady=(0, 10))
        self.progress = tk.Canvas(bar, height=8, bg=CARD, highlightthickness=0)
        self.progress.pack(fill="x")
        self.progress_bar = self.progress.create_rectangle(0, 0, 0, 8, fill=TEAL, width=0)

        right = tk.Frame(body, bg=BG, width=340)
        right.pack(side="right", fill="y", padx=(14, 0))
        right.pack_propagate(False)

        def card(title):
            frame = tk.Frame(right, bg=PANEL, highlightbackground=CARD, highlightthickness=1)
            frame.pack(fill="x", pady=(0, 12))
            tk.Label(frame, text=title, bg=PANEL, fg=MUTED,
                     font=("Segoe UI", 10, "bold")).pack(anchor="w", padx=14, pady=(10, 4))
            return frame

        stats = card("SESSION")
        self.stats = tk.Label(stats, bg=PANEL, fg=TEXT, justify="left",
                              font=("Consolas", 11),
                              text="frames checked : 0\nevents sent    : 0\nlast event     : —")
        self.stats.pack(anchor="w", padx=14, pady=(0, 12))

        dets = card("DETECTIONS (this frame)")
        self.dets = tk.Label(dets, bg=PANEL, fg=TEXT, justify="left",
                             font=("Consolas", 11), text="nothing yet")
        self.dets.pack(anchor="w", padx=14, pady=(0, 12))

        thr = card("CONFIDENCE THRESHOLD")
        self.threshold = tk.DoubleVar(value=0.40)
        self.thr_label = tk.Label(thr, bg=PANEL, fg=TEXT, font=("Consolas", 11),
                                  text="threshold : 0.40  (recommended)")
        self.thr_label.pack(anchor="w", padx=14)
        tk.Scale(thr, from_=0.10, to=0.90, resolution=0.05, orient="horizontal",
                 variable=self.threshold, command=self.on_threshold,
                 bg=PANEL, fg=TEXT, troughcolor=CARD, highlightthickness=0,
                 activebackground=TEAL, showvalue=False, length=300).pack(padx=14, pady=(2, 12))

        log = card("EVENT LOG → MASTER AGENT")
        self.log = tk.Text(log, bg="#060b16", fg=TEAL, height=12, width=38,
                           font=("Consolas", 9), relief="flat", wrap="word")
        self.log.pack(fill="x", padx=10, pady=(0, 10))
        self.log.insert("end", "waiting for a confirmed event…\n")
        self.log.config(state="disabled")

        controls = tk.Frame(self, bg=BG)
        controls.pack(fill="x", padx=20, pady=(4, 18))
        tk.Button(controls, text="📂  Choose video / image", command=self.pick,
                  bg=TEAL, fg="#04211c", font=("Segoe UI", 12, "bold"),
                  relief="flat", padx=18, pady=10, cursor="hand2").pack(side="left")
        tk.Button(controls, text="■  Stop", command=stop_flag.set,
                  bg=CARD, fg=TEXT, font=("Segoe UI", 12),
                  relief="flat", padx=18, pady=10, cursor="hand2").pack(side="left", padx=10)
        tk.Label(controls, text="The subagent only reports. The Master Agent decides, the human has the last word.",
                 bg=BG, fg=MUTED, font=("Segoe UI", 10, "italic")).pack(side="right")

    # ---------- helpers ----------
    def set_status(self, text, color=TEAL):
        self.status.config(text=text, fg=color)

    def set_progress(self, frac):
        width = self.progress.winfo_width()
        self.progress.coords(self.progress_bar, 0, 0, width * frac, 8)

    def show_frame(self, frame):
        h, w = frame.shape[:2]
        scale = min(760 / w, 470 / h, 1.0)
        small = cv2.resize(frame, (int(w * scale), int(h * scale)))
        img = Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        self.photo = ImageTk.PhotoImage(img)
        self.preview.config(image=self.photo, text="")

    def draw(self, frame, detections):
        for d in detections:
            x1, y1, x2, y2 = [int(v) for v in d["bbox"]]
            color = (113, 113, 248) if d["class"] == "fire" else (36, 191, 251)  # BGR
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label = f'{d["class"]} {d["confidence"]:.2f}'
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 8, y1), color, -1)
            cv2.putText(frame, label, (x1 + 4, y1 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (10, 10, 20), 2)
        return frame

    def on_threshold(self, _value=None):
        value = self.threshold.get()
        note = "  (recommended)" if abs(value - 0.40) < 0.01 else ""
        self.thr_label.config(text=f"threshold : {value:.2f}{note}")

    def detect(self, frame):
        result = agent.model.predict(frame, imgsz=960, conf=self.threshold.get(), verbose=False)[0]
        return [{"class": result.names[int(b.cls)], "confidence": float(b.conf),
                 "bbox": [float(v) for v in b.xyxy[0]]} for b in result.boxes]

    def update_dets(self, detections):
        if not detections:
            self.dets.config(text="nothing detected")
            return
        lines = []
        for d in sorted(detections, key=lambda x: -x["confidence"]):
            filled = int(d["confidence"] * 14)
            bar = "█" * filled + "░" * (14 - filled)
            lines.append(f'{d["class"]:<6} {bar} {d["confidence"]:.2f}')
        self.dets.config(text="\n".join(lines))

    def update_stats(self, last="—"):
        self.stats.config(text=f"frames checked : {self.frames}\n"
                               f"events sent    : {self.events}\n"
                               f"last event     : {last}")

    def log_event(self, event):
        self.log.config(state="normal")
        self.log.insert("end", json.dumps(event, ensure_ascii=False, indent=1) + "\n\n")
        self.log.see("end")
        self.log.config(state="disabled")

    # ---------- work ----------
    def pick(self):
        path = filedialog.askopenfilename(
            title="Pick a video or image",
            filetypes=[("Videos and images", "*.mp4 *.avi *.mov *.mkv *.jpg *.jpeg *.png *.webp")])
        if not path:
            return
        stop_flag.clear()
        self.events = 0
        self.frames = 0
        self.update_stats()
        threading.Thread(target=self.run, args=(path,), daemon=True).start()

    def run(self, path):
        name = Path(path).name
        if Path(path).suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
            frame = cv2.imread(path)
            if frame is None:
                self.after(0, self.set_status, "● Could not open image", FIRE)
                return
            self.frames = 1
            dets = self.detect(frame)
            self.after(0, self.show_frame, self.draw(frame.copy(), dets))
            self.after(0, self.update_dets, dets)
            self.after(0, self.update_stats)
            self.after(0, self.set_progress, 1.0)
            self.after(0, self.set_status, f"● Image done: {name}")
            return

        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        total = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        frame_no = 0
        self.after(0, self.set_status, f"● Checking {name} …")
        while not stop_flag.is_set():
            ok, frame = cap.read()
            if not ok:
                break
            frame_no += 1
            if frame_no % int(fps) != 0:
                continue  # one frame per second, like the backend
            self.frames += 1
            import fire_smoke_subagent as sub
            sub.CONF_THRESHOLD = self.threshold.get()
            event = agent.process_frame(frame)
            dets = self.detect(frame)
            shown = self.draw(frame.copy(), dets)
            if event:
                self.events += 1
                cv2.rectangle(shown, (0, 0), (shown.shape[1], 46), (30, 30, 160), -1)
                cv2.putText(shown, f'EVENT SENT: {event["event_type"]} {event["confidence"]:.2f}',
                            (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
                self.after(0, self.log_event, event)
                self.after(0, self.update_stats, f'{event["event_type"]} {event["confidence"]:.2f}')
            self.after(0, self.show_frame, shown)
            self.after(0, self.update_dets, dets)
            if total:
                self.after(0, self.set_progress, frame_no / total)
        cap.release()
        self.after(0, self.set_progress, 1.0)
        self.after(0, self.set_status, f"● Done: {name} — {self.events} event(s) sent")


if __name__ == "__main__":
    App().mainloop()
