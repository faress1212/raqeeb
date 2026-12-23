# RAQEEB | رقيب — Multi-Site Agentic Surveillance System

Graduation project: an agentic surveillance system that watches multiple sites (warehouses, gyms, restaurants, hospitals, homes) and decides with context, instead of firing an alarm at every motion.

## The idea

- Specialized subagents watch each camera zone: Fire/Smoke (built), Intrusion, Fall/Violence and Anomaly (planned).
- Each subagent sends a structured JSON event.
- A Master Agent knows the site and time context and decides: ignore, notify, urgent alarm, or escalate.
- The final decision stays with the human manager / super-admin. The models see; the Master decides; the human has the last word.

## Current state

### Fire/Smoke subagent ✅
- Model: YOLOv8s (`v2@960`), trained on D-Fire + sampled FASDD (23,086 training images), validation mAP50 0.756.
- Video gate (100 videos, 1 fps, 2-of-3 confirmation, conf 0.40): detects 42/50 events, 14/50 false alarms.
- Runs at 1 fps, imgsz 960, same-class/same-place confirmation, 30s cooldown, emits a JSON event.
- Known limitation: distant steam can still false-alarm (11/16 in our curated test). We handle that in the Master/context layer, not by retraining — three retraining experiments (v3, v3b, steam fine-tune) all collapsed real distant-smoke detection on the same gate, so we kept v2 and documented why.

### Next
- [ ] Rule-based Master Agent
- [ ] Dashboard
- [ ] Intrusion subagent

## Team
7 members across tracks. AI/Data Science and UI/UX: Fares Mohammed.
