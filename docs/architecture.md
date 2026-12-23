# RAQEEB — System Architecture

## 1. Project Overview

We are developing an intelligent multi-site surveillance system that monitors multiple locations simultaneously, such as warehouses, gyms, restaurants, hospitals, and other facilities.

The system detects abnormal or dangerous events using Computer Vision models and then analyzes them using an Agentic AI architecture.

The main objective is not just detecting objects or events, but understanding their context and determining whether an event represents a real security threat.

Examples:
- Detecting fire or smoke in a warehouse.
- Detecting unauthorized people entering restricted areas.
- Detecting falls in a gym or hospital.
- Detecting violence or suspicious activities.
- Detecting general abnormal behavior.

The system must consider site-specific information such as:
- Working hours.
- Restricted zones.
- Authorized maintenance schedules.
- Employee shifts.
- Site-specific security rules.
- Event severity.

The final system should reduce false alarms and support centralized monitoring across multiple sites.

---

## 2. System Architecture

The system follows a Multi-Agent architecture:

### A. Computer Vision Subagents

Each Subagent is responsible for a specific detection task within a particular region or monitoring domain.

Proposed Subagents:

1. Fire & Smoke Detection
   - Model: YOLO.
   - Dataset: D-Fire and internal fire datasets.
   - Detect fire and smoke.

2. Intrusion Detection
   - Model: YOLO person detection.
   - Detect people entering restricted areas.
   - Apply time-based and zone-based rules.

3. Fall / Violence Detection
   - Models: Pose Estimation and Video Classification.
   - Potential datasets: UR Fall and RWF-2000.

4. General Anomaly Detection
   - Potential approaches: Autoencoders and Weakly Supervised Learning.
   - Potential datasets: UCF-Crime and ShanghaiTech.

5. Pool / Drowning Detection
   - Planned for a later development phase due to limited available datasets.

Each Subagent must produce a structured JSON event rather than just a raw detection result.

### B. Master Agent

The Master Agent coordinates all Subagents and makes context-aware decisions.

Responsibilities:
- Receive events from different Subagents.
- Maintain site-specific context.
- Correlate related events.
- Evaluate event severity.
- Determine the appropriate response.
- Record decisions and their explanations.

The Master Agent must support four possible actions:

- Ignore.
- Normal Alert.
- Urgent Alert.
- Escalation.

IMPORTANT ARCHITECTURAL PRINCIPLE:

Computer Vision models are responsible for detection, while the Master Agent is responsible for decision-making.

Start with a reliable rule-based decision engine. Introduce an LLM later for event explanation, summarization, and more advanced reasoning.

Do not make an LLM responsible for basic security rules that can be implemented deterministically.

---

## 3. Event Processing

All Subagents must follow a unified event schema.

Example:

{
  "event_id": "evt_000123",
  "site_id": "site_warehouse",
  "zone_id": "zone_storage",
  "camera_id": "cam_03",
  "subagent": "fire_smoke",
  "event_type": "smoke",
  "confidence": 0.87,
  "timestamp": "2026-11-28T22:14:05Z",
  "bbox": [0.41, 0.22, 0.30, 0.35],
  "frames_seen": 5,
  "snapshot_path": "events/evt_000123.jpg"
}

Preserve a consistent schema across all Subagents.

The Master Agent should evaluate events using:

1. Temporal confirmation.
2. Site-specific context.
3. Restricted zone rules.
4. Authorized shifts and maintenance schedules.
5. Event correlation.
6. Detection confidence.
7. Event severity.

Example scenarios:

- A person enters a restricted warehouse area at 10 PM without an authorized shift: Urgent Alert.
- A person enters the same area during authorized maintenance: Ignore or log the event.
- Smoke is detected consistently across multiple frames: Urgent Alert or Escalation.
- A person remains motionless in a swimming pool: High-priority event requiring investigation.

Every decision must have a recorded explanation.

---

## 4. Technology Stack

Use the following technologies as the primary technical direction:

- Python: Main programming language.
- Ultralytics YOLO: Object detection and tracking.
- OpenCV: Video processing and frame extraction.
- Pandas: Dataset and structured data processing.
- JSON / CSV: Site context and event management.
- FastAPI: Backend API and communication between agents.
- SQLite: Initial event storage.
- React or Streamlit: Monitoring dashboard.
- LLM: Optional integration for event explanation and summarization.

Evaluate alternative technologies only when there is a clear technical reason.

Always consider hardware limitations, development time, model performance, and implementation complexity.

---

## 5. Development Roadmap

Follow these development phases in order:

### Phase 1: Dataset Preparation
- Organize the Fire & Smoke dataset.
- Integrate internal and external datasets.
- Prepare person detection data.
- Investigate suitable anomaly and fall datasets.
- Clean duplicate images and videos.
- Review labels.
- Prevent data leakage.
- Create a custom CCTV validation dataset.

### Phase 2: Model Development
- Train and evaluate Fire & Smoke detection.
- Configure and evaluate person detection.
- Experiment with anomaly detection.
- Investigate fall and violence detection models.
- Save model weights and evaluation results.

### Phase 3: Subagent Implementation
- Implement each Subagent independently.
- Integrate the appropriate model.
- Process video streams.
- Apply temporal confirmation.
- Generate unified JSON events.

### Phase 4: Master Agent
- Implement site profiles.
- Implement shift and maintenance rules.
- Develop event correlation.
- Implement risk assessment.
- Generate decisions and explanations.
- Store all decisions in the event log.

### Phase 5: System Integration
- Connect multiple cameras and sites.
- Integrate Subagents with the Master Agent.
- Develop backend APIs.
- Build the monitoring dashboard.
- Display real-time events and alerts.
- Support event history and filtering.

### Phase 6: Testing and Evaluation
- Evaluate detection models.
- Measure Precision, Recall, and mAP.
- Measure false alarms per hour.
- Evaluate Master Agent decision accuracy.
- Measure event-to-alert response time.
- Compare context-aware decisions against a system without contextual information.
- Prepare final results and documentation.

---

## 10. Important Project Constraints

The initial MVP should focus on:

- Two monitoring sites, such as a warehouse and a gym or restaurant.
- Three or four practical Subagents.
- A rule-based Master Agent.
- Site context and event correlation.
- A centralized dashboard.
- Event history and alert management.

Advanced features such as Drowning Detection and additional anomaly types can be implemented in later phases.

Privacy must be considered throughout development. Do not introduce Face Recognition into the initial version. Minimize unnecessary video and personal data storage.

---

