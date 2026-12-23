# Architecture

RAQEEB watches multiple sites with specialized subagents and one Master Agent.

## Subagents (the eyes)
Each subagent watches one camera zone for one kind of danger and sends a
structured JSON event: event type, confidence, bounding box, timestamp,
snapshot. It does not decide alerts.

- Fire/Smoke — built and tested
- Intrusion — next
- Fall/Violence — planned
- Anomaly — planned
- Pool drowning — later phase

## Master Agent (the brain)
Receives events from all subagents, knows the site context (place type,
working hours, restricted zones, maintenance), and decides: ignore,
notify, urgent alarm, or escalate. The same motion can be normal at
10 AM and suspicious at 3 AM.

## Human (the last word)
The system assists the manager / super-admin. It does not act on its own.
Each camera covers only its own small zone.
