# Context-Aware Threat Engine 🎯

A real-time surveillance system that shifts from **single-frame spatial detection** to **multi-frame temporal behavioral analysis** using a state machine architecture.

> Most surveillance AI just detects *what* is in a frame. This system tracks *how* objects behave across hundreds of frames to predict intent before it escalates.

---

## Architecture

```
Video Frame
    │
    ▼
[detector.py]        ← YOLOv8 per-frame detection (person, bag, suitcase)
    │
    ▼
[tracker.py]         ← IoU + Hungarian algorithm — persistent IDs across frames
    │
    ▼
[state_machine.py]   ← Per-object state: velocity, dwell time, loitering flag
    │
    ▼
[threat_scorer.py]   ← Weighted scoring: dwell(40%) + proximity(35%) + spike(25%)
    │
    ▼
[visualizer.py]      ← Color-coded overlays, trajectory trails, HUD
    │
    ▼
[main.py]            ← CLI entry point
```

---

## Threat Score Factors

| Factor | Weight | Description |
|---|---|---|
| **Dwell Time** | 40% | Rises linearly after 3s of near-stationary movement (loitering) |
| **Proximity** | 35% | Spikes when two persons enter conflict range (~120px at 720p) |
| **Velocity Spike** | 25% | Sudden fast movement after loitering = escalation signal |

**Threat Levels:** `SAFE → LOW → MEDIUM → HIGH → CRITICAL`

---

## Setup

```bash
pip install -r requirements.txt
```

YOLOv8 weights (`yolov8n.pt`) are auto-downloaded on first run (~6MB).

---

## Usage

```bash
# Webcam
python main.py

# Video file
python main.py --source video.mp4

# Save annotated output
python main.py --source video.mp4 --save output.mp4

# Higher confidence threshold
python main.py --source 0 --conf 0.5
```

**Controls:** `q` = quit | `p` = pause/resume

---

## Key Design Decisions

- **No DeepSORT / ReID** — IoU tracker is lightweight, CPU-friendly, and fully explainable
- **State machine, not classifier** — temporal delta logic, not a retrained model
- **Dwell decay** — loitering counter decays gently (not hard reset) to avoid flicker
- **Pair-wise proximity** — O(n²) for small scenes, computed every frame

---

## File Structure

```
threat-engine/
├── main.py            # Entry point
├── engine.py          # Pipeline orchestrator
├── detector.py        # YOLOv8 wrapper
├── tracker.py         # IoU multi-object tracker
├── state_machine.py   # Temporal state per object
├── threat_scorer.py   # Weighted threat scoring
├── visualizer.py      # Frame annotation
└── requirements.txt
```
