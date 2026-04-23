# 🎯 Context-Aware Threat Engine

> A real-time surveillance system that shifts from **single-frame spatial detection** to **multi-frame temporal behavioral analysis** — predicting intent before it escalates.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-FF4B4B?style=for-the-badge)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?style=for-the-badge&logo=opencv)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

> Most surveillance AI detects *what* is in a frame. This engine tracks *how* objects behave across hundreds of frames to predict threat intent before it escalates.

---

## 🧠 Architecture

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

## ⚡ Threat Score Factors

| Factor | Weight | Description |
|---|---|---|
| **Dwell Time** | 40% | Rises linearly after 3s of near-stationary movement (loitering) |
| **Proximity** | 35% | Spikes when two persons enter conflict range (~120px at 720p) |
| **Velocity Spike** | 25% | Sudden fast movement after loitering = escalation signal |

**Threat Levels:** `SAFE` → `LOW` → `MEDIUM` → `HIGH` → `CRITICAL`

---

## ✨ What Makes This Different

Traditional surveillance systems are **stateless** — they classify each frame independently. This engine is **stateful**:

- A person standing still for 30 seconds scores differently than one who just arrived
- Two people in proximity score differently if one was previously loitering
- Velocity spikes after stillness are weighted as escalation signals, not noise

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Object Detection | YOLOv8n (Ultralytics) |
| Multi-Object Tracking | IoU + Hungarian Algorithm |
| Behavioral Analysis | Custom State Machine |
| Threat Scoring | Weighted Heuristic Engine |
| Visualization | OpenCV frame annotation |
| Language | Python 3.11 |

---

## 🚀 Getting Started

### Prerequisites
- Python 3.8+
- Webcam or video file

### Installation

```bash
# Clone the repo
git clone https://github.com/Aadi7171/Context-Aware-Threat-Engine.git
cd Context-Aware-Threat-Engine

# Install dependencies
pip install -r requirements.txt
```

YOLOv8 weights (`yolov8n.pt`) are auto-downloaded on first run (~6MB).

---

## 💻 Usage

```bash
# Run on webcam
python main.py

# Run on video file
python main.py --source video.mp4

# Save annotated output
python main.py --source video.mp4 --save output.mp4

# Higher confidence threshold
python main.py --source 0 --conf 0.5
```

**Controls:** `q` = quit | `p` = pause/resume

---

## 📁 File Structure

```
context-aware-threat-engine/
├── main.py            # CLI entry point
├── engine.py          # Pipeline orchestrator
├── detector.py        # YOLOv8 wrapper
├── tracker.py         # IoU multi-object tracker
├── state_machine.py   # Temporal state per object
├── threat_scorer.py   # Weighted threat scoring
├── visualizer.py      # Frame annotation + HUD
└── requirements.txt
```

---

## 🔬 Key Design Decisions

**Why IoU tracker instead of DeepSORT/ReID?**
Lightweight, CPU-friendly, and fully explainable. For fixed-camera surveillance scenes with limited objects, IoU tracking achieves comparable accuracy with zero GPU overhead.

**Why a state machine instead of a classifier?**
A classifier answers "what is happening now." A state machine answers "what has been happening and what is likely next." Temporal delta logic catches patterns a single-frame model structurally cannot.

**Why dwell decay instead of hard reset?**
Hard resets cause score flicker when a person briefly moves then stops again. Gentle decay maintains threat momentum while still responding to genuine departures.

**Why O(n²) proximity instead of spatial indexing?**
For typical surveillance scenes (< 20 people), O(n²) pair-wise computation is faster in practice than the overhead of building and querying a spatial index every frame.

---

## 📄 License

MIT © [Aaditya Pathak](https://github.com/Aadi7171)
