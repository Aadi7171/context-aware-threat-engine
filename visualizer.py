"""
visualizer.py
-------------
Draws threat-aware overlays on each video frame:
  - Bounding boxes color-coded by threat level
  - Trajectory trail (fading dots showing last 30 positions)
  - Per-object label: ID, score, status tags
  - HUD: FPS, object count, highest threat alert
"""

import cv2
import numpy as np
from typing import Optional

# Threat level → BGR color
LEVEL_COLORS = {
    "SAFE":     (0,   200,  0),     # green
    "LOW":      (0,   200, 200),    # yellow-ish (cyan)
    "MEDIUM":   (0,  140, 255),     # orange
    "HIGH":     (0,   50, 255),     # red-orange
    "CRITICAL": (0,    0, 255),     # pure red
}

FONT = cv2.FONT_HERSHEY_SIMPLEX


def _level_color(level: str) -> tuple:
    return LEVEL_COLORS.get(level, (200, 200, 200))


def draw_frame(
    frame: np.ndarray,
    tracks,                        # list of TrackedObject
    states: dict,                  # {obj_id: ObjectState}
    scores: dict,                  # {obj_id: score_dict from ThreatScorer}
    fps: float,
) -> np.ndarray:
    """
    Overlay all visuals onto the frame and return the annotated copy.
    """
    output = frame.copy()
    h, w = output.shape[:2]

    # ── Per-object rendering ──────────────────────────────────────────────────
    highest_level = "SAFE"
    highest_score = 0.0

    for track in tracks:
        oid = track.obj_id
        score_data = scores.get(oid, {"score": 0, "level": "SAFE",
                                      "is_loitering": False, "velocity": 0})
        state = states.get(oid)

        level = score_data["level"]
        score = score_data["score"]
        color = _level_color(level)

        if score > highest_score:
            highest_score = score
            highest_level = level

        # Bounding box
        x1, y1, x2, y2 = track.bbox
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)

        # Trajectory trail
        if state and len(state.trail) > 1:
            trail = state.trail
            for i in range(1, len(trail)):
                alpha = i / len(trail)  # fade older dots
                radius = max(1, int(3 * alpha))
                dot_color = tuple(int(c * alpha) for c in color)
                pt = (int(trail[i][0]), int(trail[i][1]))
                cv2.circle(output, pt, radius, dot_color, -1)

        # Label background + text
        tags = []
        if score_data.get("is_loitering"):
            tags.append("LOITERING")
        if score_data.get("velocity", 0) > 20:
            tags.append("FAST")
        if score_data.get("proximity", 0) > 50:
            tags.append("CONFLICT RANGE")

        tag_str = " | ".join(tags)
        label = f"ID#{oid}  {track.class_name}  Score:{score:.0f}  [{level}]"
        if tag_str:
            label += f"  {tag_str}"

        # Draw a filled rect behind the text for readability
        (tw, th), _ = cv2.getTextSize(label, FONT, 0.45, 1)
        cv2.rectangle(output, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
        cv2.putText(output, label, (x1 + 2, y1 - 4),
                    FONT, 0.45, (0, 0, 0), 1, cv2.LINE_AA)

    # ── HUD overlay ───────────────────────────────────────────────────────────
    hud_color = _level_color(highest_level)

    # Semi-transparent top bar
    overlay = output.copy()
    cv2.rectangle(overlay, (0, 0), (w, 36), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, output, 0.35, 0, output)

    hud_text = (
        f"FPS: {fps:.1f}   "
        f"Objects: {len(tracks)}   "
        f"Highest Threat: {highest_score:.0f}/100  [{highest_level}]"
    )
    cv2.putText(output, hud_text, (10, 24), FONT, 0.6, hud_color, 1, cv2.LINE_AA)

    # Pulsing alert border for CRITICAL
    if highest_level == "CRITICAL":
        cv2.rectangle(output, (0, 0), (w - 1, h - 1), (0, 0, 255), 4)

    return output
