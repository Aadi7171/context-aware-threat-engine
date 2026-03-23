"""
engine.py
---------
Orchestrates the full pipeline per frame:
  Detector → Tracker → StateMachineRegistry → ThreatScorer → Visualizer

Returns an annotated frame + all scoring data for optional downstream use.
"""

import time
import numpy as np
from collections import deque

from detector import Detector
from tracker import Tracker
from state_machine import StateMachineRegistry
from threat_scorer import ThreatScorer
from visualizer import draw_frame


class Engine:
    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        conf_threshold: float = 0.4,
        iou_threshold: float = 0.3,
        max_lost: int = 30,
    ):
        self.detector = Detector(model_path=model_path, conf_threshold=conf_threshold)
        self.tracker = Tracker(iou_threshold=iou_threshold, max_lost=max_lost)
        self.state_registry = StateMachineRegistry()
        self.threat_scorer = ThreatScorer()

        # FPS tracking
        self._frame_times: deque[float] = deque(maxlen=30)
        self._last_time = time.perf_counter()

    def process_frame(self, frame: np.ndarray) -> tuple[np.ndarray, dict]:
        """
        Run the full pipeline on a single BGR frame.

        Returns:
            annotated_frame: np.ndarray — frame with all overlays
            results: dict — {
                "tracks": list[TrackedObject],
                "states": dict[int, ObjectState],
                "scores": dict[int, dict],
                "fps":    float,
            }
        """
        # ── FPS ──────────────────────────────────────────────────────────────
        now = time.perf_counter()
        self._frame_times.append(now - self._last_time)
        self._last_time = now
        fps = 1.0 / (np.mean(self._frame_times) + 1e-9)

        # ── Detection ────────────────────────────────────────────────────────
        detections = self.detector.detect(frame)

        # ── Tracking ─────────────────────────────────────────────────────────
        tracks = self.tracker.update(detections)

        # ── State machine ────────────────────────────────────────────────────
        active_ids = [t.obj_id for t in tracks]
        centroids = {t.obj_id: t.centroid() for t in tracks}
        states = self.state_registry.update(active_ids, centroids)

        # ── Threat scoring ───────────────────────────────────────────────────
        scores = self.threat_scorer.score_all(states)

        # ── Visualisation ────────────────────────────────────────────────────
        annotated = draw_frame(frame, tracks, states, scores, fps)

        results = {
            "tracks": tracks,
            "states": states,
            "scores": scores,
            "fps": fps,
        }
        return annotated, results
