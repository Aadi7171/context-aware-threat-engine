"""
tracker.py
----------
IoU-based multi-object tracker using the Hungarian algorithm.
Assigns a persistent integer ID to each detected object across frames.
Objects not matched for `max_lost` frames are purged.

Intentionally avoids DeepSORT / ReID models to keep the system
lightweight and fully explainable in interviews.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment


def _iou(boxA: list, boxB: list) -> float:
    """Compute Intersection-over-Union between two [x1,y1,x2,y2] boxes."""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    inter = max(0, xB - xA) * max(0, yB - yA)
    if inter == 0:
        return 0.0

    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return inter / float(areaA + areaB - inter)


class TrackedObject:
    def __init__(self, obj_id: int, detection: dict):
        self.obj_id = obj_id
        self.bbox = detection["bbox"]
        self.class_name = detection["class_name"]
        self.class_id = detection["class_id"]
        self.lost_count = 0  # frames since last matched detection

    def update(self, detection: dict):
        self.bbox = detection["bbox"]
        self.lost_count = 0

    def centroid(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


class Tracker:
    def __init__(self, iou_threshold: float = 0.3, max_lost: int = 30):
        """
        Args:
            iou_threshold: Minimum IoU to consider a detection a match.
            max_lost: Frames before an unmatched track is deleted.
        """
        self.iou_threshold = iou_threshold
        self.max_lost = max_lost
        self._next_id = 1
        self.tracks: dict[int, TrackedObject] = {}

    def update(self, detections: list[dict]) -> list[TrackedObject]:
        """
        Match detections to existing tracks, update, create, and purge.

        Returns:
            List of currently active TrackedObject instances (including
            those not matched this frame, still within max_lost budget).
        """
        track_list = list(self.tracks.values())

        if not track_list:
            # No existing tracks — create one per detection
            for det in detections:
                self._create_track(det)
        elif detections:
            # Build IoU cost matrix: rows = tracks, cols = detections
            cost_matrix = np.zeros((len(track_list), len(detections)))
            for t_idx, track in enumerate(track_list):
                for d_idx, det in enumerate(detections):
                    cost_matrix[t_idx, d_idx] = _iou(track.bbox, det["bbox"])

            # Hungarian algorithm (maximise IoU → minimise negative IoU)
            row_inds, col_inds = linear_sum_assignment(-cost_matrix)

            matched_track_ids = set()
            matched_det_ids = set()

            for r, c in zip(row_inds, col_inds):
                if cost_matrix[r, c] >= self.iou_threshold:
                    track_list[r].update(detections[c])
                    matched_track_ids.add(track_list[r].obj_id)
                    matched_det_ids.add(c)

            # Unmatched detections → new tracks
            for d_idx, det in enumerate(detections):
                if d_idx not in matched_det_ids:
                    self._create_track(det)

            # Unmatched tracks → increment lost counter
            for track in track_list:
                if track.obj_id not in matched_track_ids:
                    track.lost_count += 1
        else:
            # No detections this frame
            for track in track_list:
                track.lost_count += 1

        # Purge stale tracks
        stale_ids = [tid for tid, t in self.tracks.items() if t.lost_count > self.max_lost]
        for tid in stale_ids:
            del self.tracks[tid]

        return list(self.tracks.values())

    def _create_track(self, detection: dict):
        obj = TrackedObject(self._next_id, detection)
        self.tracks[self._next_id] = obj
        self._next_id += 1
