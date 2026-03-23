"""
detector.py
-----------
Wraps YOLOv8 inference. Returns per-frame detections filtered to
surveillance-relevant classes: person, backpack, suitcase.
"""

from ultralytics import YOLO
import numpy as np

# COCO class IDs relevant to surveillance
RELEVANT_CLASSES = {
    0: "person",
    24: "backpack",
    28: "suitcase",
}


class Detector:
    def __init__(self, model_path: str = "yolov8n.pt", conf_threshold: float = 0.4):
        """
        Args:
            model_path: YOLOv8 model weights. 'yolov8n.pt' auto-downloads on first run.
            conf_threshold: Minimum confidence to accept a detection.
        """
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold

    def detect(self, frame: np.ndarray) -> list[dict]:
        """
        Run inference on a single BGR frame.

        Returns:
            List of dicts:
                {
                    "bbox": [x1, y1, x2, y2],   # absolute pixel coords
                    "confidence": float,
                    "class_id": int,
                    "class_name": str,
                }
        """
        results = self.model(frame, verbose=False)[0]
        detections = []

        for box in results.boxes:
            class_id = int(box.cls[0])
            if class_id not in RELEVANT_CLASSES:
                continue
            confidence = float(box.conf[0])
            if confidence < self.conf_threshold:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            detections.append({
                "bbox": [x1, y1, x2, y2],
                "confidence": confidence,
                "class_id": class_id,
                "class_name": RELEVANT_CLASSES[class_id],
            })

        return detections
