"""
threat_scorer.py
----------------
Aggregates temporal state metrics into a normalised 0-100 threat score
and a categorical threat level.

Scoring weights:
  Dwell time   40%  — loitering is the primary threat signal
  Proximity    35%  — two people in conflict-range is high severity
  Velocity spike 25% — sudden movement after loitering = escalation

All weights are exposed as class attributes for easy tuning / demo.
"""

import numpy as np
from state_machine import ObjectState, LOITER_FRAMES

# Configurable weight constants
W_DWELL = 0.40
W_PROXIMITY = 0.35
W_VELOCITY_SPIKE = 0.25

# Proximity parameters
PROXIMITY_CONFLICT_PX = 120  # pixel distance below which two people are "in conflict range"

# Threat level thresholds (0-100 score)
LEVEL_LOW = 25
LEVEL_MEDIUM = 50
LEVEL_HIGH = 72
# Above HIGH → CRITICAL


def _dwell_score(state: ObjectState) -> float:
    """
    Returns 0-1. Rises linearly once the object has been loitering,
    clamped at 1.0 after 3x the loiter threshold.
    """
    if state.dwell_time <= 0:
        return 0.0
    ratio = state.dwell_time / LOITER_FRAMES
    return float(min(ratio, 1.0))


def _proximity_score(state: ObjectState) -> float:
    """
    Returns the pre-computed proximity score (0-1) set by the scorer externally.
    """
    return float(min(state.proximity_score, 1.0))


def _velocity_spike_score(state: ObjectState) -> float:
    """
    Binary signal: 1.0 if a velocity spike is detected (loitering → sudden movement),
    0.0 otherwise. Represents potential conflict escalation.
    """
    return 1.0 if state.velocity_spike else 0.0


class ThreatScorer:
    def score_all(
        self,
        states: dict[int, ObjectState],
    ) -> dict[int, dict]:
        """
        Compute proximity between all object pairs, then score each object.

        Args:
            states: {obj_id: ObjectState}

        Returns:
            {obj_id: {"score": float, "level": str, "dwell": float,
                       "velocity": float, "proximity": float}}
        """
        # --- Step 1: compute pair-wise proximity and assign to states ---
        obj_ids = list(states.keys())
        for oid in obj_ids:
            states[oid].proximity_score = 0.0  # reset

        if len(obj_ids) >= 2:
            positions = {oid: np.array(states[oid].position_history[-1])
                         for oid in obj_ids
                         if states[oid].position_history}

            for i, oid_a in enumerate(obj_ids):
                for oid_b in obj_ids[i + 1:]:
                    if oid_a not in positions or oid_b not in positions:
                        continue
                    dist = float(np.linalg.norm(positions[oid_a] - positions[oid_b]))
                    # Proximity score: 1.0 at 0px, 0.0 at or beyond PROXIMITY_CONFLICT_PX
                    prox = max(0.0, 1.0 - dist / PROXIMITY_CONFLICT_PX)
                    # Assign to both participants
                    states[oid_a].proximity_score = max(states[oid_a].proximity_score, prox)
                    states[oid_b].proximity_score = max(states[oid_b].proximity_score, prox)

        # --- Step 2: compute weighted threat score for each object ---
        results = {}
        for oid, state in states.items():
            d = _dwell_score(state)
            p = _proximity_score(state)
            v = _velocity_spike_score(state)

            raw = W_DWELL * d + W_PROXIMITY * p + W_VELOCITY_SPIKE * v
            score = round(raw * 100, 1)

            if score >= LEVEL_HIGH:
                level = "CRITICAL" if score >= 85 else "HIGH"
            elif score >= LEVEL_MEDIUM:
                level = "MEDIUM"
            elif score >= LEVEL_LOW:
                level = "LOW"
            else:
                level = "SAFE"

            results[oid] = {
                "score": score,
                "level": level,
                "dwell": round(d * 100, 1),
                "velocity": round(state.current_velocity, 1),
                "proximity": round(p * 100, 1),
                "is_loitering": state.is_loitering,
            }

        return results
