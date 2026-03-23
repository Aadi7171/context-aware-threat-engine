"""
state_machine.py
----------------
Per-object temporal state machine. Tracks each object's history across
frames to compute velocity, dwell time, and loitering status.

This is the core temporal analysis layer that separates this system
from naive single-frame detectors.
"""

from collections import deque
import numpy as np

# Tunable constants
HISTORY_LEN = 90          # frames of centroid history to store (~3 sec at 30fps)
VELOCITY_WINDOW = 5       # frames over which to average velocity
STATIONARY_THRESH = 4.0   # px/frame below which the object is "stationary"
LOITER_FRAMES = 90        # frames of dwell before loitering flag is set (~3 sec)
CONFLICT_HISTORY_LEN = 30 # frames to remember proximity events


class ObjectState:
    """
    Tracks the temporal behavioural state of a single tracked object.
    Updated once per frame with the object's current centroid.
    """

    def __init__(self, obj_id: int):
        self.obj_id = obj_id
        self.position_history: deque[tuple[float, float]] = deque(maxlen=HISTORY_LEN)
        self.velocity_history: deque[float] = deque(maxlen=VELOCITY_WINDOW)
        self.dwell_time: int = 0          # frames spent nearly stationary
        self.is_loitering: bool = False
        self.proximity_score: float = 0.0 # updated externally by threat scorer
        self.frame_count: int = 0         # total frames this object has been tracked

    def update(self, centroid: tuple[float, float]):
        """Advance state by one frame given the new centroid."""
        self.position_history.append(centroid)
        self.frame_count += 1

        if len(self.position_history) >= 2:
            dx = self.position_history[-1][0] - self.position_history[-2][0]
            dy = self.position_history[-1][1] - self.position_history[-2][1]
            velocity = float(np.hypot(dx, dy))
        else:
            velocity = 0.0

        self.velocity_history.append(velocity)

        # Update dwell time
        if velocity < STATIONARY_THRESH:
            self.dwell_time += 1
        else:
            # Moving — decay dwell time but don't reset fully (smooth behaviour)
            self.dwell_time = max(0, self.dwell_time - 3)

        self.is_loitering = self.dwell_time >= LOITER_FRAMES

    @property
    def current_velocity(self) -> float:
        """Smoothed velocity over the last VELOCITY_WINDOW frames (px/frame)."""
        if not self.velocity_history:
            return 0.0
        return float(np.mean(self.velocity_history))

    @property
    def velocity_spike(self) -> bool:
        """True if the object recently accelerated sharply after being stationary."""
        if len(self.velocity_history) < VELOCITY_WINDOW:
            return False
        recent = list(self.velocity_history)
        # Compare first half vs second half of the window
        mid = len(recent) // 2
        avg_before = np.mean(recent[:mid])
        avg_after = np.mean(recent[mid:])
        return bool(avg_before < STATIONARY_THRESH and avg_after > STATIONARY_THRESH * 3)

    @property
    def trail(self) -> list[tuple[float, float]]:
        """Last N centroids for drawing the trajectory trail."""
        return list(self.position_history)[-30:]


class StateMachineRegistry:
    """
    Manages ObjectState instances for all currently tracked objects.
    Automatically creates / prunes states to mirror the tracker's output.
    """

    def __init__(self):
        self._states: dict[int, ObjectState] = {}

    def update(self, active_ids: list[int], centroids: dict[int, tuple]) -> dict[int, ObjectState]:
        """
        Sync states with currently tracked objects and advance each state.

        Args:
            active_ids:  List of object IDs from the tracker.
            centroids:   {obj_id: (cx, cy)} mapping.

        Returns:
            Dict of {obj_id: ObjectState} for all active objects.
        """
        active_set = set(active_ids)

        # Prune states for objects no longer tracked
        stale = [oid for oid in self._states if oid not in active_set]
        for oid in stale:
            del self._states[oid]

        # Create new states and advance all
        for oid in active_ids:
            if oid not in self._states:
                self._states[oid] = ObjectState(oid)
            self._states[oid].update(centroids[oid])

        return self._states
