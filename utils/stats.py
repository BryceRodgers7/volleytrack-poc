"""
Stats utilities for volleyball tracking.

Classes
-------
SpeedTracker   - Estimates ball speed in pixels/second between frames.
HitDetector    - Detects hits by monitoring velocity direction reversals.
TrajectoryLog  - Accumulates per-frame position/speed data and formats output.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class TrajectoryPoint:
    frame_idx: int
    cx: float
    cy: float
    speed_px_s: float


class SpeedTracker:
    """
    Estimates ball speed in pixels per second.

    Compares the ball's center position between the previous frame and the
    current frame, then multiplies the pixel distance by the video frame rate.
    """

    def __init__(self, fps: float) -> None:
        self._fps = fps
        self._prev_cx: Optional[float] = None
        self._prev_cy: Optional[float] = None
        self._current_speed: float = 0.0

    def update(self, cx: float, cy: float) -> float:
        """
        Update with the current ball center and return speed in px/s.
        Returns 0.0 on the first call (no previous position to compare).
        """
        if self._prev_cx is None:
            self._prev_cx = cx
            self._prev_cy = cy
            self._current_speed = 0.0
            return 0.0

        dx = cx - self._prev_cx
        dy = cy - self._prev_cy
        distance_px = float(np.sqrt(dx * dx + dy * dy))
        self._current_speed = distance_px * self._fps

        self._prev_cx = cx
        self._prev_cy = cy
        return self._current_speed

    def reset(self) -> None:
        """Call when the tracker loses the ball so stale velocity isn't carried over."""
        self._prev_cx = None
        self._prev_cy = None
        self._current_speed = 0.0

    @property
    def current_speed(self) -> float:
        return self._current_speed


class HitDetector:
    """
    Detects volleyball hits by watching for significant velocity direction reversals.

    A "hit" is registered when the dot product of two consecutive velocity vectors
    drops below -threshold (i.e. the ball substantially reverses direction).

    Parameters
    ----------
    dot_product_threshold : float
        Magnitude of the negative dot-product required to count as a hit.
        Higher values are more conservative (fewer false positives).
        Typical range: 0.3 – 0.8 (default 0.5).
    min_speed_px_s : float
        Minimum speed in pixels/second required before hit detection is active.
        Prevents spurious hits when the ball is nearly stationary.
    """

    def __init__(
        self,
        dot_product_threshold: float = 0.5,
        min_speed_px_s: float = 20.0,
    ) -> None:
        self._threshold = dot_product_threshold
        self._min_speed = min_speed_px_s
        self._prev_vx: Optional[float] = None
        self._prev_vy: Optional[float] = None
        self._hit_count: int = 0

    def update(self, vx: float, vy: float, speed: float) -> bool:
        """
        Feed the current velocity vector (vx, vy) and scalar speed.
        Returns True if a hit is detected this frame, False otherwise.
        """
        if speed < self._min_speed or (vx == 0.0 and vy == 0.0):
            self._prev_vx = vx
            self._prev_vy = vy
            return False

        if self._prev_vx is None:
            self._prev_vx = vx
            self._prev_vy = vy
            return False

        prev_mag = float(np.sqrt(self._prev_vx ** 2 + self._prev_vy ** 2))
        curr_mag = float(np.sqrt(vx ** 2 + vy ** 2))

        if prev_mag < 1e-6 or curr_mag < 1e-6:
            self._prev_vx = vx
            self._prev_vy = vy
            return False

        # Normalised dot product
        dot = (self._prev_vx * vx + self._prev_vy * vy) / (prev_mag * curr_mag)

        self._prev_vx = vx
        self._prev_vy = vy

        if dot < -self._threshold:
            self._hit_count += 1
            return True

        return False

    def reset(self) -> None:
        self._prev_vx = None
        self._prev_vy = None

    @property
    def hit_count(self) -> int:
        return self._hit_count


class TrajectoryLog:
    """
    Accumulates per-frame (frame_idx, cx, cy, speed_px_s) tuples and
    provides formatted console output.
    """

    def __init__(self) -> None:
        self._points: list[TrajectoryPoint] = []

    def record(self, frame_idx: int, cx: float, cy: float, speed_px_s: float) -> None:
        self._points.append(TrajectoryPoint(frame_idx, cx, cy, speed_px_s))

    @property
    def points(self) -> list[TrajectoryPoint]:
        return list(self._points)

    @property
    def total_frames_tracked(self) -> int:
        return len(self._points)

    @property
    def max_speed(self) -> float:
        if not self._points:
            return 0.0
        return max(p.speed_px_s for p in self._points)

    @property
    def avg_speed(self) -> float:
        speeds = [p.speed_px_s for p in self._points if p.speed_px_s > 0]
        if not speeds:
            return 0.0
        return float(np.mean(speeds))

    def print_verbose(self) -> None:
        """Print every recorded point as a tab-separated table."""
        print(f"{'Frame':>8}  {'cx':>8}  {'cy':>8}  {'Speed (px/s)':>14}")
        print("-" * 48)
        for p in self._points:
            print(f"{p.frame_idx:>8}  {p.cx:>8.1f}  {p.cy:>8.1f}  {p.speed_px_s:>14.1f}")

    def print_summary(
        self,
        video_path: str,
        total_video_frames: int,
        hit_count: int,
    ) -> None:
        """Print the final stats summary table."""
        print("\n" + "=" * 45)
        print(" VolleyTrack Summary")
        print("=" * 45)
        print(f"  Video          : {video_path}")
        print(f"  Frames tracked : {self.total_frames_tracked} / {total_video_frames}")
        print(f"  Total hits     : {hit_count}")
        print(f"  Max speed      : {self.max_speed:.1f} px/s")
        print(f"  Avg speed      : {self.avg_speed:.1f} px/s")
        print("=" * 45 + "\n")
