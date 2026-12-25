"""
physical_wrapper.py — Pluggable Physical-Drone Autonomy Wrapper for Simulation Testing.

Wrap your physical NIDAR AirMouse drone's Python navigation / SLAM / detection code
by subclassing `DroneAutonomyAdapter` and passing it into the simulation harness.
Because building a full 15m x 15m competition maze physically is impractical, this
interface feeds the exact simulated 360-degree RPLIDAR scan, onboard camera image,
odometry pose, and mission clock (up to 1800s / 30 min) into your physical code.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class SensorPacket:
    """One control-loop tick from the simulated (or physical) drone."""
    timestamp_s: float
    pose_xyz: Tuple[float, float, float]       # (x_m, y_m, z_m) in arena frame
    yaw_deg: float                             # heading in degrees
    lidar_ranges_m: List[float]                # 360 range readings in meters
    lidar_hits: List[bool]                     # whether each ray hit within max_range
    camera_bgr: Optional[object] = None        # HxWx3 uint8 BGR frame from nose camera
    confirmed_survivors: int = 0               # current confirmed count (0..6)


@dataclass
class AutonomyCommand:
    """Velocity / waypoint output returned by your physical drone code."""
    vx_mps: float = 0.0
    vy_mps: float = 0.0
    vz_mps: float = 0.0
    yaw_rate_dps: float = 0.0
    mode: str = "EXPLORING"                    # EXPLORING | IMMEDIATE_RETURN | LAND
    note: str = ""
    extra: Dict = field(default_factory=dict)


class DroneAutonomyAdapter:
    """
    Base adapter for wrapping physical AirMouse flight/mission code.
    Replace `on_step` with calls to your onboard Raspberry Pi / Jetson / Pixhawk stack.
    """

    def __init__(self, target_survivors: int = 6, max_mission_sec: float = 1800.0):
        self.target_survivors = target_survivors
        self.max_mission_sec = max_mission_sec
        self.returning = False

    def reset(self) -> None:
        self.returning = False

    def on_step(self, pkt: SensorPacket) -> AutonomyCommand:
        if pkt.confirmed_survivors >= self.target_survivors or pkt.timestamp_s >= self.max_mission_sec - 120.0:
            self.returning = True
            return AutonomyCommand(mode="IMMEDIATE_RETURN", note="6/6 survivors or time margin reached")
        return AutonomyCommand(mode="EXPLORING")
