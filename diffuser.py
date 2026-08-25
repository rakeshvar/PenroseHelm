"""Continuous optimal-transport flow matching on the unit time interval."""

from __future__ import annotations

import math
import os
from pathlib import Path
import sys

import torch

PROJECT_DIR = Path(__file__).resolve().parent
SPUR_DIR = Path(
    os.environ.get("PENROSE_SPUR_PATH", PROJECT_DIR.parent / "PenroseSpur")
).resolve()
if str(SPUR_DIR) not in sys.path:
    sys.path.append(str(SPUR_DIR))

from flow_geometry import flow  # noqa: E402


class OTFlowMatcher:
    """Shortest-angle noise-to-data paths with linear or sine-biased time."""

    def __init__(self, time_schedule: str):
        if time_schedule not in {"linear", "sin"}:
            raise ValueError("time_schedule must be 'linear' or 'sin'")
        self.time_schedule = time_schedule

    def warp(self, unit_time: torch.Tensor) -> torch.Tensor:
        if self.time_schedule == "linear":
            return unit_time
        return torch.sin(unit_time * (math.pi / 2.0))

    def sample_training_times(
        self,
        batch_size: int,
        device: torch.device,
        generator: torch.Generator,
    ) -> torch.Tensor:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        unit_time = torch.rand(batch_size, device=device, generator=generator)
        return self.warp(unit_time)

    def interpolate(
        self,
        data: torch.Tensor,
        noise: torch.Tensor,
        time: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return flow(noise, data, time)

    def sampling_times(
        self,
        num_steps: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if num_steps <= 0:
            raise ValueError("num_steps must be positive")
        unit_grid = torch.linspace(0.0, 1.0, num_steps + 1, device=device, dtype=dtype)
        return self.warp(unit_grid)
