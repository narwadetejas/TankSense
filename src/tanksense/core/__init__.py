"""Core TankSense algorithms."""

from tanksense.core.baseline_mnf import BaselineResult, mnf_baseline
from tanksense.core.detect import Alert, detect
from tanksense.core.floor import Floor, find_floor
from tanksense.core.leak_index import leak_index
from tanksense.core.locate import locate, locate_detailed
from tanksense.core.loss import estimate_loss
from tanksense.core.pipeline import ZoneAnalysis, analyze_zone
from tanksense.core.windows import Window, slice_windows

__all__ = [
    "Alert",
    "BaselineResult",
    "Floor",
    "Window",
    "ZoneAnalysis",
    "analyze_zone",
    "detect",
    "estimate_loss",
    "find_floor",
    "leak_index",
    "locate",
    "locate_detailed",
    "mnf_baseline",
    "slice_windows",
]
