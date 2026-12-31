"""Unit tests for window slicing and tank-aware floor extraction."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tanksense.core.floor import find_floor
from tanksense.core.leak_index import window_leak_index
from tanksense.core.windows import slice_windows
from tanksense.sim.scenarios import simulate_zone


def test_slice_windows_respects_jittered_schedule() -> None:
    sim = simulate_zone("WIN_TEST", seed=31, size_class="none")
    windows = slice_windows(sim.dataset.flow, sim.dataset.schedule, sim.dataset.pressure)
    assert len(windows) == len(sim.dataset.schedule)
    # 40 days * 2 windows per day
    assert len(windows) == 80
    # Verify jitter exists across days
    starts = {w.scheduled_start_minute for w in windows if w.is_morning}
    assert len(starts) > 1


def test_slice_windows_infers_schedule_when_missing() -> None:
    sim = simulate_zone("INF_WIN", seed=32, size_class="none")
    empty_sch = pd.DataFrame(columns=["zone_id", "date", "window_start", "window_end"])
    windows = slice_windows(sim.dataset.flow, empty_sch, sim.dataset.pressure)
    assert len(windows) == 80


def test_find_floor_skips_initial_surge() -> None:
    sim = simulate_zone("FLR_TEST", seed=33, size_class="none")
    windows = slice_windows(sim.dataset.flow, sim.dataset.schedule, sim.dataset.pressure)
    w = windows[0]
    fl = find_floor(w, frac_start=0.3, roll=6)
    # Floor must be dramatically lower than initial tank-filling surge peak
    assert fl.q < float(np.nanmax(w.flow)) * 0.5
    assert 0.05 <= fl.saturation <= 1.0
    c_val = window_leak_index(fl)
    assert np.isfinite(c_val) and c_val > 0.0
