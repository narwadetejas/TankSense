"""Unit tests for the intermittent water supply simulator (PRD Section 12)."""

from __future__ import annotations

import numpy as np

from tanksense.sim.scenarios import SimConfig, simulate_zone


def test_mass_conservation_within_1pct() -> None:
    sim = simulate_zone("CONS_TEST", seed=123, size_class="medium")
    inlet = sim.true_inlet_flow
    out_sum = sim.true_direct_demand + sim.true_tank_fill + sim.true_leak_total
    active = inlet > 0
    rel_err = np.abs(inlet[active] - out_sum[active]) / inlet[active]
    assert float(np.max(rel_err)) < 0.01
    assert float(np.max(np.abs(inlet[~active]))) == 0.0


def test_zero_night_flow_outside_supply() -> None:
    sim = simulate_zone("NIGHT_TEST", seed=456, size_class="none")
    df = sim.dataset.flow.copy()
    night = df[(df["timestamp"].dt.hour >= 2) & (df["timestamp"].dt.hour < 4)]
    assert float(night["inlet_flow_lps"].max()) == 0.0


def test_deterministic_with_fixed_seed() -> None:
    s1 = simulate_zone("DET", seed=77, size_class="large")
    s2 = simulate_zone("DET", seed=77, size_class="large")
    assert np.allclose(s1.true_inlet_flow, s2.true_inlet_flow)
    assert s1.leak_node == s2.leak_node
    assert s1.true_extra_loss_l_per_day == s2.true_extra_loss_l_per_day


def test_missing_data_and_noise_parameters() -> None:
    cfg = SimConfig(noise_multiplier=2.5, missing_frac=0.15)
    sim = simulate_zone("NOISY", seed=99, size_class="small", config=cfg)
    miss_ratio = float(sim.dataset.flow["inlet_flow_lps"].isna().mean())
    assert 0.10 < miss_ratio < 0.20
