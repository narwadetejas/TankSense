"""Unit tests for frozen MNF baseline, organiser adapter, and canonical schema."""

from __future__ import annotations

from pathlib import Path

from tanksense.core.baseline_mnf import mnf_baseline
from tanksense.core.windows import slice_windows
from tanksense.io.adapter_organiser import adapt_organiser_csvs
from tanksense.io.loader import load_zone_dir
from tanksense.io.schema import save_canonical_tables, validate_zone
from tanksense.sim.scenarios import simulate_zone


def test_mnf_baseline_reports_zero_literal_night_flow() -> None:
    sim = simulate_zone("MNF_TEST", seed=88, size_class="large")
    wins = slice_windows(sim.dataset.flow, sim.dataset.schedule, sim.dataset.pressure)
    res = mnf_baseline(sim.dataset.flow, sim.dataset.schedule, wins, sim.dataset.sensors, thr=2.0)
    assert res.literal_night_mean_lps == 0.0
    assert len(res.daily_mnf) == 40
    assert res.top_nodes


def test_canonical_roundtrip_and_organiser_adapter(tmp_path: Path) -> None:
    sim = simulate_zone("IO_TEST", seed=77, size_class="medium")
    validate_zone(sim.dataset)

    src_dir = tmp_path / "raw_org"
    out_dir = tmp_path / "canonical"
    save_canonical_tables(
        src_dir,
        {
            "flow": sim.dataset.flow,
            "pressure": sim.dataset.pressure,
            "schedule": sim.dataset.schedule,
            "network_nodes": sim.dataset.network_nodes,
            "network_edges": sim.dataset.network_edges,
            "sensors": sim.dataset.sensors,
            "leak_labels": sim.dataset.leak_labels,
        },
    )
    adapt_organiser_csvs(src_dir, out_dir)
    loaded = load_zone_dir(out_dir)
    assert loaded.zone_id == "IO_TEST"
    assert len(loaded.flow) == len(sim.dataset.flow)
