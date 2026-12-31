"""Canonical schema validation and CSV I/O for TankSense."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import pandas as pd

CANONICAL_COLUMNS: Dict[str, List[str]] = {
    "flow": ["zone_id", "timestamp", "inlet_flow_lps"],
    "pressure": ["zone_id", "timestamp", "sensor_id", "pressure_m"],
    "schedule": ["zone_id", "date", "window_start", "window_end"],
    "network_nodes": ["node_id", "x", "y", "elevation_m", "households"],
    "network_edges": ["from_node", "to_node", "length_m", "diameter_mm", "resistance_coeff"],
    "sensors": ["sensor_id", "node_id"],
    "leak_labels": ["zone_id", "leak_id", "node_id", "start_date", "size_lps_at_ref_pressure"],
}


@dataclass(frozen=True)
class ZoneDataset:
    """In-memory canonical representation of a zone (one scenario)."""

    zone_id: str
    flow: pd.DataFrame
    pressure: pd.DataFrame
    schedule: pd.DataFrame
    network_nodes: pd.DataFrame
    network_edges: pd.DataFrame
    sensors: pd.DataFrame
    leak_labels: pd.DataFrame
    metadata: Dict[str, object]

    @property
    def has_leak(self) -> bool:
        return len(self.leak_labels) > 0

    @property
    def leak_size_class(self) -> str:
        return str(self.metadata.get("size_class", "none" if not self.has_leak else "unknown"))


def validate_table(name: str, df: pd.DataFrame) -> pd.DataFrame:
    """Verify required columns exist for a canonical table."""
    required = CANONICAL_COLUMNS[name]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Table '{name}' missing canonical columns: {missing}")
    return df


def validate_zone(dataset: ZoneDataset) -> None:
    """Validate all canonical tables in a ZoneDataset."""
    validate_table("flow", dataset.flow)
    validate_table("pressure", dataset.pressure)
    validate_table("schedule", dataset.schedule)
    validate_table("network_nodes", dataset.network_nodes)
    validate_table("network_edges", dataset.network_edges)
    validate_table("sensors", dataset.sensors)
    validate_table("leak_labels", dataset.leak_labels)


def save_canonical_tables(base_dir: Path, tables: Dict[str, pd.DataFrame]) -> None:
    """Write canonical DataFrames to CSV inside base_dir."""
    base_dir.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        if name in CANONICAL_COLUMNS:
            validate_table(name, df)
        df.to_csv(base_dir / f"{name}.csv", index=False)
