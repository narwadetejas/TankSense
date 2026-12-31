"""Adapter template for converting organiser-provided CSVs into the canonical TankSense schema."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from tanksense.io.schema import save_canonical_tables


def adapt_organiser_csvs(
    source_dir: Path,
    output_dir: Path,
    column_maps: Optional[Dict[str, Dict[str, str]]] = None,
    zone_id_default: str = "ORG_Z01",
) -> Path:
    """Convert organiser CSV files into canonical TankSense CSV files.

    Parameters
    ----------
    source_dir:
        Directory containing organiser-supplied CSV files.
    output_dir:
        Destination folder for canonical CSVs.
    column_maps:
        Optional dict mapping canonical table name -> {organiser_col: canonical_col}.
    zone_id_default:
        Assigned when the organiser files omit zone_id.
    """
    maps = column_maps or {}
    expected_files = [
        "flow",
        "pressure",
        "schedule",
        "network_nodes",
        "network_edges",
        "sensors",
        "leak_labels",
    ]
    tables: Dict[str, pd.DataFrame] = {}
    for name in expected_files:
        src = source_dir / f"{name}.csv"
        if not src.exists():
            if name == "leak_labels":
                tables[name] = pd.DataFrame(
                    columns=[
                        "zone_id",
                        "leak_id",
                        "node_id",
                        "start_date",
                        "size_lps_at_ref_pressure",
                    ]
                )
                continue
            raise FileNotFoundError(
                f"Expected organiser file '{src}' not found. "
                "Update column_maps/filenames in adapter_organiser.py once organiser data is released."
            )
        df = pd.read_csv(src)
        if name in maps:
            df = df.rename(columns=maps[name])
        if name in {"flow", "pressure", "schedule", "leak_labels"} and "zone_id" not in df.columns:
            df["zone_id"] = zone_id_default
        tables[name] = df

    save_canonical_tables(output_dir, tables)
    return output_dir
