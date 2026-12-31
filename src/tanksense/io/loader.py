"""Loader for canonical TankSense datasets (per-split directories or single-zone folders)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from tanksense.io.schema import ZoneDataset, validate_zone


def _parse_timestamps(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    out = df.copy()
    for col in cols:
        if col in out.columns:
            out[col] = pd.to_datetime(out[col])
    return out


def load_zone_dir(zone_dir: Path, metadata: Optional[Dict[str, object]] = None) -> ZoneDataset:
    """Load a single zone folder containing canonical CSVs."""
    flow = _parse_timestamps(pd.read_csv(zone_dir / "flow.csv"), ["timestamp"])
    pressure = _parse_timestamps(pd.read_csv(zone_dir / "pressure.csv"), ["timestamp"])
    schedule = _parse_timestamps(
        pd.read_csv(zone_dir / "schedule.csv"), ["window_start", "window_end"]
    )
    schedule["date"] = pd.to_datetime(schedule["date"]).dt.date.astype(str)
    network_nodes = pd.read_csv(zone_dir / "network_nodes.csv")
    network_edges = pd.read_csv(zone_dir / "network_edges.csv")
    sensors = pd.read_csv(zone_dir / "sensors.csv")
    leak_path = zone_dir / "leak_labels.csv"
    if leak_path.exists():
        leak_labels = pd.read_csv(leak_path)
    else:
        leak_labels = pd.DataFrame(
            columns=["zone_id", "leak_id", "node_id", "start_date", "size_lps_at_ref_pressure"]
        )
    zone_id = str(flow["zone_id"].iloc[0]) if len(flow) else zone_dir.name
    meta = dict(metadata or {})
    meta_path = zone_dir / "meta.json"
    if meta_path.exists() and not meta:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    ds = ZoneDataset(
        zone_id=zone_id,
        flow=flow,
        pressure=pressure,
        schedule=schedule,
        network_nodes=network_nodes,
        network_edges=network_edges,
        sensors=sensors,
        leak_labels=leak_labels,
        metadata=meta,
    )
    validate_zone(ds)
    return ds


def load_split_index(split_dir: Path) -> pd.DataFrame:
    """Load the manifest CSV describing all scenarios in a split directory."""
    manifest_path = split_dir / "manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(f"No manifest.csv found in {split_dir}")
    return pd.read_csv(manifest_path)


def load_split(split_dir: Path, max_zones: Optional[int] = None) -> List[ZoneDataset]:
    """Load all canonical zone datasets from a split directory.

    Supports both compact Parquet multi-zone format (fast) and per-zone CSV folders.
    """
    manifest = load_split_index(split_dir)
    if max_zones is not None:
        manifest = manifest.head(max_zones)

    pq_flow = split_dir / "flow.parquet"
    if pq_flow.exists():
        flow_all = pd.read_parquet(pq_flow)
        pressure_all = pd.read_parquet(split_dir / "pressure.parquet")
        schedule_all = pd.read_parquet(split_dir / "schedule.parquet")
        nodes_all = pd.read_parquet(split_dir / "network_nodes.parquet")
        edges_all = pd.read_parquet(split_dir / "network_edges.parquet")
        sensors_all = pd.read_parquet(split_dir / "sensors.parquet")
        leaks_all = pd.read_parquet(split_dir / "leak_labels.parquet")

        flow_grp = {k: v for k, v in flow_all.groupby("zone_id", sort=False)}
        pres_grp = {k: v for k, v in pressure_all.groupby("zone_id", sort=False)}
        sch_grp = {k: v for k, v in schedule_all.groupby("zone_id", sort=False)}
        nodes_grp = {k: v for k, v in nodes_all.groupby("zone_id", sort=False)}
        edges_grp = {k: v for k, v in edges_all.groupby("zone_id", sort=False)}
        sens_grp = {k: v for k, v in sensors_all.groupby("zone_id", sort=False)}
        leak_grp = {k: v for k, v in leaks_all.groupby("zone_id", sort=False)}

        datasets: List[ZoneDataset] = []
        for row in manifest.to_dict(orient="records"):
            zid = str(row["zone_id"])
            empty_leaks = pd.DataFrame(
                columns=["zone_id", "leak_id", "node_id", "start_date", "size_lps_at_ref_pressure"]
            )
            ds = ZoneDataset(
                zone_id=zid,
                flow=flow_grp[zid].reset_index(drop=True),
                pressure=pres_grp[zid].reset_index(drop=True),
                schedule=sch_grp[zid].reset_index(drop=True),
                network_nodes=nodes_grp[zid].drop(columns=["zone_id"]).reset_index(drop=True),
                network_edges=edges_grp[zid].drop(columns=["zone_id"]).reset_index(drop=True),
                sensors=sens_grp[zid].drop(columns=["zone_id"]).reset_index(drop=True),
                leak_labels=leak_grp.get(zid, empty_leaks).reset_index(drop=True),
                metadata=row,
            )
            datasets.append(ds)
        return datasets

    # Fallback: per-zone CSV folders
    datasets = []
    for row in manifest.to_dict(orient="records"):
        zid = str(row["zone_id"])
        datasets.append(load_zone_dir(split_dir / zid, metadata=row))
    return datasets


def load_single_zone_from_split(split_dir: Path, zone_id: str) -> ZoneDataset:
    """Fast load of one zone from a split directory (used by dashboard)."""
    manifest = load_split_index(split_dir)
    row_df = manifest[manifest["zone_id"] == zone_id]
    if row_df.empty:
        raise KeyError(f"zone_id '{zone_id}' not found in {split_dir}")
    meta = row_df.iloc[0].to_dict()

    pq_flow = split_dir / "flow.parquet"
    if pq_flow.exists():
        flow = pd.read_parquet(pq_flow, filters=[("zone_id", "==", zone_id)]).reset_index(drop=True)
        pressure = pd.read_parquet(
            split_dir / "pressure.parquet", filters=[("zone_id", "==", zone_id)]
        ).reset_index(drop=True)
        schedule = pd.read_parquet(
            split_dir / "schedule.parquet", filters=[("zone_id", "==", zone_id)]
        ).reset_index(drop=True)
        nodes = (
            pd.read_parquet(split_dir / "network_nodes.parquet", filters=[("zone_id", "==", zone_id)])
            .drop(columns=["zone_id"])
            .reset_index(drop=True)
        )
        edges = (
            pd.read_parquet(split_dir / "network_edges.parquet", filters=[("zone_id", "==", zone_id)])
            .drop(columns=["zone_id"])
            .reset_index(drop=True)
        )
        sensors = (
            pd.read_parquet(split_dir / "sensors.parquet", filters=[("zone_id", "==", zone_id)])
            .drop(columns=["zone_id"])
            .reset_index(drop=True)
        )
        leaks = pd.read_parquet(
            split_dir / "leak_labels.parquet", filters=[("zone_id", "==", zone_id)]
        ).reset_index(drop=True)
        return ZoneDataset(
            zone_id=zone_id,
            flow=flow,
            pressure=pressure,
            schedule=schedule,
            network_nodes=nodes,
            network_edges=edges,
            sensors=sensors,
            leak_labels=leaks,
            metadata=meta,
        )
    return load_zone_dir(split_dir / zone_id, metadata=meta)
