"""End-to-end intermittent water supply scenario generator.

CLI usage:
    python -m tanksense.sim.scenarios --split test --n-leak 100 --n-none 100 --seed 11
    python -m tanksense.sim.scenarios --split val --n-leak 30 --n-none 30 --seed 101
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from tanksense import (
    LEAK_START_DAY_DEFAULT,
    N1_DEFAULT,
    STEP_MINUTES,
    STEP_SECONDS,
    STEPS_PER_DAY,
)
from tanksense.io.schema import ZoneDataset
from tanksense.sim.leaks import (
    LEAK_SIZE_LPS_AT_REF,
    compute_leak_flow_lps,
    leak_coeff_from_ref_size,
    sample_background_leak_c,
)
from tanksense.sim.network import TreeNetwork, generate_random_tree, solve_head_and_flows
from tanksense.sim.tanks import compute_tank_fill_rate_lps, sample_window_deficits_l


@dataclass(frozen=True)
class SimConfig:
    """Parameters controlling one simulated intermittent-supply zone."""

    n_days: int = 40
    n_nodes: int = 25
    leak_start_day: int = LEAK_START_DAY_DEFAULT  # 1-indexed
    n1: float = N1_DEFAULT
    fill_k: float = 0.024
    direct_use_lps_per_hh: float = 0.003
    flow_noise_rel: float = 0.02
    flow_noise_abs: float = 0.05
    pressure_noise_m: float = 0.10
    noise_multiplier: float = 1.0
    missing_frac: float = 0.0
    start_date: str = "2026-01-01"


@dataclass
class SimulationOutput:
    """Canonical dataset plus exact noiseless ground-truth diagnostics for testing."""

    dataset: ZoneDataset
    network: TreeNetwork
    true_inlet_flow: np.ndarray
    true_direct_demand: np.ndarray
    true_tank_fill: np.ndarray
    true_leak_total: np.ndarray
    true_extra_leak_lps: np.ndarray
    true_extra_loss_l_per_day: float
    true_inlet_pressure: np.ndarray
    true_supply_mask: np.ndarray
    true_node_pressure_mean_calib: np.ndarray
    true_node_demand_mean_calib: np.ndarray
    true_h0_mean_calib: float
    leak_node: Optional[int]
    leak_c: float
    size_class: str


def _apply_missing(arr: np.ndarray, rng: np.random.Generator, frac: float) -> np.ndarray:
    if frac <= 0.0:
        return arr
    out = arr.astype(float, copy=True)
    mask = rng.random(size=out.shape) < frac
    out[mask] = np.nan
    return out


def simulate_zone(
    zone_id: str,
    seed: int,
    size_class: str = "none",
    config: Optional[SimConfig] = None,
) -> SimulationOutput:
    """Simulate one 40-day intermittent-supply zone with optional injected leak."""
    cfg = config or SimConfig()
    rng = np.random.default_rng(seed)

    net = generate_random_tree(rng, n_nodes=cfg.n_nodes)
    c_bg = sample_background_leak_c(rng, net.n_nodes)

    if size_class == "none":
        leak_node: Optional[int] = None
        leak_size_ref = 0.0
        leak_c = 0.0
    else:
        leak_size_ref = LEAK_SIZE_LPS_AT_REF[size_class]
        # Avoid inlet (0); pick any consumer node
        leak_node = int(rng.integers(1, net.n_nodes))
        leak_c = leak_coeff_from_ref_size(leak_size_ref, n1=cfg.n1)

    total_steps = cfg.n_days * STEPS_PER_DAY
    base_ts = pd.Timestamp(cfg.start_date)
    timestamps = pd.date_range(base_ts, periods=total_steps, freq=f"{STEP_MINUTES}min")

    true_flow = np.zeros(total_steps, dtype=float)
    true_direct = np.zeros(total_steps, dtype=float)
    true_fill = np.zeros(total_steps, dtype=float)
    true_leak_tot = np.zeros(total_steps, dtype=float)
    true_extra_leak = np.zeros(total_steps, dtype=float)
    true_inlet_p = np.zeros(total_steps, dtype=float)
    true_sensor_p = np.zeros((total_steps, len(net.sensor_nodes)), dtype=float)
    supply_mask = np.zeros(total_steps, dtype=bool)

    schedule_rows: List[Dict[str, object]] = []
    calib_pressures: List[np.ndarray] = []
    calib_demands: List[np.ndarray] = []
    calib_h0: List[float] = []

    leak_start_idx_day = cfg.leak_start_day - 1  # 0-indexed day

    for d in range(cfg.n_days):
        day_date = base_ts + pd.Timedelta(days=d)
        day_offset = d * STEPS_PER_DAY

        # Daily variations
        h0_day = 30.0 * float(rng.uniform(0.85, 1.15))
        direct_factor = float(rng.uniform(0.90, 1.10))
        direct_node = cfg.direct_use_lps_per_hh * direct_factor * net.households
        direct_node[0] = 0.0

        # Active leak coefficients for this day
        c_vec = c_bg.copy()
        leak_active_today = leak_node is not None and d >= leak_start_idx_day
        if leak_active_today and leak_node is not None:
            c_vec[leak_node] += leak_c

        # Morning ~06:00-11:00 and evening ~17:00-20:00, boundaries jittered +-20 min (4 steps)
        m_start = int(6 * 12 + rng.integers(-4, 5))
        m_end = int(11 * 12 + rng.integers(-4, 5))
        e_start = int(17 * 12 + rng.integers(-4, 5))
        e_end = int(20 * 12 + rng.integers(-4, 5))

        for is_morning, (ws, we) in ((True, (m_start, m_end)), (False, (e_start, e_end))):
            schedule_rows.append(
                {
                    "zone_id": zone_id,
                    "date": day_date.strftime("%Y-%m-%d"),
                    "window_start": timestamps[day_offset + ws],
                    "window_end": timestamps[day_offset + we],
                }
            )
            deficit = sample_window_deficits_l(rng, net.households, is_morning=is_morning)

            for s in range(ws, we):
                t = day_offset + s
                supply_mask[t] = True

                # Fixed-point hydraulic iteration (3 passes) since tank fill & leaks depend on P
                p_est = np.full(net.n_nodes, h0_day * 0.90, dtype=float)
                fill_q = np.zeros(net.n_nodes, dtype=float)
                leak_q = np.zeros(net.n_nodes, dtype=float)
                node_dem = np.zeros(net.n_nodes, dtype=float)
                edge_q = np.zeros(net.n_nodes, dtype=float)

                for _ in range(3):
                    fill_q = compute_tank_fill_rate_lps(
                        deficit, net.households, p_est, STEP_SECONDS, fill_k=cfg.fill_k
                    )
                    leak_q = compute_leak_flow_lps(c_vec, p_est, n1=cfg.n1)
                    node_dem = direct_node + fill_q + leak_q
                    node_dem[0] = 0.0
                    p_new, edge_q = solve_head_and_flows(net, node_dem, h0_day)
                    # Gentle damping for rock-solid convergence
                    p_est = 0.5 * p_est + 0.5 * p_new

                # Final exact conservation pass at converged pressure p_est
                fill_q = compute_tank_fill_rate_lps(
                    deficit, net.households, p_est, STEP_SECONDS, fill_k=cfg.fill_k
                )
                leak_q = compute_leak_flow_lps(c_vec, p_est, n1=cfg.n1)
                node_dem = direct_node + fill_q + leak_q
                node_dem[0] = 0.0
                p_final, edge_q = solve_head_and_flows(net, node_dem, h0_day)

                deficit = np.maximum(deficit - fill_q * STEP_SECONDS, 0.0)

                q_in = float(node_dem.sum())
                true_flow[t] = q_in
                true_direct[t] = float(direct_node.sum())
                true_fill[t] = float(fill_q.sum())
                true_leak_tot[t] = float(leak_q.sum())
                if leak_active_today and leak_node is not None:
                    true_extra_leak[t] = float(leak_c * (max(p_final[leak_node], 0.0) ** cfg.n1))
                true_inlet_p[t] = h0_day
                true_sensor_p[t, :] = p_final[net.sensor_nodes]

                if d < 15:
                    calib_pressures.append(p_final)
                    calib_demands.append(node_dem)
                    calib_h0.append(h0_day)

    # Compute exact true extra water loss (L/day) over post-leak days
    if leak_node is not None:
        post_mask = np.zeros(total_steps, dtype=bool)
        post_mask[leak_start_idx_day * STEPS_PER_DAY :] = True
        post_days = cfg.n_days - leak_start_idx_day
        true_extra_loss_l_per_day = float(true_extra_leak[post_mask].sum() * STEP_SECONDS / post_days)
    else:
        true_extra_loss_l_per_day = 0.0

    # Apply realistic meter noise (only flow > 0 gets multiplicative noise; zero outside supply stays ~0)
    nm = cfg.noise_multiplier
    flow_noise = rng.normal(0.0, 1.0, size=total_steps)
    obs_flow = np.where(
        supply_mask,
        np.maximum(
            0.0,
            true_flow * (1.0 + nm * cfg.flow_noise_rel * flow_noise)
            + nm * cfg.flow_noise_abs * rng.normal(0.0, 1.0, size=total_steps),
        ),
        0.0,
    )
    obs_inlet_p = np.where(
        supply_mask,
        np.maximum(0.0, true_inlet_p + nm * cfg.pressure_noise_m * rng.normal(0.0, 1.0, size=total_steps)),
        0.0,
    )
    obs_sensor_p = np.where(
        supply_mask[:, None],
        np.maximum(
            0.0,
            true_sensor_p + nm * cfg.pressure_noise_m * rng.normal(0.0, 1.0, size=true_sensor_p.shape),
        ),
        0.0,
    )

    # Optional missing data injection inside supply windows
    if cfg.missing_frac > 0.0:
        obs_flow = _apply_missing(obs_flow, rng, cfg.missing_frac)
        obs_inlet_p = _apply_missing(obs_inlet_p, rng, cfg.missing_frac)
        obs_sensor_p = _apply_missing(obs_sensor_p, rng, cfg.missing_frac)

    flow_df = pd.DataFrame(
        {
            "zone_id": zone_id,
            "timestamp": timestamps,
            "inlet_flow_lps": np.round(obs_flow, 5),
        }
    )

    # Pressure table includes INLET sensor ("INLET") + zone node sensors ("S1".."Sk")
    pres_chunks: List[pd.DataFrame] = [
        pd.DataFrame(
            {
                "zone_id": zone_id,
                "timestamp": timestamps,
                "sensor_id": "INLET",
                "pressure_m": np.round(obs_inlet_p, 4),
            }
        )
    ]
    for j, sid in enumerate(net.sensor_ids):
        pres_chunks.append(
            pd.DataFrame(
                {
                    "zone_id": zone_id,
                    "timestamp": timestamps,
                    "sensor_id": sid,
                    "pressure_m": np.round(obs_sensor_p[:, j], 4),
                }
            )
        )
    pressure_df = pd.concat(pres_chunks, ignore_index=True)

    schedule_df = pd.DataFrame(schedule_rows)
    nodes_df, edges_df, sensors_df = net.to_dataframes()

    if leak_node is not None:
        leak_start_date = (base_ts + pd.Timedelta(days=leak_start_idx_day)).strftime("%Y-%m-%d")
        leak_labels_df = pd.DataFrame(
            [
                {
                    "zone_id": zone_id,
                    "leak_id": f"{zone_id}_L1",
                    "node_id": int(leak_node),
                    "start_date": leak_start_date,
                    "size_lps_at_ref_pressure": float(leak_size_ref),
                }
            ]
        )
    else:
        leak_labels_df = pd.DataFrame(
            columns=["zone_id", "leak_id", "node_id", "start_date", "size_lps_at_ref_pressure"]
        )

    metadata: Dict[str, object] = {
        "zone_id": zone_id,
        "seed": int(seed),
        "has_leak": bool(leak_node is not None),
        "size_class": size_class,
        "leak_node": int(leak_node) if leak_node is not None else -1,
        "leak_start_day": int(cfg.leak_start_day) if leak_node is not None else -1,
        "leak_size_ref_lps": float(leak_size_ref),
        "true_extra_loss_l_per_day": round(true_extra_loss_l_per_day, 2),
        "n_sensors": len(net.sensor_ids),
        "noise_multiplier": float(cfg.noise_multiplier),
        "missing_frac": float(cfg.missing_frac),
    }

    dataset = ZoneDataset(
        zone_id=zone_id,
        flow=flow_df,
        pressure=pressure_df,
        schedule=schedule_df,
        network_nodes=nodes_df,
        network_edges=edges_df,
        sensors=sensors_df,
        leak_labels=leak_labels_df,
        metadata=metadata,
    )

    return SimulationOutput(
        dataset=dataset,
        network=net,
        true_inlet_flow=true_flow,
        true_direct_demand=true_direct,
        true_tank_fill=true_fill,
        true_leak_total=true_leak_tot,
        true_extra_leak_lps=true_extra_leak,
        true_extra_loss_l_per_day=true_extra_loss_l_per_day,
        true_inlet_pressure=true_inlet_p,
        true_supply_mask=supply_mask,
        true_node_pressure_mean_calib=np.mean(calib_pressures, axis=0),
        true_node_demand_mean_calib=np.mean(calib_demands, axis=0),
        true_h0_mean_calib=float(np.mean(calib_h0)),
        leak_node=leak_node,
        leak_c=leak_c,
        size_class=size_class,
    )


def generate_split(
    output_dir: Path,
    n_leak: int,
    n_none: int,
    seed: int,
    split_name: str = "test",
    config: Optional[SimConfig] = None,
) -> pd.DataFrame:
    """Generate a reproducible split of leak and leak-free scenarios saved as Parquet."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sizes = ["small", "medium", "large"]

    flow_parts: List[pd.DataFrame] = []
    pres_parts: List[pd.DataFrame] = []
    sch_parts: List[pd.DataFrame] = []
    node_parts: List[pd.DataFrame] = []
    edge_parts: List[pd.DataFrame] = []
    sens_parts: List[pd.DataFrame] = []
    leak_parts: List[pd.DataFrame] = []
    manifest_rows: List[Dict[str, object]] = []

    scenario_idx = 0
    # Leak-free scenarios
    for i in range(n_none):
        zid = f"{split_name.upper()}_N_{i:03d}"
        out = simulate_zone(zid, seed=seed * 10000 + scenario_idx, size_class="none", config=config)
        scenario_idx += 1
        ds = out.dataset
        flow_parts.append(ds.flow)
        pres_parts.append(ds.pressure)
        sch_parts.append(ds.schedule)
        node_parts.append(ds.network_nodes.assign(zone_id=zid))
        edge_parts.append(ds.network_edges.assign(zone_id=zid))
        sens_parts.append(ds.sensors.assign(zone_id=zid))
        if len(ds.leak_labels):
            leak_parts.append(ds.leak_labels)
        manifest_rows.append(ds.metadata)

    # Leak scenarios balanced across small / medium / large
    for i in range(n_leak):
        size_cls = sizes[i % len(sizes)]
        zid = f"{split_name.upper()}_{size_cls[0].upper()}_{i:03d}"
        out = simulate_zone(zid, seed=seed * 10000 + scenario_idx, size_class=size_cls, config=config)
        scenario_idx += 1
        ds = out.dataset
        flow_parts.append(ds.flow)
        pres_parts.append(ds.pressure)
        sch_parts.append(ds.schedule)
        node_parts.append(ds.network_nodes.assign(zone_id=zid))
        edge_parts.append(ds.network_edges.assign(zone_id=zid))
        sens_parts.append(ds.sensors.assign(zone_id=zid))
        leak_parts.append(ds.leak_labels)
        manifest_rows.append(ds.metadata)

    pd.concat(flow_parts, ignore_index=True).to_parquet(output_dir / "flow.parquet", index=False)
    pd.concat(pres_parts, ignore_index=True).to_parquet(output_dir / "pressure.parquet", index=False)
    pd.concat(sch_parts, ignore_index=True).to_parquet(output_dir / "schedule.parquet", index=False)
    pd.concat(node_parts, ignore_index=True).to_parquet(output_dir / "network_nodes.parquet", index=False)
    pd.concat(edge_parts, ignore_index=True).to_parquet(output_dir / "network_edges.parquet", index=False)
    pd.concat(sens_parts, ignore_index=True).to_parquet(output_dir / "sensors.parquet", index=False)
    if leak_parts:
        pd.concat(leak_parts, ignore_index=True).to_parquet(output_dir / "leak_labels.parquet", index=False)
    else:
        pd.DataFrame(
            columns=["zone_id", "leak_id", "node_id", "start_date", "size_lps_at_ref_pressure"]
        ).to_parquet(output_dir / "leak_labels.parquet", index=False)

    manifest = pd.DataFrame(manifest_rows)
    manifest.to_csv(output_dir / "manifest.csv", index=False)
    return manifest


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate simulated TankSense intermittent-supply scenarios.")
    parser.add_argument("--split", type=str, default="test", help="Split name (e.g., val or test).")
    parser.add_argument("--n-leak", type=int, default=100, help="Number of leak scenarios.")
    parser.add_argument("--n-none", type=int, default=100, help="Number of leak-free scenarios.")
    parser.add_argument("--seed", type=int, default=11, help="Base random seed.")
    parser.add_argument("--out-dir", type=str, default="", help="Optional output directory override.")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    out_dir = Path(args.out_dir) if args.out_dir else Path("data/sim") / args.split
    manifest = generate_split(
        output_dir=out_dir,
        n_leak=args.n_leak,
        n_none=args.n_none,
        seed=args.seed,
        split_name=args.split,
    )
    counts = manifest["size_class"].value_counts().to_dict()
    print(f"Generated {len(manifest)} scenarios in {out_dir} (counts={counts}, seed={args.seed}).")


if __name__ == "__main__":
    main()
