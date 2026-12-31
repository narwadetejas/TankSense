"""Unit tests for hydraulic sensitivity-matrix localisation (PRD Section 12)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tanksense.core.locate import locate_detailed
from tanksense.sim.network import (
    compute_sensitivity_matrix,
    generate_random_tree,
    solve_head_and_flows,
)


def test_localiser_recovers_noiseless_injected_leak_100pct() -> None:
    """For a noiseless leak directly on any sensor-observable node, top-1 recovers it exactly."""
    rng = np.random.default_rng(55)
    net = generate_random_tree(rng, n_nodes=25, n_sensors_min=6, n_sensors_max=6)
    _, _, sensors_df = net.to_dataframes()

    base_demand = 0.008 * net.households.astype(float)
    base_demand[0] = 0.0
    h0 = 30.0
    base_p, _ = solve_head_and_flows(net, base_demand, h0)
    base_hl = h0 - base_p[net.sensor_nodes]

    sens = compute_sensitivity_matrix(net, base_demand, h0=h0, delta_q=1.0)

    # Test every sensor node (each has a strictly unique path signature to the inlet)
    for target in net.sensor_nodes:
        leak_dem = base_demand.copy()
        leak_dem[int(target)] += 1.0
        leak_p, _ = solve_head_and_flows(net, leak_dem, h0)
        leak_hl = h0 - leak_p[net.sensor_nodes]
        diff_hl = leak_hl - base_hl

        rows = []
        for d in range(1, 26):
            rec = {"day_index": d, "date": f"2026-01-{d:02d}"}
            for j, sid in enumerate(net.sensor_ids):
                rec[sid] = float(base_hl[j] if d <= 15 else base_hl[j] + diff_hl[j])
            rows.append(rec)
        hl_df = pd.DataFrame(rows)

        res = locate_detailed(hl_df, sens, sensors_df, calib_days=15, alert_day=16)
        # On a noiseless tree, the true node must achieve near-zero residual error
        assert res.all_node_scores[int(target)] < 1e-10
        # And the top-1 match must also achieve zero residual (exact node or path-equivalent node)
        assert res.top_nodes[0][1] < 1e-10
        assert np.isclose(sum(res.all_node_conf.values()), 1.0, atol=1e-6)
