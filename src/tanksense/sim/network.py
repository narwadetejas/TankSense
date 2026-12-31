"""Random tree water distribution network builder and simplified hydraulic solver."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import networkx as nx
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TreeNetwork:
    """Directed tree rooted at node 0 (inlet) with hydraulic edge parameters."""

    n_nodes: int
    parent: np.ndarray  # shape (n_nodes,), parent[0] = -1
    order_top_down: np.ndarray  # BFS order from 0
    order_bottom_up: np.ndarray  # Reverse BFS order (leaves first)
    edge_r: np.ndarray  # shape (n_nodes,), resistance of edge (parent[i] -> i), 0 at root
    edge_length_m: np.ndarray  # shape (n_nodes,)
    edge_diameter_mm: np.ndarray  # shape (n_nodes,)
    households: np.ndarray  # shape (n_nodes,), 0 at root
    elevation_m: np.ndarray  # shape (n_nodes,)
    coords: np.ndarray  # shape (n_nodes, 2)
    sensor_nodes: np.ndarray  # selected non-inlet sensor node IDs
    sensor_ids: List[str]
    graph: nx.Graph

    def to_dataframes(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Convert network geometry and sensors to canonical DataFrames."""
        nodes_df = pd.DataFrame(
            {
                "node_id": np.arange(self.n_nodes, dtype=int),
                "x": np.round(self.coords[:, 0], 4),
                "y": np.round(self.coords[:, 1], 4),
                "elevation_m": np.round(self.elevation_m, 2),
                "households": self.households.astype(int),
            }
        )
        rows = []
        for child in range(1, self.n_nodes):
            rows.append(
                {
                    "from_node": int(self.parent[child]),
                    "to_node": int(child),
                    "length_m": round(float(self.edge_length_m[child]), 1),
                    "diameter_mm": int(self.edge_diameter_mm[child]),
                    "resistance_coeff": round(float(self.edge_r[child]), 6),
                }
            )
        edges_df = pd.DataFrame(rows)
        sensors_df = pd.DataFrame(
            {
                "sensor_id": self.sensor_ids,
                "node_id": [int(n) for n in self.sensor_nodes],
            }
        )
        return nodes_df, edges_df, sensors_df


def build_tree_from_dataframes(
    nodes_df: pd.DataFrame,
    edges_df: pd.DataFrame,
    sensors_df: pd.DataFrame,
) -> TreeNetwork:
    """Reconstruct a TreeNetwork from canonical network DataFrames."""
    nodes_sorted = nodes_df.sort_values("node_id").reset_index(drop=True)
    n_nodes = len(nodes_sorted)
    parent = np.full(n_nodes, -1, dtype=int)
    edge_r = np.zeros(n_nodes, dtype=float)
    edge_len = np.zeros(n_nodes, dtype=float)
    edge_diam = np.zeros(n_nodes, dtype=float)
    graph = nx.Graph()
    for _, row in nodes_sorted.iterrows():
        graph.add_node(int(row["node_id"]))
    for _, row in edges_df.iterrows():
        u, v = int(row["from_node"]), int(row["to_node"])
        graph.add_edge(u, v, resistance_coeff=float(row["resistance_coeff"]))

    # BFS from inlet node 0 to establish directed tree order
    order_top: List[int] = [0]
    visited = {0}
    edge_lookup = {}
    for _, row in edges_df.iterrows():
        u, v = int(row["from_node"]), int(row["to_node"])
        vals = (float(row["resistance_coeff"]), float(row["length_m"]), float(row["diameter_mm"]))
        edge_lookup[(u, v)] = vals
        edge_lookup[(v, u)] = vals

    idx = 0
    while idx < len(order_top):
        u = order_top[idx]
        idx += 1
        for v in sorted(graph.neighbors(u)):
            if v not in visited:
                visited.add(v)
                parent[v] = u
                r, length, diam = edge_lookup[(u, v)]
                edge_r[v] = r
                edge_len[v] = length
                edge_diam[v] = diam
                order_top.append(v)

    order_top_arr = np.array(order_top, dtype=int)
    order_bottom_arr = order_top_arr[::-1].copy()
    coords = nodes_sorted[["x", "y"]].to_numpy(dtype=float)
    households = nodes_sorted["households"].to_numpy(dtype=int)
    elev = nodes_sorted["elevation_m"].to_numpy(dtype=float)
    sens_sorted = sensors_df.sort_values("sensor_id")
    sensor_ids = [str(s) for s in sens_sorted["sensor_id"].tolist()]
    sensor_nodes = sens_sorted["node_id"].to_numpy(dtype=int)

    return TreeNetwork(
        n_nodes=n_nodes,
        parent=parent,
        order_top_down=order_top_arr,
        order_bottom_up=order_bottom_arr,
        edge_r=edge_r,
        edge_length_m=edge_len,
        edge_diameter_mm=edge_diam,
        households=households,
        elevation_m=elev,
        coords=coords,
        sensor_nodes=sensor_nodes,
        sensor_ids=sensor_ids,
        graph=graph,
    )


def generate_random_tree(
    rng: np.random.Generator,
    n_nodes: int = 25,
    hh_min: int = 25,
    hh_max: int = 70,
    r_min: float = 0.002,
    r_max: float = 0.005,
    n_sensors_min: int = 5,
    n_sensors_max: int = 7,
) -> TreeNetwork:
    """Generate a random rooted 25-node distribution tree with realistic branching."""
    parent = np.full(n_nodes, -1, dtype=int)
    # Attach each new node to an existing node with preference for moderate branching
    degrees = np.zeros(n_nodes, dtype=int)
    for i in range(1, n_nodes):
        # Node 0 gets 2-3 trunk feeders; deeper nodes branch naturally
        if i <= 2:
            p = 0
        else:
            candidates = np.arange(i)
            weights = np.where(degrees[:i] < 4, 1.0 / (1.0 + 0.5 * degrees[:i]), 0.15)
            weights /= weights.sum()
            p = int(rng.choice(candidates, p=weights))
        parent[i] = p
        degrees[p] += 1
        degrees[i] += 1

    edge_r = np.zeros(n_nodes, dtype=float)
    edge_len = np.zeros(n_nodes, dtype=float)
    edge_diam = np.zeros(n_nodes, dtype=float)
    graph = nx.Graph()
    graph.add_nodes_from(range(n_nodes))

    for i in range(1, n_nodes):
        p = int(parent[i])
        r = float(rng.uniform(r_min, r_max))
        edge_r[i] = r
        edge_len[i] = float(rng.uniform(120.0, 480.0))
        edge_diam[i] = float(rng.choice([100, 150, 200, 250]))
        graph.add_edge(p, i, resistance_coeff=r)

    # Hierarchical radial layout centered at node 0 for crisp map visualization
    order_top: List[int] = [0]
    visited = {0}
    depth = np.zeros(n_nodes, dtype=int)
    idx = 0
    while idx < len(order_top):
        u = order_top[idx]
        idx += 1
        for v in sorted(graph.neighbors(u)):
            if v not in visited:
                visited.add(v)
                depth[v] = depth[u] + 1
                order_top.append(v)

    pos = nx.kamada_kawai_layout(graph, scale=10.0)
    # Shift so inlet node 0 is at origin
    x0, y0 = pos[0]
    coords = np.array([[pos[i][0] - x0, pos[i][1] - y0] for i in range(n_nodes)], dtype=float)

    households = rng.integers(hh_min, hh_max + 1, size=n_nodes)
    households[0] = 0
    elevation_m = rng.uniform(0.0, 2.5, size=n_nodes)
    elevation_m[0] = 0.0

    # Place 5 to 7 pressure sensors spread across depths (favoring distinct branches)
    n_sensors = int(rng.integers(n_sensors_min, n_sensors_max + 1))
    non_inlet = np.arange(1, n_nodes)
    # Prefer depth >= 2 so sensors observe meaningful head loss
    depths_non = depth[non_inlet].astype(float)
    probs = depths_non / depths_non.sum()
    chosen_sensors = np.sort(rng.choice(non_inlet, size=n_sensors, replace=False, p=probs))
    sensor_ids = [f"S{k + 1}" for k in range(n_sensors)]

    order_top_arr = np.array(order_top, dtype=int)
    return TreeNetwork(
        n_nodes=n_nodes,
        parent=parent,
        order_top_down=order_top_arr,
        order_bottom_up=order_top_arr[::-1].copy(),
        edge_r=edge_r,
        edge_length_m=edge_len,
        edge_diameter_mm=edge_diam,
        households=households,
        elevation_m=elevation_m,
        coords=coords,
        sensor_nodes=chosen_sensors,
        sensor_ids=sensor_ids,
        graph=graph,
    )


def solve_head_and_flows(
    net: TreeNetwork,
    node_demand: np.ndarray,
    h0: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Bottom-up edge flow accumulation and top-down head loss propagation.

    Head loss on edge (parent[i] -> i) is r_i * Q_i^2.
    Returns (pressures_m, edge_flows_lps).
    """
    edge_q = node_demand.copy()
    for node in net.order_bottom_up:
        p = net.parent[node]
        if p >= 0:
            edge_q[p] += edge_q[node]

    pressures = np.empty(net.n_nodes, dtype=float)
    pressures[0] = h0
    for node in net.order_top_down[1:]:
        p = net.parent[node]
        hf = net.edge_r[node] * (edge_q[node] ** 2)
        pressures[node] = max(pressures[p] - hf, 0.5)

    return pressures, edge_q


def compute_sensitivity_matrix(
    net: TreeNetwork,
    base_node_demand: np.ndarray,
    h0: float,
    delta_q: float = 1.0,
) -> np.ndarray:
    """Compute head-loss sensitivity matrix S of shape (n_sensors, n_nodes).

    Entry S[s, j] is the change in head loss (h0 - P_sensor[s]) caused by
    injecting an extra leak flow of ``delta_q`` L/s at node j.
    """
    base_p, _ = solve_head_and_flows(net, base_node_demand, h0)
    base_hl = h0 - base_p[net.sensor_nodes]

    n_sensors = len(net.sensor_nodes)
    sens = np.zeros((n_sensors, net.n_nodes), dtype=float)
    for j in range(1, net.n_nodes):
        pert = base_node_demand.copy()
        pert[j] += delta_q
        pert_p, _ = solve_head_and_flows(net, pert, h0)
        pert_hl = h0 - pert_p[net.sensor_nodes]
        sens[:, j] = (pert_hl - base_hl) / delta_q
    return sens
