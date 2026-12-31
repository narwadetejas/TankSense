# Design Decisions Log

Key modeling and implementation choices for TankSense.

## 1. Simulator Tank-Filling Parameter (`fill_k = 0.024`)
- Household tank refill follows `fill_rate = k * sqrt(P_node / 15)` L/s per household, with morning deficits ~ N(330, 90) L and evening deficits ~ N(180, 70) L.
- At `k = 0.042`, households emptied deficits in ~1.6 hours, leaving zero active filling at the end of every window.
- Lowering the default to `fill_k = 0.024` gives morning peaks near ~40 L/s with smooth decay across 3.5 to 5 hours, where most tanks close their float valves and high-deficit or low-head windows keep 1 to 2 L/s of tail filling. That reproduces the shifting floor behaviour documented in intermittent systems.
- Damped fixed-point hydraulic iteration (3 passes plus a final exact pass) keeps mass balance error below `1e-13 L/s`.

## 2. Canonical Schema and Storage
- Single-zone inputs follow seven canonical CSV tables (`flow`, `pressure`, `schedule`, `network_nodes`, `network_edges`, `sensors`, `leak_labels`), with `src/tanksense/io/adapter_organiser.py` handling mapping from external datasets.
- Multi-zone simulation splits (`data/sim/val/`, `data/sim/test/`) are stored as Parquet tables plus `manifest.csv` for fast loading. A compact 8-zone `data/demo/` bundle is committed for cloud deployment.

## 3. Detector Selection and Calibration Scaling
- An initial run using in-sample Ridge residuals underestimated calibration variance and pushed test-set false-alarm rate to 9%.
- Replacing in-sample scaling with exact analytical leave-one-out (hat-matrix) cross-validation inside the 15-day calibration window removed that shrinkage bias and sped up evaluation.
- Validation-split comparison (`n = 30` leak, `n = 30` leak-free, `seed = 101`, target FAR <= 5%):

| Variant | Threshold (5% FAR) | Val recall @ 5% FAR | Val recall @ 1% FAR |
| --- | :---: | :---: | :---: |
| MNF baseline (frozen) | 4.521 | 36.7% | 13.3% |
| `floor_zscore` | 4.456 | 30.0% | 20.0% |
| `floor_cusum` | 25.004 | 43.3% | 30.0% |
| `variant_a_reg_cusum` | 30.568 | 46.7% | 46.7% |
| **`variant_b_resid_cusum` (selected)** | **8.109** | **70.0%** | **66.7%** |
| `variant_c_combined_cusum` | 32.291 | 46.7% | 40.0% |
| `variant_d_multisensor_cusum` | 18.845 | 66.7% | 66.7% |

- `variant_b_resid_cusum` was frozen from the validation split before running the test split. `variant_d_multisensor_cusum` finished close behind with equal 1% FAR recall (66.7%).

## 4. Test-Split Trade-Offs (Held-Out, `seed = 11`)
- **Strengths:** literal 02:00 to 04:00 AM MNF is `0.00000 L/s`; frozen-threshold recall within 10 days is `36.0%` vs `25.0%` MNF; any-day recall is `58.0%` vs `30.0%` (`97.0%` vs `60.6%` on large leaks); Top-3 localisation within 1 hop is `72.4%` vs `56.7%` naive pressure drop; medium-leak loss median APE is `17.6%` vs `21.8%`.
- **Limits:** small leaks (0.4 L/s) are hard for both methods (`5.9%` vs `0.0%` at 10 days). Test FAR drifted to `8.0%` from the 30-zone validation threshold, and at strictly equal `FAR <= 5%` on the test ROC curve MNF-in-supply-hours hits `50.0%` vs TankSense `44.0%` (TankSense leads at `FAR <= 1%` and `FAR <= 8% to 10%`).
- No thresholds or model choices were adjusted after inspecting the test split.

## 5. Localisation Equivalence on Trees
- In tree networks, an upstream node without a branching sensor between itself and a downstream sensor can share the same scaled head-loss signature (`RSS = 0`). The localiser uses exact least-squares scale fitting and reports the top 3 candidate nodes so crews inspect the full cluster.
