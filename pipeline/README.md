# pipeline: learned heuristic search on wind-directed graphs

Scripts that produce every number, table and figure of the manuscript, from the charging-station
extracts in `../data/raw/charging_stations/`, the hospital extracts in `../data/raw/hospitals/` and the battery parameters in
`../data/processed/battery/esc_params.json` (the file deposited with the companion battery study;
`common.py` checks its SHA-256 and stops if it is a different file).

## Modelling choices

- **Cost = flight time.** With constant cruise power, the energy of each leg is a constant multiple of its flight time. The battery only converts time into state of charge (`common.to_soc`), so the search results do not depend on the power or the pack energy.
- **Full wind triangle.** The cross-wind component costs airspeed. A leg that cannot be flown against the wind has no edge.
- **Platform:** DJI M300 RTK at a cruise airspeed of 11 m/s; cruise power and pack energy from `esc_params.json`.
- **A\* with node reopening**, the standard variant for inconsistent heuristics. The variant without reopening is also measured, so that each suboptimal answer can be attributed to an inadmissible node on the optimal path or to inconsistency alone.
- **Benchmark goals** are drawn only from the test goals and from the goals never used in training or calibration.
- **Wind direction** in the meteorological convention (blowing from 210°).
- **Network inputs in time units** (h_lb/T_REF and time_s/T_REF), invariant to power and pack energy.
- **Per graph and per wind speed:** two arms, alpha_k calibrated on Ghent at 5 m/s and alpha_k recalibrated on the new graph or wind speed with calibration goals disjoint from the benchmark goals. The network sees a single wind speed in training, so the first arm measures extrapolation.
- **Split-conformal calibration** (`common.conformal_lower`): the calibrated constant is the k-th smallest score, k = floor((n+1) eps). Three units: nodes of the calibration goals (pooled), i.i.d. queries, and goals. The query score is the minimum of k*/k_pred over one optimal path, start and goal excluded; A\* with reopening is optimal on a query whenever the constant does not exceed it, so the query-level rule bounds the share of queries without an optimal answer by eps.
- **Comparison arms** (`arms.py`), on the same queries and graphs: Dijkstra, A\* with h_lb, the learned heuristic with the node-, query- and goal-level constants, the same rule without learning (k_pred = 1), an additive shift calibrated on the worst calibration node, a Gaussian head (uncalibrated quantile, and z calibrated at the node and at the query level), weighted A\*, focal search and an LHA\*-style search with a w-bounded stopping rule. On other graphs and winds the constants calibrated on Ghent at 5 m/s are also applied unchanged (transferred arms), next to the recalibrated ones.
- **DRL-BC baseline:** its step count is not comparable with A\* expansions; only its success rate and optimality are reported.

## Run order (from this folder)

```
python3 01_train.py            # checkpoint every 5 epochs (resumable)
python3 01b_train_gauss.py     # Gaussian-head baseline, same split and schedule (resumable)
python3 01c_calibrate.py       # node-, query- and goal-level calibration on Ghent
python3 02_benchmark_ghent.py  # 200 queries, all arms; includes the training of DRL-BC
python3 02b_conformal_coverage.py  # 200 calibration/test partitions per setting
python3 02c_goal_sweep.py      # goal-level calibration against the number of calibration goals
python3 03_wind_sweep.py       # 100 queries x 5 wind speeds
python3 04_multicity.py        # 5 cities at 1.5 km + Ghent over merged sites
python3 04b_hospital_scenario.py  # goals = the emergency hospitals of each city
python3 05_timing.py           # times and amortisation (record the CPU)
python3 05b_timing_arms.py     # wall-clock cost of the calibrated arms, break-even queries per goal
python3 06_infrastructure.py   # graph table, station route vs direct flight, k* decomposition
python3 07_numbers.py          # numbers.tex, the macros the manuscript reads
python3 08_figures.py          # ../figures/: the manuscript figures and the graphical abstract
```

Outputs go to `../data/processed/routing/`. Any `--tag NAME` writes separate `*_NAME` files, for quick tests.

## Requirements

numpy, pandas, scipy, networkx, torch, torch-geometric (versions in `../requirements.txt`).
