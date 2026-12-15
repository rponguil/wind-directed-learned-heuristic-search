# Run log

Results in this folder come from three runs on the same machine.

1. **Main model.** `pipeline/01_train.py` was run once, uninterrupted and with default arguments (no `--tag`); training was not resumed from a checkpoint. It produced `gat_heuristic.pt`, which every later step uses unchanged.
2. **Calibration and comparison arms.** `01b_train_gauss.py`, `01c_calibrate.py` and steps `02` to `07` were then run in order, with default arguments, on that saved model. `01c_calibrate.py` replaces the node-level constant `alpha_k` in `train_meta.json` by the split-conformal order statistic (`alpha_k_rule`, `alpha_k_order_k`) and keeps the earlier percentile value as `alpha_k_percentile`, after asserting that it reproduces it from the saved model. The two constants differ by 6.3e-5 (0.962750 against 0.962813). Every result file of steps 02 to 07 was regenerated in this run.

3. **Extended arms and studies.** `01c_calibrate.py`, `02_benchmark_ghent.py`, `02b_conformal_coverage.py`, `03_wind_sweep.py`, `04_multicity.py`, `05b_timing_arms.py`, `02c_goal_sweep.py`, `04b_hospital_scenario.py` and `07_numbers.py` were run in that order, with default arguments, on the same two saved models. This run adds the node-level rule for the Gaussian head (`gauss_node`), the arms that reuse the Ghent constants unchanged on other wind speeds and graphs (`*_zs*`), the per-arm timing study (`timing_arms.csv`), the goal-level calibration sweep (`conformal_goal_sweep*.csv`) and the hospital scenario (`hospital_*.csv`). `05_timing.py` and `06_infrastructure.py` were not rerun, because neither their code nor their inputs changed; `timing.json`, `infrastructure.csv` and `routes_vs_direct.csv` are from run 2. Every row and column that runs 2 and 3 share is identical, except the wall-clock columns (`ms`, `ms_mean`, `*_ms`, `recal_seconds`, `recal_q_seconds`); `conformal_query_meta.json` only gains the `gauss_node_z` constants.

`07_numbers.py` was run again on 2026-12-14 after macros were added for the ranges quoted in the text; a break-even whose arm saves less than 1 % of the baseline's search time is now written `never` (one value: the point head against A* with h_lb in Berlin). No result file other than `numbers.tex` changed. `08_figures.py` writes the figures from the result files of runs 2 and 3.

The calibration line of `01_train.py` now applies the same order statistic to the same calibration ratios, so a fresh run writes the order-statistic constant directly; `01c_calibrate.py` recomputes it from the saved model in either case.

## Platform

- CPU: AMD Ryzen 5 7535HS (6 cores, 12 threads); PyTorch used 6 intra-op threads, except `05b_timing_arms.py`, which sets 1 thread
- RAM: 14 GiB
- OS: Ubuntu 24.04.5 LTS, kernel 7.0.0-38-generic, x86_64
- No GPU (CPU build of PyTorch)

## Software

| Package | Version |
|---|---|
| Python | 3.12.3 |
| torch | 2.14.0+cpu |
| torch-geometric | 2.8.0 |
| numpy | 2.4.4 |
| pandas | 3.0.2 |
| scipy | 1.17.1 |
| networkx | 3.6.1 |
| matplotlib | 3.10.9 |

These match `requirements.txt`.

## Inputs

- `data/processed/battery/esc_params.json`, SHA-256 `8942841dad4ff86047be86ed6213f2bf1d2de3d4384fdc2acd712928266e97f6`
- Cruise airspeed 11 m/s; training wind 5 m/s from 210°; pack energy 532.49 Wh (from `train_meta.json`)

## Timeline (local time, UTC−5)

| Step | Start | End | Exit code |
|---|---|---|---|
| 01_train | 2026-12-11 07:28:38 | 08:57:35 | 0 |
| 01b_train_gauss | 2026-12-12 00:07:40 | 01:50:19 | 0 |
| 01c_calibrate | 01:50:19 | 01:50:33 | 0 |
| 02_benchmark_ghent | 01:50:33 | 01:52:14 | 0 |
| 02b_conformal_coverage | 01:52:14 | 02:19:15 | 0 |
| 03_wind_sweep | 02:19:15 | 02:22:14 | 0 |
| 04_multicity | 02:22:14 | 02:33:49 | 0 |
| 05_timing | 02:33:49 | 02:35:34 | 0 |
| 06_infrastructure | 02:35:34 | 02:35:45 | 0 |
| 07_numbers | 02:35:45 | 02:35:46 | 0 |

Run 3 (2026-12-12):

| Step | Start | End | Exit code |
|---|---|---|---|
| 01c_calibrate | 16:26:40 | 16:26:54 | 0 |
| 02_benchmark_ghent | 16:26:54 | 16:28:35 | 0 |
| 02b_conformal_coverage | 16:28:35 | 17:12:09 | 0 |
| 03_wind_sweep | 17:12:09 | 17:15:12 | 0 |
| 04_multicity | 17:15:12 | 17:26:40 | 0 |
| 05b_timing_arms | 17:26:40 | 17:40:27 | 0 |
| 02c_goal_sweep | 17:40:27 | 17:42:32 | 0 |
| 04b_hospital_scenario | 17:42:32 | 17:48:17 | 0 |
| 07_numbers | 17:48:17 | 17:48:18 | 0 |

Main model: 195 epochs (early stop), 5331 s; best validation loss 0.02933. Node-level constant: `alpha_k` = 0.962750 (order statistic k = 277 of n = 27780 calibration ratios, eps = 0.01).

Gaussian-head model (`gat_gauss.pt`): 200 epochs (no early stop, not resumed from a checkpoint), 6126 s; best validation NLL -2.677; same seed (42), split and optimiser as the main model.

Query-level calibration (`conformal_query_meta.json`): 500 i.i.d. queries to the 60 calibration goals, seed 542.

## Output checksums (SHA-256)

```
ba27bd378c1023e4bc4db036b5ad2f0933a079a7cffcc11ff28845a20036ba15  gat_heuristic.pt
86e171236b46255f683068bd0b65ac152bdef44bcb46cf5542d96cb8b96b5636  gat_gauss.pt
4979062798753c05d4335f8350a9b6d1dbc292c5f25712e3214747ed44ef03ad  gauss_meta.json
9d325b186972c937f575794ca2e98f0600ac02cb3218e58ee86c6d0b118542a4  train_meta.json
892534330adbdc8e77677974d42a81b3431a3a57204a0539a98f434686eea439  conformal_query_meta.json
d42f2c3e541b13b23ac7f165adbd2787a44fdf7937d954b8c207ae71fb48eadf  bench_ghent.csv
6f5288a7e9ca7c7b667869095acf27cf3657020ea71ef3a7310edc8867dcf164  bench_ghent_summary.json
c05a62dea64c4a7f8bee9e2dfbb7b43f6ccd78319cb98c3e6efbfadba320b1e6  baselines_ghent.csv
2065c1572bba51009e4f47b406d6e842e157e302039edf82d777313f622d40bf  baselines_ghent_queries.csv
bc515f3ad27b0babd476dae7b913e7b7682548ecefe8326fcc411530d6a87af5  conformal_coverage.csv
6ca43760e6aacf251cf8d8fbf7320373f6a68ad99cef29a32d846cbff08bafa6  conformal_coverage_reps.csv
c6bb9a1320dd9fe23fbde054b40267b0837e7c3d6f4d57c4a99ef4969392a7d6  conformal_goal_sweep.csv
c5024d24b4dfc4eeba4d5fcbd244413ab4f0e33de9ccf099bd85b981c5f55221  conformal_goal_sweep_reps.csv
ccee9a3c3253b6c9bbfc52fe0d7b0fe11df6985bcbe73a15050de352216d2ae4  wind_sweep.csv
c8bdbceaba6c3d6b4a8eebdcb259c22fd17f3fc32fe835d06da71febfd6a0118  baselines_wind.csv
84c33b381a4dc6cab74ffadcb3961bdc2e7a46bbdd260f4144379df6fbfd0f92  baselines_wind_queries.csv
c36b4155004ad461e8634d619a58c027791ede9023180e54e11af1c0eadbe326  transfer.csv
55889273eff09a3913c8e3d283e1b39cbc852ba848cc52bea9762cc0ce4c66fa  baselines_multicity.csv
edf84de48ba5c0493ef88fbe238f8e6220e04b3c3a58e90fb9eef03f66035c3f  baselines_multicity_queries.csv
95d724f4c54b51686e29ebbd2d855963d2f24e637d7026390181006b65fe7fd9  calibration_multicity.json
d9dd74c96c46e32a12dce50a64570f32ed4e542e95946d39824e4e2b83ce3c48  hospital_goals.csv
40d5c207a667de780911b58b9a8731da42ad7101a0915b3d32a07ca528d3d4e8  hospital_scenario.csv
4060bef1a9d1fe27731585dbbd5418e53fad102ac852f22c82fc1e01c1e195da  hospital_scenario_reps.csv
aebeb6c72a2785a911aaf16afa279cb525423148ebc71fe1b40d6fe017073483  timing.json
0c150d3d49d0b429303531fc5d9e97648337254b723aeb07989d5c22889ba23f  timing_arms.csv
325b51185e1657fbd54d0e74eb033e9b3cd7b525a7d487f84dfe0ff4334527b4  infrastructure.csv
c19f652d724f3e5f93caf43c36aeebf7057022b0e73a4350be56e09eafea1cff  routes_vs_direct.csv
5d8462b3f47736dd95054e02dd7e532728c4ca2bc6bfceaa4b6eaf029140b9de  kstar_decomposition.json
e11297782b056ffdc2123f4b355331f659ef1abf20c4a347a66772d3f1c2754a  numbers.tex
```

Timings (`ms` columns, `timing.json`, `timing_arms.csv`, `recal_seconds`, `recal_q_seconds`) are specific to this machine. The checkpoints `train_checkpoint.pt` and `gauss_checkpoint.pt` are training caches and are not part of the release.
