# Calibrating learned search heuristics for emergency drone routing under wind and city shift

Code and processed data for the manuscript submitted to *Transportation Research Part C: Emerging Technologies* (Elsevier).

A drone flies between EV charging stations of five European cities. Wind makes each leg's flight time depend on its direction, so the routing graph is directed. A graph-attention network, with a point or a Gaussian output head, predicts for every node the ratio between the true cost-to-go and an admissible wind lower bound. The learned heuristic is calibrated by split-conformal prediction at three levels: per node, per query and per goal. With the query-level score, the calibrated constant bounds the share of queries for which A\* with node reopening returns a non-optimal route. The constants are recalibrated, without retraining, for each new city and wind speed.

> **Status:** the manuscript has been submitted for review. This repository contains the code
> and the processed results only; the manuscript sources and PDF are not included.

## Layout

```
pipeline/          the pipeline, steps 01-08 and arms.py (see pipeline/README.md)
scripts/           refresh_checksums.py, which maintains CHECKSUMS.sha256
data/raw/          charging-station extracts (see data/raw/README.md)
data/processed/    battery/esc_params.json (shared input) and routing/ (every result)
figures/           the manuscript figures and the graphical abstract, written by pipeline/08_figures.py
```

`data/processed/routing/gat_heuristic.pt` is the trained network reported in the paper, and
`data/processed/routing/RUN_LOG.md` records the machine, the versions, the run times and the
SHA-256 of every output. The training checkpoint is regenerable and is not tracked.

## Reproducing the results

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd pipeline
python3 01_train.py && python3 01b_train_gauss.py && python3 01c_calibrate.py \
  && python3 02_benchmark_ghent.py && python3 02b_conformal_coverage.py && python3 02c_goal_sweep.py \
  && python3 03_wind_sweep.py && python3 04_multicity.py && python3 04b_hospital_scenario.py \
  && python3 05_timing.py && python3 05b_timing_arms.py && python3 06_infrastructure.py && python3 07_numbers.py \
  && python3 08_figures.py
```

On a 6-core laptop CPU, training takes about 90 minutes (`01_train.py`) and 105 minutes
(`01b_train_gauss.py`), the coverage study (`02b_conformal_coverage.py`) about 45 minutes, and
the remaining steps about 40 minutes together. Wall-clock times in `timing.json`, `timing_arms.csv` and `bench_ghent.csv`
depend on the machine; `05b_timing_arms.py` runs PyTorch on a single thread.

## Shared artefact

`data/processed/battery/esc_params.json` is produced by the companion battery study and
consumed here (cruise power and pack energy). `SHARED_ARTIFACTS.md` records its SHA-256, and
`pipeline/common.py` refuses to run with a different file.

## Data sources and licences

The charging-station extracts are © OpenStreetMap contributors, ODbL 1.0. The code is released
under the MIT licence (`LICENSE`); the processed data produced by it are released under CC BY 4.0.

## Citation

See `CITATION.cff`. Please cite the article, not only the repository.
