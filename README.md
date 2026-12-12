# Water–Energy Co-Optimization for Agricultural Micro-grids

**Hybrid physics–ML pump-load forecasting and dispatch prototype for an irrigated agricultural micro-grid.**

Irrigation pumping is the point where water and electricity couple: the pump schedule simultaneously determines the soil-water deficit and the electricity bill, yet the two are almost always planned by different people with different models. This project builds a prototype that plans them together — a forecast of pump electric load that a dispatch layer can actually use, with its uncertainty made explicit.

> **Status: research prototype.** Everything here runs on **simulated** data (Ningxia Hedong irrigation district climatology, synthetic sensor streams). It has not been deployed in the field. See [Limitations](#limitations) before quoting any number.

---

## Architecture

```
 ┌──────────────────────────┐   ┌──────────────────┐   ┌────────────────────┐   ┌─────────────────────┐
 │ 1. Multi-source          │   │ 2. Pump-load     │   │ 3. Water–energy    │   │ 4. Execution &      │
 │    perception & fusion   │──▶│    forecasting   │──▶│    co-optimization │──▶│    feedback learning│
 │                          │   │                  │   │                    │   │                     │
 │ soil probes (15 min)     │   │ physics baseline │   │ cost  min         │   │ execute schedule    │
 │ weather station (10 min) │   │  + Attention-LSTM│   │ water-risk min    │   │ collect real data   │
 │ pump meters (1 min)      │   │  residual        │   │ + co-benefit δ(t)  │   │ RL parameter update │
 │ tariff / forecast API    │   │ MC-Dropout → σ   │   │ chance constraint  │   │ (soft target update)│
 └──────────────────────────┘   └──────────────────┘   └────────────────────┘   └─────────────────────┘
              ▲                                                                             │
              └───────────────────── parameter correction ◀─────────────────────────────────┘
```

| Module | What it does | State in this repo |
|---|---|---|
| 1. Perception & fusion | Aligns four asynchronous streams, gates physically impossible values, repairs them, standardises units, emits a per-stream audit trail | **Implemented** — `src/data_fusion.py` |
| 2. Load forecasting | Physics baseline (ET0 → water balance → hydraulic power) plus a multi-task Attention-LSTM residual learner, with Monte-Carlo Dropout uncertainty and a pump efficiency health index (PEHI) | **Implemented** — `src/physics_model.py`, `src/hybrid_pipeline.py` |
| 3. Co-optimization | Multi-objective dispatch: operating cost + irrigation-shortage risk + a water–electricity co-benefit term, with the forecast uncertainty entering as a chance constraint | **Designed and exercised** — results in `results/optimization_*.png`; the solver source is not in this repo |
| 4. Execution & feedback | Executes the schedule, logs outcomes, updates forecaster/optimizer parameters with an off-policy actor-critic loop (experience replay + soft target updates) | **Designed**; flow chart only |

---

## Quick start

Two entry points, depending on how much you want to install.

```bash
# 1) 20-second demo — numpy / pandas / matplotlib only, no GPU, no PyTorch
pip install numpy pandas matplotlib
python src/demo_quick.py
#   -> results/fig_demo.png, results/demo_metrics.csv

# 2) full learning pipeline — PyTorch required (CPU is fine, ~2 min)
pip install -r requirements.txt
python src/hybrid_pipeline.py
#   -> outputs/: loss_curve.png, prediction_vs_actual.png, pehi_monitor.png,
#      hybrid_metrics.csv, hybrid_predictions_detail.csv
```

`demo_quick.py` simulates a 120-day season, degrades the streams on purpose (dropouts, stuck sensors, negative power readings), fuses them, runs the physics baseline and scores it against the metered load. It prints the repair log:

```
grid=6h  rows=480
  p_pump: repaired=20      t_air: repaired=3
  theta_surface: repaired=16   theta_deep: repaired=9   rain: repaired=0
```

---

## Results

### Physics baseline vs metered load (`src/demo_quick.py`, simulated season)

| Metric | Value |
|---|---|
| MAE | 4.77 kW |
| RMSE | 6.34 kW |
| R² | 0.70 |
| MAPE | 34.7 % |

The gap is structural, not noise: the baseline predicts the *recommended* irrigation depth while the simulated operator applies a different one. Learning that residual is exactly the job of the data-driven half.

### Hybrid forecaster (`src/hybrid_pipeline.py`)

| Metric | Value | Note |
|---|---|---|
| MAE | 1.74 kW | `results/hybrid_metrics.csv` |
| RMSE | 2.22 kW | |
| MAPE | 15.1 % | |
| R² | 0.984 | `results/model_metrics.csv`, normalised single-series test split |

![demo](results/fig_demo.png)

More figures: `results/prediction_vs_actual.png`, `results/hybrid_prediction_uncertainty.png`, `results/pehi_trend.png`, `results/optimization_schedule.png`.

---

## Limitations

These are reported deliberately — a prototype that hides them is not useful to anyone.

1. **Simulated data only.** Weather follows a Ningxia Hedong seasonal profile; sensor faults are injected, not observed. Absolute error figures are pipeline validation, not field accuracy.
2. **The uncertainty layer is under-calibrated.** At a nominal 95 % interval, empirical coverage was 0 % (`results/diagnostics/feasibility_analysis_results.csv`). Monte-Carlo Dropout on a small network underestimates variance; the fix is conformal prediction or a Bayesian last layer, not a bigger dropout rate.
3. **The efficiency-calibration module hurt accuracy** and is effectively disabled in the reported run: applying PEHI-based recalibration raised RMSE by roughly an order of magnitude (`results/diagnostics/calibration_metrics.csv`). Diagnosis: the health index was estimated from a power signal that already contains the efficiency loss it is supposed to detect, so the correction is circular. A vibration or flow-based health estimator would break the loop.
4. **Modules 3 and 4 are specifications, not code.** Dispatch results exist as artefacts (`results/optimization_results.csv`), but the solver itself was not retained in this repository.
5. **Metric files come from two different runs** with different normalisation; do not combine the R² from one with the MAE from the other.

---

## Repository layout

```
src/
  data_fusion.py       multi-source alignment, plausibility gating, median repair
  physics_model.py     Hargreaves ET0, dynamic Kc, two-layer water balance,
                       optimal irrigation depth, hydraulic power, PEHI
  demo_quick.py        20-second no-PyTorch demo of modules 1 + 2
  hybrid_pipeline.py   full pipeline: Attention-LSTM residual learner,
                       MC-Dropout uncertainty, efficiency calibration
legacy/
  perception_fusion_full.py   original, longer perception/simulation script
data/                  simulated sensor streams, fused dataset, pump datasets
results/               figures, metric tables, dispatch artefacts
  diagnostics/         the two negative results described above
docs/
  algorithm.md         the core method, with equations
  results.md           how each number was produced
  github_upload.md     how to publish this repo
```

## License

MIT — see `LICENSE`. Add your name before publishing.