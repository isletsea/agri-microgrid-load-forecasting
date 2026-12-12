# How each number was produced

Every figure in the README traces to a file in this repository. This page says which script produced which file, so nobody has to guess.

| Artefact | Produced by | Data | What it measures |
|---|---|---|---|
| `results/demo_metrics.csv` | `src/demo_quick.py` | simulated 120-day season | physics baseline vs metered load |
| `results/fig_demo.png` | `src/demo_quick.py` | same | load tracking + soil moisture response |
| `results/hybrid_metrics.csv` | `src/hybrid_pipeline.py` | generated 365-day dataset, 7-day windows | hybrid forecaster error in kW |
| `results/model_metrics.csv` | `src/hybrid_pipeline.py` | normalised test split | hybrid vs physics-only, R² and coverage |
| `results/prediction_vs_actual.png` | `src/hybrid_pipeline.py` | test split | visual fit |
| `results/hybrid_prediction_uncertainty.png` | `src/hybrid_pipeline.py` | MC-Dropout, M = 50 | uncertainty band vs realised load |
| `results/pehi_trend.png`, `pehi_monitor.png` | `src/hybrid_pipeline.py` | seasonal efficiency drift | health index trajectory |
| `results/optimization_schedule.png`, `cost_risk_analysis.png`, `optimization_results.csv` | dispatch experiment (solver not retained) | forecast + tariff | schedule shape, cost–risk trade-off |
| `results/diagnostics/*.csv` | evaluation harness | test split | the two negative results below |

## The headline numbers, with their exact caveats

**Hybrid forecaster, `hybrid_metrics.csv`** — MAE 1.74 kW, RMSE 2.22 kW, MAPE 15.06 %. This is the run on the generated 365-day kW-scale dataset with 7-day input windows; held-out tail of the series, single seed.

**Normalised evaluation, `model_metrics.csv`** — hybrid R² 0.984, physics-only R² 0.987. Read that carefully: **the physics-only model scores marginally better on R²** (0.987 vs 0.984) in this run, and the hybrid model's advantage is in the residual distribution, not the aggregate R². Any claim of the form "the network improved the baseline" needs a paired test on the same split, which was not run.

**Coverage = 0.0.** At a nominal 95 % interval, essentially no realised value fell inside the MC-Dropout band. The band is far too narrow — dropout on a 64-unit LSTM underestimates epistemic variance. This is why `feasibility_analysis_results.csv` grades the prototype "not feasible without major revision" on the uncertainty axis (score 0/100) even though the accuracy axis scores 49/100.

**Calibration degradation, `calibration_metrics.csv`** — RMSE before 0.0017 → after 0.0125, i.e. the PEHI-based efficiency recalibration made the forecast roughly 7× worse. The cause is circularity: PEHI is derived from the measured power, which already contains the efficiency loss, so "correcting" the forecast with it subtracts the signal twice. Reported here rather than silently switched off.

## What I would tell an interviewer

> "The forecaster tracks the season and reaches ~15 % MAPE on simulated data. The physics-only baseline is already strong, so the honest framing is that the network learns the operating residual, not that it beats physics outright. My uncertainty layer failed coverage testing outright, and my efficiency calibration made things worse — both are in `results/diagnostics/` because I would rather show the failure than a cherry-picked table."

That answer is stronger than an inflated one, and it is the only version that survives a follow-up question.