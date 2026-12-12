# CV entries

Copy one version. Replace `Sep–Nov 2025` with your real dates and `Ningxia` only if you are comfortable naming the site; "a 1.5 ha irrigated plot" is safer and just as concrete.

---

## Version A — three bullets (recommended for a one-page CV)

**Hybrid Physics–ML Pump-Load Forecasting for an Agricultural Micro-grid**  ·  Independent research project  ·  Sep–Nov 2025
*Python, PyTorch, pandas, NumPy*

- Built a four-module prototype (multi-source perception → pump-load forecasting → water–energy co-optimization → reinforcement-learning feedback) for an irrigated micro-grid, implementing the perception and forecasting modules end-to-end and specifying the dispatch layers.
- Designed a physics–data hybrid forecaster: Hargreaves ET0 with a dynamic crop coefficient and a two-layer soil-water balance produce a physical baseline, and a multi-task Attention-LSTM learns the residual; reached **MAE 1.74 kW / MAPE 15.1 %** on a simulated full-season dataset.
- Fused four asynchronous sensor streams (15-min soil probes, 10-min weather, 1-min pump meters, hourly tariff API) onto a common time grid with physical-plausibility gating and sliding-median repair, emitting a per-stream audit trail; documented two negative results — an under-calibrated uncertainty layer and a circular efficiency-correction term — with root-cause analysis.

---

## Version B — two lines (for a dense CV or a slide)

**Hybrid Physics–ML Pump-Load Forecasting for an Agricultural Micro-grid** · Independent research project · Sep–Nov 2025
Modelled irrigation as a coupled water–energy problem: physics-based water balance plus a multi-task Attention-LSTM residual learner, with Monte-Carlo Dropout uncertainty feeding a chance-constrained dispatch design (MAE 1.74 kW, MAPE 15.1 % on simulated data).

---

## Version C — five bullets (only if the role is research-heavy)

**Hybrid Physics–ML Pump-Load Forecasting for an Agricultural Micro-grid** · Independent research project · Sep–Nov 2025
*Python, PyTorch, pandas, NumPy, Matplotlib*

- Framed irrigation pumping as a joint water-and-electricity scheduling problem, where the pump schedule sets both the soil-water deficit and the tariff exposure.
- Implemented the perception layer: alignment of four streams at 1-min to hourly resolution, plausibility-window gating, sliding-median repair, unit standardisation, per-stream quality scoring.
- Implemented the forecasting layer: Hargreaves ET0 → dynamic-Kc two-layer water balance → hydraulic power conversion as the physical prior; additive-attention LSTM with two heads (residual load, soil moisture) trained on a Huber loss.
- Quantified forecast uncertainty with 50-pass Monte-Carlo Dropout and propagated it into the dispatch formulation as a chance constraint; adapted the water–electricity co-benefit weight to battery state of charge.
- Wrote a 20-page technical specification with seven architecture, data-flow and control-loop diagrams; published the runnable prototype with reproducible metrics.

---

## Skills line (append to your skills section)

> **Modelling:** physics-informed time-series forecasting, LSTM/attention architectures, Monte-Carlo uncertainty, multi-objective optimization, sensor fusion
> **Tools:** Python (PyTorch, pandas, NumPy, Matplotlib), Git

---

## 中文提示

- 三条版最稳，一条讲系统、一条讲方法、一条讲工程细节和反思。第二条的数字是全篇唯一的量化点，务必保留。
- 不要写 "patent"、"patent pending"、"filed" 任何字样。也不要写 "deployed"、"in production"、"used by farmers"——数据是仿真的，一旦被追问就崩。
- "specified the dispatch layers"（完成了设计、未写代码）这种表述比写 "built" 安全，且不失分：审查者看重你是否清楚自己做了哪一段。
- 第三条里的"两处负面结果"是加分项，不是减分项。很多本科生写项目只写成功，主动写失败原因在面试里非常占优势。
- 如果对方明确要"AI/LLM 项目"，这条不够，别硬套；见 `interview_answers.md` 里的处理方式。