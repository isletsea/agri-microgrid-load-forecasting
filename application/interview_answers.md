# Answering "do you have a demo / repo / core algorithm / prompts or RAG?"

What they are really asking: *can you show me a system you actually built, and can you explain it under questioning?*

You have a demo, a repo and an algorithm. You do **not** have a prompt/RAG architecture in this project, and you should not pretend you do — that is the one answer that collapses under a second question.

---

## Q1. "Do you have a demo?"

**English script**

> Yes — the repository has a self-contained demo that runs in about twenty seconds on a laptop with no GPU: `python src/demo_quick.py`. It simulates a 120-day irrigation season with deliberately degraded sensor streams — dropouts, stuck probes, negative power readings — fuses them onto a common grid, runs the physics baseline and scores it against the metered pump load. It prints the repair log so you can see exactly what the fusion layer rejected, and saves the tracking plot. The full PyTorch pipeline is a second script if you want the learning half.

**If they would rather see it than run it:** send `results/fig_demo.png` and `results/prediction_vs_actual.png` with one line of context each. Do not send the seven architecture diagrams unprompted.

---

## Q2. "Is there a code repository?"

> Yes, on GitHub: `github.com/<you>/agri-microgrid-load-forecasting`. The `docs/algorithm.md` file is the method written out with equations, and `docs/results.md` maps every number in the README to the script that produced it — including two results that came out negative, which are in `results/diagnostics/`.

**Before you send it:** run `docs/github_upload.md` checklist. An unpinned, unlicensed repo with a broken README is worse than no link.

---

## Q3. "Explain the core algorithm."

Forty-five seconds, three beats:

> **One.** The physical half turns weather into pump power: Hargreaves ET0, a crop coefficient that tracks accumulated heat rather than the calendar, a two-layer soil-water balance to get the irrigation depth, then a hydraulic-to-electrical conversion for the pump.
>
> **Two.** That physical estimate is systematically wrong in ways physics cannot see — operator behaviour, efficiency drift. A multi-task Attention-LSTM learns only that residual, with a second head predicting next-day soil moisture as a regulariser so the shared representation cannot just memorise the pump schedule.
>
> **Three.** Because the dispatch layer needs risk, not just a point forecast, I ran 50 Monte-Carlo Dropout passes to get a predictive distribution and pushed its standard deviation into the dispatch problem as a chance constraint.

Then stop talking. Let them pick the thread.

**If they pull the thread "why physics at all, why not just a bigger LSTM?"**

> Because with one season of data a large LSTM fits the season. The physical prior is what keeps the extrapolation sane when the year is hotter than anything in training, and it is what lets me explain a forecast to an operator.

---

## Q4. "What about your prompt design / RAG architecture?"

Be direct. Two honest options:

> This particular project has no LLM component — it is classical time-series forecasting plus optimization, so there is no prompt or retrieval layer to show. My LLM work is in [X], where I did [Y].

or, if you have nothing LLM-shaped to point at:

> Nothing in this project uses retrieval or prompting; it is numerical modelling end to end. If the role is LLM-centric, I would rather show you what I actually have than dress this up.

**Do not** bolt a "prompt layer" or a "RAG pipeline" onto this project. Any interviewer who asks "what did you retrieve, chunked how, and what was your recall?" will end that conversation in ninety seconds, and the credibility loss spreads to everything else you said.

---

## Q5. "Was this ever published or patented?"

If asked directly, answer plainly and move on:

> It stayed a research prototype. We wrote it up as a technical specification but did not take it further — the uncertainty layer never passed its coverage test, so it was not ready for that. The version on GitHub is the honest engineering record.

Nothing in the CV claims a filing, so this is a consistent story, not a confession.

---

## Q6. "What would you do differently?"

Have this ready; it is the question that separates people who ran a project from people who own one.

> Three things. I would replace Monte-Carlo Dropout with conformal prediction, because a chance constraint needs guaranteed coverage, not a heuristic variance. I would estimate pump health from vibration or flow rather than from the power signal, which made my correction circular. And I would train the forecaster against the dispatch cost instead of forecast error — a five percent accuracy gain that does not change the schedule is worth nothing.

---

## Red lines

| Never say | Because |
|---|---|
| "patented" / "patent pending" / "we filed" | It was not filed. One follow-up question exposes it, and the rest of your CV becomes suspect. |
| "deployed" / "used by farmers" / "in production" | The data is simulated. Say "simulated" before they ask. |
| "RAG" / "prompt engineering" for this project | There is none. Answer Q4 honestly. |
| "improved accuracy by X % over the baseline" | Your own `model_metrics.csv` has the physics-only model marginally ahead on R². Say "learns the operating residual". |
| "my professor's project" | It is your project in the way you present it; describe your own contribution and stop there. |