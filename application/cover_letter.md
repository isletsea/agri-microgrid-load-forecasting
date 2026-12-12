# Cover letter / statement material

Three sizes. Pick by the form you are filling in.

---

## 1. One paragraph for "describe a technical project you are proud of" (≈110 words)

> The project I would point to first is a water–energy co-optimization prototype I built for an irrigated agricultural micro-grid. Irrigation pumping is where the two resources actually couple — one pump schedule sets both the soil-water deficit and the electricity bill — yet the two are normally planned by different people with different models. I implemented the perception and forecasting half end-to-end: fusing four asynchronous sensor streams, then combining a FAO-56 style water balance with a multi-task Attention-LSTM residual learner and propagating its uncertainty into a chance-constrained dispatch design. It ran on simulated seasonal data, so I treat the numbers as pipeline validation rather than field evidence. The part I would carry into a research group is the discipline of separating what the physics explains from what the model must learn.

---

## 2. Two paragraphs for a full letter (≈190 words)

> Most energy-optimization work treats a farm as an electricity consumer with a fixed load. In an irrigated district that assumption breaks: the pump is simultaneously the largest electrical load and the only tool for managing a water deficit, so the schedule has to be chosen against two objectives that are set by different people. I built a prototype around that coupling — a perception layer that aligns soil-moisture, weather, pump-meter and tariff streams, and a forecasting layer that pairs a physical water balance with an Attention-LSTM residual learner so the prediction stays interpretable at the season scale.
>
> Two things came out of it that I did not expect. First, the physics baseline was already strong, which reframed the machine-learning component as correction rather than prediction — a more useful and much harder job. Second, my uncertainty layer failed its coverage test outright, and my efficiency-calibration term turned out to be circular: it estimated pump health from the same power signal that contained the loss of health. I kept both failures in the repository with the diagnosis. That experience is why I want to work on systems where the evaluation is as hard as the modelling.

---

## 3. One sentence to drop into a motivation paragraph

> I have also built, on my own initiative, a physics–ML forecasting prototype for an irrigated micro-grid — enough to know that the interesting difficulty is not the network but deciding what the model is allowed to explain.

---

## 中文提示

- 第 1 段适合申请表里的 "project description" 框；第 2 段是两个 version 里最能体现思考深度的，适合 300 词以上的个人陈述。
- 结尾那句"想把物理能解释的部分和模型必须学的部分分开"是这篇文章的落点，写的时候不要删。
- 全篇不提专利、不提导师、不提"未完成"。讲的是你做了什么、发现了什么，这本身就是完整的叙事。
- 如果对方是纯 AI/LLM 团队，这段不能当主项目用，只能当"我也做过系统类工作"的佐证，见 `interview_answers.md`。