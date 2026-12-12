# Core algorithm

Two components actually compute something: the **physics baseline** and its **learned correction**. Everything else is plumbing around them.

---

## 1. Physics baseline: from weather to pump power

### 1.1 Reference evapotranspiration (Hargreaves)

Radiation-based, so it needs only temperature extremes — the only variables a low-cost farm weather station reliably provides:

\[
ET_0 = 0.0023\,(T_{mean}+17.8)\sqrt{T_{max}-T_{min}}\;R_a
\]

with extraterrestrial radiation from FAO-56:

\[
R_a=\frac{24\cdot60}{\pi}\,0.0820\,d_r\left[\omega_s\sin\varphi\sin\delta+\cos\varphi\cos\delta\sin\omega_s\right]
\]

\[
\delta=0.409\sin\!\left(\frac{2\pi J}{365}-1.39\right),\quad
d_r=1+0.033\cos\!\left(\frac{2\pi J}{365}\right),\quad
\omega_s=\arccos(-\tan\varphi\tan\delta)
\]

### 1.2 Dynamic crop coefficient

A static tabulated \(K_c\) cannot follow a season that is running hot or cold. Coupling it to accumulated growing degree days makes the coefficient respond to the actual thermal trajectory:

\[
K_c(t)=K_{c,base}+\beta\sin\!\left(\frac{2\pi(t-t_{plant})}{T_{growth}}\right)+\gamma\,GDD(t),
\qquad GDD(t)=\sum_{\tau\le t}\max(0,\,T_{mean,\tau}-10)
\]

### 1.3 Two-layer soil water balance

A single bucket cannot distinguish "wet surface, dry root zone" from the reverse, and that distinction is what drives irrigation decisions:

\[
\theta_s(t)=\theta_s(t-1)+\frac{R(t)-0.7\,ET_c(t)}{D_r},\qquad
\theta_d(t)=\theta_d(t-1)+\lambda\max\!\big(0,\theta_s(t-1)-\theta_{fc}\big)-\kappa
\]

\[
\Delta SWC(t)=\big[\theta_s(t)-\theta_s(t-1)+\theta_d(t)-\theta_d(t-1)\big]\cdot D_r
\]

\[
W_{req}(t)=\max\big(0,\;K_c(t)ET_0(t)-R(t)+\Delta SWC(t)\big)
\]

### 1.4 Recommended irrigation depth

Rather than irrigating \(W_{req}\) blindly, pick the depth that drives both layers to their agronomic optimum:

\[
W^*(t)=\arg\min_{W}\;\big(\theta_s^{opt}-\theta_s^{pred}(W)\big)^2
+\mu\big(\theta_d^{opt}-\theta_d^{pred}(W)\big)^2
+0.1\left(\frac{W-W_{req}}{W_{req}}\right)^2
\]

solved by a 60-point local search on \(W_{req}\pm15\) mm — a convex-enough, one-dimensional problem where a gradient method buys nothing.

### 1.5 Hydraulic → electrical conversion

\[
P_{phys}(t)=\frac{\rho g H\,W^*(t)\cdot10^{-3}\,A}{3.6\times10^{6}\,\eta(t)}
\]

and the pump efficiency is *not* constant. Estimating it from the meter itself gives the **Pump Efficiency Health Index**:

\[
PEHI(t)=\frac{\eta_{actual}(t)}{\eta_{rated}},\qquad
\eta_{actual}=\frac{\rho g H\,Q(t)}{P_{measured}(t)}
\]

---

## 2. Learned correction: multi-task Attention-LSTM

The physics model has a systematic, non-random error: operator behaviour, efficiency drift it cannot see, and unmodelled heat stress. That is the only thing the network is asked to learn.

\[
P_{pred}(t)=\underbrace{P_{phys}(t)}_{\text{physics}}+\underbrace{f_\theta\big(x_{t-k:t}\big)}_{\text{residual}}
\]

**Architecture.** Input window \(k=7\) days of \([\theta_s,\theta_d,ET_0,R,T,K_c,GDD,PEHI]\), LSTM (hidden 64) with additive attention over the hidden states, two heads:

- **head A** — residual correction \(P_{corr}(t)\), scaled by a learnable \(\sigma\)
- **head B** — auxiliary soil-moisture target \(\theta_s(t)\)

Head B exists because it regularises the shared trunk: a representation that can predict tomorrow's soil moisture is less likely to have memorised the training season's pump schedule. Loss:

\[
\mathcal{L}=\text{Huber}\big(P_{corr},\hat{P}_{corr}\big)+\alpha_1\mathcal{L}_{\theta}+\alpha_2\|\theta\|_2^2
\]

**Uncertainty.** Monte-Carlo Dropout, \(M=50\) stochastic forward passes at inference:

\[
\bar{P}(t)=\frac1M\sum_{m=1}^{M}P^{(m)}(t),\qquad
\sigma_P(t)=\sqrt{\frac1M\sum_{m=1}^{M}\big(P^{(m)}(t)-\bar{P}(t)\big)^2}
\]

This gives a distribution, not an interval guarantee — see the coverage failure documented in `results.md`.

---

## 3. Dispatch layer (specified, not in this repo)

\[
\min\;\big[F_{cost}+F_{risk}-\omega\textstyle\sum_t\delta(t)\big]
\]

with the **water–electricity co-benefit index**

\[
\delta(t)=\left[\frac{P_{PV}(t)}{P_{PV}(t)+P_{buy}(t)+\varepsilon}\right]\cdot\left[\frac{W_{pump}(t)}{W_{avg}}\right]
\]

i.e. how much of the pumping energy is self-supplied, weighted by how much water actually moved. Uncertainty enters as a chance constraint:

\[
\Pr\big(|P_{pump}(t)-P_{pred}(t)|\le\kappa\,\sigma_P(t)\big)\ge 1-\epsilon
\]

and the weight \(\omega\) is adapted to storage state, \(\omega=\omega_{base}+k(SOC-SOC_{mid})\), so co-benefit is not chased when the battery is nearly empty.

---

## 4. What I would change

1. **Uncertainty:** replace MC-Dropout with conformal prediction — distribution-free coverage on a held-out calibration set, which is what the chance constraint actually needs.
2. **Health index:** estimate PEHI from vibration or flow, not from the power signal that contains the loss.
3. **Optimiser:** the objective is a small MILP (pump on/off × tariff blocks × SOC dynamics); a heuristic cannot certify optimality.
4. **Coupling:** train the forecaster with the dispatch cost in the loss, instead of a pure forecast error. A 5 % accuracy gain that does not change the schedule is worth nothing.