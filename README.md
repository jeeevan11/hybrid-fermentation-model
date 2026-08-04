# Hybrid fermentation model — physics + a residual network

A small, fully reproducible study of **hybrid bioprocess modelling**: fit a textbook growth
law, measure exactly where it is wrong, and train a neural network on that error alone —
leaving conservation laws in charge of what is physically possible.

**[▶ Live interactive demo](https://jeeevan11.github.io/hybrid-fermentation-model/)** — real
trajectories, drag to change the held-out batch.

Synthetic data throughout. Every number below is produced by the two scripts in this repo, and
the numbers that go against the method are reported alongside the ones that support it.

```bash
pip install -r requirements.txt
python hybrid_fermentation_demo.py                    # narrated walkthrough + figures 1–2
python benchmark.py                                   # 3-way benchmark, ablations, results.json
python hybrid_fermentation_demo.py --check-seeds 9    # reseed robustness
```

---

## The setup

| | |
|---|---|
| **"Reality"** | Haldane kinetics — `μ = μmax·S / (Ks + S + S²/Ki)`. Growth is throttled when substrate is scarce **and** when it is abundant enough to inhibit. The curve humps: there is an optimum. |
| **The model** | Monod — `μ = μmax·S / (Ks + S)`. Monotonic in substrate: it can rise and saturate, but can never turn downward. **Structurally** wrong, not just mis-tuned. |
| **Training** | 5 batches at S₀ = 4, 10, 18, 28, 36 g/L, sampled every 15 min for 30 h, with sensor noise (σ_X = 0.05, σ_S = 0.30 g/L). |
| **Test** | Held-out batches the models never saw, including S₀ above and below the training range. |

The best least-squares Monod fit lands at `μmax = 0.183, Ks = 1.19` — nowhere near the true
`μmax = 0.45, Ks = 12, Ki = 25`, and it should not be. Monod is the wrong functional form, so
regression returns the best *compromise*: effective lumped constants, exactly what happens when
a real process model is fitted to real data.

## The method

```
residual(t) = dX/dt observed  −  μ_Monod(S)·X          ← what the equation gets wrong

dX/dt = μ_Monod(S)·X  +  f_ML(S, X)                    ← hybrid
dS/dt = −(1/Y) · dX/dt                                 ← mass balance, never learned
```

`f_ML` is a 2→32→32→1 MLP (tanh, ensemble of 3 restarts) taking only substrate and biomass. It
is small on purpose: the mechanistic term already carries the shape of the process, so the
correction is a smooth low-dimensional bias. A larger model would fit measurement noise.

**Physics stays in charge.** The correction feeds the substrate balance too, so mass closes
exactly regardless of network output. Three constraints hold at every integration step: nothing
goes negative, growth stops when substrate is exhausted, and the correction may reduce the
mechanistic rate by at most 80% (the "trust floor").

> **Only biomass error is reported.** Because the mass balance is exact, substrate error is
> algebraically `MSE_X / Y²` — the same number in different units, not a second piece of
> evidence. Reporting both would be double-counting.

---

## Result 1 — accuracy, and where it does not hold

### Held-out batch, S₀ = 23 g/L, across 9 reseeds

Full pipeline re-run each time — fresh noise, refit, retrain, retest.

| | Biomass MSE | RMSE |
|---|---|---|
| Mechanistic only | 0.2472 | 0.497 g/L |
| **Hybrid** | **0.0284** | **0.169 g/L** |

**8.7× lower MSE — which is 2.95× lower RMSE**, on a batch whose biomass peaks at 10.85 g/L.
The hybrid beat mechanistic on **9 of 9 seeds** (worst 2.9×, median 8.7×, best 19.1× on MSE).
Seed 4, used as the default, is the **median** performer against mechanistic — not the best.

That 9/9 is scoped to **one** starting condition. Across a 13-point sweep of starting
conditions at a fixed seed, the hybrid beats mechanistic at **11 of 13**. It loses at
**S₀ = 2 g/L** and at **S₀ = 32 g/L** (where mechanistic-alone happens to be near its best,
MSE 0.030 vs 0.137).

### Against a pure-ML control

The obvious challenge is that the physics may be dead weight, so the benchmark includes a
**pure-ML control**: identical network, features, smoothing, ensemble, integrator and
guardrails — predicting growth rate *directly* instead of a correction. The only difference is
the presence of the growth law.

**On accuracy at an interpolation point, the mechanistic backbone does not pay off.** At
S₀ = 23 g/L the hybrid beats pure ML on only **4 of 9 seeds**; the median seed favours pure ML
by 1.24×. Where it does pay off is at the sparse upper end and beyond it:

| S₀ | Region | Mechanistic | Pure ML | Hybrid |
|---|---|---|---|---|
| 2 | below range | 0.0637 | **0.0092** | 0.0899 |
| 7 | interpolation | 0.0987 | **0.0006** | 0.0037 |
| 23 | interpolation | 0.2472 | 0.0559 | **0.0284** |
| 32 | interpolation | **0.0300** | 0.6074 | 0.1372 |
| 40 | above range | 1.1373 | 1.0971 | **0.0289** |
| 44 | above range | 3.8417 | 2.3495 | **0.8822** |
| 48 | above range | 9.2611 | 5.0467 | **3.8684** |

Above the training range the hybrid wins at all three points, but **the margin erodes with
distance**: 37.9× better than pure ML at S₀ = 40, 2.7× at 44, 1.3× at 48 — and by 48 g/L the
hybrid is itself badly wrong (RMSE 1.97 g/L). Physics buys a margin of safe extrapolation, not
unlimited extrapolation.

**Below** the range it buys nothing here. At S₀ = 2 g/L the hybrid is the worst of the three.
The trust floor is active at 100% of integration steps there, so the "hybrid" degenerates to
0.2 × Monod with the network clamped out entirely, and it leaves 1.05 of 2.0 g/L unconsumed
after 30 h. The guardrail that rescues the high end costs the low end.

---

## Result 2 — physical validity, which is the robust win

Accuracy is the noisier claim. The result that holds on every seed is different: **whether the
model can answer the question a plant engineer actually asks — when does the feed run out?**

Held-out S₀ = 23 g/L, 9 seeds. Truth exhausts substrate at 21.75 h (0.25 h grid resolution):

| | Answers at all | Mean abs. error when it does |
|---|---|---|
| Mechanistic | 9 / 9 | 2.25 h (always early) |
| Pure ML | **3 / 9** | 0.50 h |
| **Hybrid** | **9 / 9** | **0.44 h** |

Pure ML simply **fails to finish the batch on 6 of 9 seeds** — it plateaus with residual
substrate and never crosses the exhaustion threshold inside the 30 h window. Across the
13-point sweep it fails at **11 of 13** starting conditions; the hybrid fails at 1, mechanistic
at 0.

An unconstrained network is free to predict a growth rate that decays to zero while substrate
remains. The mass balance plus the growth law make that outcome much harder to express. That is
what the mechanistic backbone actually buys, and unlike the accuracy margin it does not depend
on which seed you draw.

---

## Two failure modes, found by building it

### 1. A residual correction can manufacture a false steady state

The learned correction is mostly negative, since Monod over-predicts growth. Late in a batch,
as substrate approaches zero, it can cancel the mechanistic term **exactly** — net growth hits
zero and the integrator settles into a fixed point predicting the culture stops with substrate
still in the vessel. Not biology; an artefact of adding an unbounded correction to a rate law.

The trust floor removes that fixed point by construction. Note what it does and does not buy:

| Configuration | Biomass MSE | Substrate exhausted |
|---|---|---|
| Full hybrid | 0.0284 | 22.50 h |
| No trust floor | 0.0292 | **never — undefined inside 30 h** |

MSE moves 2.9%. The guardrail buys a *well-defined finish time*, not accuracy. It is active at
32% of integration steps at S₀ = 23 (and, as above, 100% at S₀ = 2). Single seed, single
condition — I have not replicated this ablation across seeds.

Because the floor is multiplicative on a rate that itself vanishes as S → 0, it prevents the
fixed point but does **not** guarantee completion in finite time.

### 2. Differentiating noisy measurements destroys the training signal

The residual target needs an observed growth rate, i.e. differentiating a noisy biomass trace.
A plain finite difference has noise σ ≈ 0.15 g/L/h against a residual signal of σ ≈ 0.16 g/L/h —
an SNR near 1, so the network learns mostly static. A Savitzky–Golay filter (local polynomial,
analytic slope) cuts derivative error to ≈0.03 g/L/h.

Downstream effect: **held-out biomass MSE rises 5.2×, from 0.0284 to 0.1490.** (Training R²
falls 0.92 → 0.58, but those two R² are measured against different targets — the raw-derivative
target has 2.3× the variance — so the MSE is the meaningful comparison.) This ablation also
removes smoothing from the input features, so it bounds the combined effect rather than
isolating the derivative estimator.

---

## Scope — what this does not show

- **Nothing about real scale-up.** Varying initial substrate is a change of *operating point*,
  not of scale. Genuine scale-up shifts mixing time, oxygen transfer, shear and CO₂ stripping —
  none of which exist in a two-state batch model. The held-out batch tests generalisation, and
  that is all.
- **Nothing validated against a real organism.** Ground truth is a Haldane simulation I wrote,
  so a learnable residual is guaranteed to exist. Real data brings model-form error, drift,
  unmeasured states and far sparser sampling.
- **Extrapolation is not solved**, as the erosion above and the S₀ = 2 failure show. Coverage of
  the design space stays the binding constraint — an argument about experiment design more than
  about modelling.
- **Single-seed ablations.** The two failure-mode results are one seed, one condition.

Deliberate idealisations: constant yield, no lag or death phase, no maintenance term, no product
formation, no oxygen/pH/temperature, clean 15-minute sampling. Each is a place a real deployment
gets harder.

---

## Files

| | |
|---|---|
| `hybrid_fermentation_demo.py` | Narrated end-to-end walkthrough. Plain-English explanation before each step. |
| `benchmark.py` | Three-way benchmark, S₀ sweep, reseed robustness, ablations → `results.json` |
| `docs/index.html` | Interactive demo (real precomputed trajectories) |
| `figures/` | Generated figures |
| `results.json` | Machine-readable benchmark output |

Requires numpy, scipy, scikit-learn, matplotlib. No downloads, no API keys.

---

Built by [Jatin Chhanwal](https://www.linkedin.com/in/jatinchhanwal/) as a self-directed study
of the hybrid modelling approach behind [Lemnisca](https://www.lemnisca.bio/).
