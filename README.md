# Hybrid fermentation model — physics + a residual network

A small, fully reproducible study of **hybrid bioprocess modelling**: fit a textbook growth
law, measure exactly where it is wrong, and train a neural network on that error alone —
leaving conservation laws in charge of what is physically possible.

**[▶ Live interactive demo](https://jeeevan11.github.io/hybrid-fermentation-model/)** — real
trajectories, drag to change the held-out batch.

Synthetic data throughout. Every number below is produced by the two scripts in this repo.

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
| **Test** | Held-out batches the models never saw, including S₀ outside the training range. |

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
mechanistic rate by at most 80%.

---

## Results

### Held-out batch, S₀ = 23 g/L, across 9 reseeds

Full pipeline re-run each time — fresh noise, refit, retrain, retest.

| | Biomass MSE |
|---|---|
| Mechanistic only | 0.2472 |
| **Hybrid** | **0.0284** |

The hybrid beat mechanistic on **9 of 9 seeds** — worst 2.9×, median 8.7×, best 19.1×.
The default seed (4) is the **median** performer, not the best.

In process terms: truth exhausts substrate at 21.75 h, the mechanistic model predicts
19.50 h (−2.25 h), the hybrid 22.50 h (+0.75 h).

### Does the mechanistic backbone earn its keep?

The obvious challenge is that the physics may be dead weight, so the benchmark includes a
**pure-ML control**: identical network, features, smoothing, ensemble, integrator and
guardrails — predicting growth rate *directly* instead of a correction. The only difference is
the presence of the growth law.

Mean biomass MSE over held-out starting conditions:

| | Mechanistic | Pure ML | Hybrid |
|---|---|---|---|
| Inside training range (4–36 g/L) | 0.1159 | 0.1918 | **0.0421** |
| Outside training range (2, 40, 44, 48 g/L) | 3.5759 | 2.1256 | **1.2174** |

**The honest reading.** The hybrid is not uniformly better. Deep inside the training envelope
where data is dense, the pure network is fully competitive — at S₀ = 23 g/L across nine seeds
it actually beat the hybrid on **5 of 9**. The hybrid's advantage appears at the sparse upper
end and grows outside the envelope, where the pure network has nothing to anchor to and the
physics term still constrains the answer. That is a narrower claim than "physics always wins",
and it is the claim this experiment supports.

---

## Two failure modes, found by building it

### 1. A residual correction can manufacture a false steady state

The learned correction is mostly negative, since Monod over-predicts growth. Late in a batch,
as substrate approaches zero, it can cancel the mechanistic term **exactly** — net growth hits
zero and the integrator settles into a fixed point predicting the culture stops with substrate
still in the vessel. Not biology; an artefact of adding an unbounded correction to a rate law.

Bounding the correction at 80% of the mechanistic rate removes the fixed point by construction.

### 2. Differentiating noisy measurements destroys the training signal

The residual target needs an observed growth rate, i.e. differentiating a noisy biomass trace.
A plain finite difference injected ≈0.128 g/L/h of noise against a true residual σ of
0.130 g/L/h — the network learned static. A Savitzky–Golay filter (local polynomial, analytic
slope) cut that ≈6.6× to 0.019 and recovered the signal.

| Configuration | Biomass MSE | Residual R² | Substrate exhausted |
|---|---|---|---|
| Full hybrid | 0.0284 | 0.923 | 22.50 h |
| No trust-floor guardrail | 0.0292 | 0.923 | **never — stalls** |
| No Savitzky–Golay smoothing | 0.1490 | 0.585 | — |

Note the guardrail barely moves MSE. It is not buying accuracy, it is buying physical
validity — which is the argument for keeping mechanism in the loop.

---

## Scope — what this does not show

- **Nothing about real scale-up.** Varying initial substrate is a change of *operating point*,
  not of scale. Genuine scale-up shifts mixing time, oxygen transfer, shear and CO₂ stripping —
  none of which exist in a two-state batch model. The held-out batch tests generalisation, and
  that is all.
- **Nothing validated against a real organism.** Ground truth is a Haldane simulation I wrote,
  so the residual is guaranteed learnable. Real data brings model-form error, drift, unmeasured
  states and far sparser sampling.
- **Extrapolation is not solved.** Beyond the training envelope every model degrades sharply;
  the hybrid degrades least. *Below* the envelope, at S₀ = 2 g/L, it is the **worst** of the
  three. Coverage of the design space stays the binding constraint — an argument about
  experiment design more than about modelling.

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
