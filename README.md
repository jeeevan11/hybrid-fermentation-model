# Hybrid fermentation model — physics + a residual network

A small, fully reproducible study of **hybrid bioprocess modelling**: fit a textbook growth law,
measure exactly where it is wrong, train a network on that error alone, and keep conservation
laws in charge of what is physically possible.

**[▶ Live interactive demo](https://jeeevan11.github.io/hybrid-fermentation-model/)**

Synthetic data throughout. **The headline result here is partly negative**, and that is the
interesting part — see [What replicates, and what doesn't](#what-replicates-and-what-doesnt).

```bash
pip install -r requirements.txt
python hybrid_fermentation_demo.py       # narrated walkthrough + figures 1–2
python benchmark.py                      # single-seed 3-way benchmark → results.json
python control_experiments.py            # multi-seed + matched-guardrail control ← trust this one
```

---

## The setup

| | |
|---|---|
| **"Reality"** | Haldane kinetics — `μ = μmax·S / (Ks + S + S²/Ki)`. Growth throttled when substrate is scarce **and** when it is abundant enough to inhibit. The curve humps. |
| **The model** | Monod — `μ = μmax·S / (Ks + S)`. Monotonic: it can rise and saturate, never turn downward. **Structurally** wrong, not mis-tuned. |
| **Training** | 5 batches at S₀ = 4, 10, 18, 28, 36 g/L, sampled every 15 min for 30 h, sensor noise σ_X = 0.05, σ_S = 0.30 g/L. |

```
residual(t) = dX/dt observed  −  μ_Monod(S)·X

dX/dt = μ_Monod(S)·X  +  f_ML(S, X)          ← hybrid
dS/dt = −(1/Y) · dX/dt                       ← mass balance, never learned
```

`f_ML` is a 2→32→32→1 MLP (tanh, 3-restart ensemble). At every integration step: nothing goes
negative, growth stops when substrate is exhausted, and the correction may reduce the mechanistic
rate by at most 80% — the **trust floor**.

> Only biomass error is reported. The mass balance makes substrate error exactly `MSE_X / Y²` —
> the same number in different units, not a second piece of evidence.

---

## What replicates, and what doesn't

I ran the hybrid against two baselines: the fitted mechanistic model, and a **pure-ML control**
(same network, features, smoothing, derivative estimator, capacity, ensemble, seeds, integrator
and clamping — predicting growth rate directly instead of a correction).

### ✅ Against the mechanistic model — replicates

At the held-out S₀ = 23 g/L batch, **9 of 9 noise seeds**: MSE 0.2472 → 0.0284, an **8.7× lower
MSE (2.95× on RMSE)**, on a batch peaking at 10.85 g/L. Worst seed 2.9×, median 8.7×. Across a
13-point S₀ sweep the hybrid wins 11 of 13 (it loses at S₀ = 2 and 32).

The residual formulation genuinely recovers structural error that no refitting of Monod can
represent. This part holds.

### ❌ Against the pure-ML control — does not replicate

My first pass reported that the hybrid wins outside the training range — 37.9× better at
S₀ = 40 g/L. **That was a single-seed artefact.** Re-run across 9 seeds × 4 conditions
(`control_experiments.py`):

| S₀ | Hybrid wins | Mean MSE hybrid | Mean MSE pure ML |
|---|---|---|---|
| 23 (interpolation) | 4 / 9 | 0.0398 | 0.0621 |
| 40 (above range) | 4 / 9 | 0.7182 | 0.6974 |
| 44 (above range) | 3 / 9 | 2.5854 | 1.7643 |
| 48 (above range) | **1 / 9** | 6.9218 | **4.1636** |
| **Overall** | **12 / 36** | | |

The unstructured control wins the majority of cells, and it wins *more* the further outside the
envelope you go — the opposite of what I claimed. Worse: **seed 4, which I had made the default
and plotted, is the only seed of nine where the hybrid wins all four conditions.** Every other
seed scores 0–3 of 4.

**Conclusion: at this sample size, on this problem, the mechanistic backbone does not
demonstrably improve accuracy over a matched unstructured network.** Seed-to-seed spread dwarfs
the model-to-model gap. Claiming otherwise would require far more seeds, or a problem where the
mechanism carries more information than it does here.

---

## The finding that is actually interesting

The residual formulation **introduces a failure mode that plain ML does not have.**

Because the learned correction is mostly negative (Monod over-predicts), late in a batch it can
cancel the mechanistic term *exactly*. Net growth hits zero and the integrator settles into a
false steady state — predicting a culture that stops with feed still in the vessel. The trust
floor exists to prevent that.

Measured across 9 seeds × 4 conditions (36 rollouts, `control_experiments.py`):

| Configuration | Stalls |
|---|---|
| Hybrid **with** trust floor | **0 / 36** |
| Hybrid **without** trust floor | **33 / 36** |
| Pure ML, no floor | 15 / 36 |
| Pure ML **with** an analogous floor (`rate ≥ μmin·X`) | **0 / 36** |

Two things follow, and neither is what I expected:

1. **The unguarded hybrid stalls more than the unguarded control** (33/36 vs 15/36). Adding a
   mechanistic term did not make rollouts more physically sensible — it created a new way to fail.
2. **The guardrail, not the mechanism, is what buys physical validity — and it is
   architecture-agnostic.** Given a comparable floor, the pure-ML control stops stalling
   completely, at essentially zero accuracy cost (median MSE 0.0559 → 0.0562 at S₀ = 23).

So the defensible version of "physics keeps it honest" is narrower than the usual pitch: what
keeps rollouts valid here is an explicit, cheap constraint on the rate — which you can bolt onto
a black-box model just as easily.

*(An earlier version of this README claimed the physical-validity win was attributable to the
mechanistic backbone. That was wrong: the floor was given to the hybrid and withheld from the
control. Corrected after an adversarial review.)*

---

## The second failure mode: differentiating noise

The residual target needs an observed growth rate, i.e. differentiating a noisy biomass trace.
A plain finite difference carries σ ≈ 0.15 g/L/h against a residual signal of σ ≈ 0.16 g/L/h — an
SNR near 1, so the network learns mostly static. A Savitzky–Golay derivative (local polynomial,
analytic slope) cuts derivative error to ≈0.03 g/L/h; without it, held-out MSE rises **5.2×**
(0.0284 → 0.1490). Training R² also falls 0.92 → 0.58, but those are measured against different
targets (the raw-derivative target has 2.3× the variance), so the MSE is the meaningful number.
This ablation also removes smoothing from the input features, so it bounds the combined effect.

---

## Scope

- **Nothing about real scale-up.** Varying initial substrate is a change of *operating point*,
  not of scale. Real scale-up shifts mixing time, oxygen transfer, shear and CO₂ stripping — none
  of which exist in a two-state batch model.
- **Nothing validated against a real organism.** Ground truth is a Haldane simulation I wrote, so
  a learnable residual is guaranteed to exist by construction.
- **Extrapolation is not solved.** Every model degrades sharply outside the envelope; by
  S₀ = 48 g/L the hybrid's RMSE is ~2.6 g/L. Below the range, at S₀ = 2 g/L, the trust floor binds
  at 100% of steps and the hybrid degenerates to 0.2 × Monod — the worst of the three there.
- **9 seeds is a small sample.** The conclusions above are stated at that resolution and no finer.

Idealisations: constant yield, no lag or death phase, no maintenance, no product formation, no
oxygen/pH/temperature, clean 15-minute sampling.

---

## Files

| | |
|---|---|
| `hybrid_fermentation_demo.py` | Narrated end-to-end walkthrough |
| `benchmark.py` | Single-seed 3-way benchmark + ablations → `results.json` |
| `control_experiments.py` | **Multi-seed + matched-guardrail control → `verify_audit.json`** |
| `docs/index.html` | Interactive demo |
| `figures/`, `results.json` | Generated outputs |

Requires numpy, scipy, scikit-learn, matplotlib. No downloads, no API keys.

---

Built by [Jatin Chhanwal](https://www.linkedin.com/in/jatinchhanwal/) as a self-directed study of
the hybrid modelling approach behind [Lemnisca](https://www.lemnisca.bio/).
