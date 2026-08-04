# Hybrid Fermentation Model

Textbook growth equation + neural net trained only on its error.

**[→ Live Interactive Demo](https://jeeevan11.github.io/hybrid-fermentation-model/)**

- ✅ Hybrid beats textbook-alone: **8.7× lower error**, 9/9 seeds
- ❌ Hybrid beats plain ML: **retracted** — didn't survive reseeding
- 🔑 Real finding: **one guardrail** does the work, not the physics

---

## 1 · The equation can't bend

![The problem](figures/plot1_the_problem.png)

- Textbook (Monod): rises, flattens — never turns down
- Real biology (Haldane): humps — too much substrate is toxic
- No refit closes this gap

## 2 · Physics + ML residual fixes it

![The payoff](figures/plot2_the_payoff.png)

- **8.7× lower error** vs textbook alone, on an unseen batch
- Holds on **9 / 9** random seeds

## 3 · First pass: looked like a clean win vs plain ML too

![Single-seed benchmark](figures/plot3_benchmark.png)

- Hybrid vs. a matched plain-ML control, **one seed**
- Looked like physics wins everywhere, especially outside the training range

## 4 · Reseeded it — the win vanished

![The retraction](figures/plot4_retraction.png)

- Same test, **9 seeds × 4 conditions**
- Hybrid wins **12 / 36** cells — plain ML wins the majority
- The plotted seed (4) was the *only* one where hybrid swept all four

## 5 · What's actually true

![The guardrail](figures/plot5_guardrail.png)

- "Physics = more valid predictions" → **false**
- It was one rate-floor guardrail, given to hybrid, withheld from the control
- Same guardrail on plain ML → same result, **zero accuracy cost**
- **The constraint does the work. Not the architecture.**

---

## Run it

```bash
pip install -r requirements.txt
python hybrid_fermentation_demo.py     # narrated demo
python benchmark.py                    # single-seed 3-way comparison
python control_experiments.py          # multi-seed verification — trust this one
```

## Scope

- Synthetic data only
- Substrate change ≠ real scale-up
- Below training range (S₀ = 2 g/L): hybrid is the **worst** of the three
- 9 seeds — small sample, conclusions stated at that resolution only

---

Built by [Jatin Chhanwal](https://www.linkedin.com/in/jatinchhanwal/) — a self-directed study of
the hybrid modelling approach behind [Lemnisca](https://www.lemnisca.bio/).
