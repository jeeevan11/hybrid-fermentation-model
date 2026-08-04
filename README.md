# Hybrid fermentation model

Textbook growth equation + a neural net trained only on its error.
**[Live interactive demo →](https://jeeevan11.github.io/hybrid-fermentation-model/)**

---

### 1 · The textbook equation is structurally wrong

![The problem](figures/plot1_the_problem.png)

Monod can only rise and flatten. Real substrate-inhibited growth humps over and comes back down.
No amount of refitting closes that gap.

---

### 2 · Fixing it: physics + a residual network

![The payoff](figures/plot2_the_payoff.png)

**8.7× lower error, 9 of 9 random seeds**, on a batch never seen in training.

---

### 3 · I claimed more than that — then checked, and retracted it

![The retraction](figures/plot4_retraction.png)

My first pass claimed the hybrid also beats a plain neural network, especially outside the
training range. Re-run across 9 seeds instead of 1: **it wins 12 of 36 cells.** The plotted seed
was the single most favorable draw of nine.

---

### 4 · What's actually true: one guardrail, not the physics

![The guardrail](figures/plot5_guardrail.png)

The "hybrid is more physically valid" result was really one rate-floor guardrail I'd given the
hybrid and withheld from the control. Give the plain network the same floor — same result.
**The constraint does the work, not the architecture.**

---

### Run it

```bash
pip install -r requirements.txt
python hybrid_fermentation_demo.py     # narrated demo
python benchmark.py                    # single-seed 3-way comparison
python control_experiments.py          # multi-seed verification — trust this one
```

### Scope

Synthetic data. Varying starting substrate is a change of operating point, not real scale-up.
Below the training range (S₀ = 2 g/L) the hybrid is the *worst* of the three — the guardrail
binds at 100% of steps there. 9 seeds is a small sample; the conclusions above are stated at that
resolution and no finer.

---

Built by [Jatin Chhanwal](https://www.linkedin.com/in/jatinchhanwal/) — a self-directed study of
the hybrid modelling approach behind [Lemnisca](https://www.lemnisca.bio/).
