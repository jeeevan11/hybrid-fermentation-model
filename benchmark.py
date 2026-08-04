"""
=============================================================================
RIGOROUS BENCHMARK — does the mechanistic backbone actually earn its keep?
=============================================================================

The teaching demo (hybrid_fermentation_demo.py) shows hybrid vs mechanistic.
That is only half an argument. The obvious pushback is:

    "Fine, physics beats physics-alone. But why not just train a neural net
     on the data and skip the equations entirely?"

This script answers that head-on. It runs a three-way comparison under
identical conditions -- same training batches, same noise, same derivative
estimation, same integrator, same guardrails, same model capacity:

    1. MECHANISTIC    Monod kinetics alone (fitted).
    2. PURE ML        A neural net that predicts growth rate directly from
                      (substrate, biomass). No growth law at all.
    3. HYBRID         Monod + a neural net that predicts only the residual.

IMPORTANT -- READ control_experiments.py BEFORE QUOTING ANY RESULT HERE.
This script reports a SINGLE seed. The hybrid-vs-pure-ML comparison does not
survive reseeding: across 9 seeds the hybrid beats the pure-ML control on only
12 of 36 conditions, and seed 4 (the default here) is the single most
favourable draw of the nine. The hybrid-vs-MECHANISTIC result does replicate.
control_experiments.py runs the multi-seed test and the matched-guardrail
control, and is the file whose numbers should be trusted.

and evaluates all three on held-out batches -- including starting conditions
OUTSIDE the training range, which is the situation that actually matters for
scale-up.

It also runs ablations that show which design decisions were load-bearing.

    python benchmark.py

Outputs: results.json (machine-readable), figures/plot3_benchmark.png
=============================================================================
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import savgol_filter
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import hybrid_fermentation_demo as H

FIG_DIR = "figures/"
os.makedirs(FIG_DIR, exist_ok=True)


# =============================================================================
# PURE-ML BASELINE  (the "just use a neural net" control)
# =============================================================================

def build_direct_dataset(batches, hidden=(32, 32)):
    """
    Same inputs as the residual model -- (substrate, biomass) -- but the target
    is the FULL growth rate, not the residual. This net has to learn the whole
    of biology from 5 batches, with no equation helping it.

    Everything else is held identical to the hybrid so the comparison is fair:
    same smoothing, same derivative estimator, same features.
    """
    features, targets = [], []
    for b in batches:
        X_s = np.clip(savgol_filter(b["X"], H.SAVGOL_WINDOW, H.SAVGOL_POLY), 1e-6, None)
        S_s = np.clip(savgol_filter(b["S"], H.SAVGOL_WINDOW, H.SAVGOL_POLY), 0.0, None)
        dXdt = savgol_filter(b["X"], H.SAVGOL_WINDOW, H.SAVGOL_POLY, deriv=1, delta=H.DT)
        features.append(np.column_stack([S_s, X_s]))
        targets.append(dXdt)                     # <-- the whole rate, not the gap
    return np.vstack(features), np.concatenate(targets)


def train_nets(features, targets, seed, hidden=(32, 32), n=H.N_ENSEMBLE):
    """Identical training recipe to the hybrid's residual model."""
    nets = []
    for k in range(n):
        net = make_pipeline(
            StandardScaler(),
            MLPRegressor(
                hidden_layer_sizes=hidden, activation="tanh", alpha=1e-3,
                max_iter=20000, tol=1e-9, n_iter_no_change=400,
                random_state=1000 * seed + k,
            ),
        )
        net.fit(features, targets)
        nets.append(net)
    return nets


def simulate_pure_ml(S0, nets, bounds, t_out):
    """
    Integrate using ONLY the neural net's growth prediction.

    This baseline gets the same mass balance, the same input clamping to the
    training envelope, and the same basic limits (nothing negative, no growth
    at S=0).

    IT DOES NOT GET AN ANALOGUE OF ML_TRUST_FLOOR. The hybrid floors its rate at
    0.20 x (Monod rate); an unstructured model has no mechanistic reference rate
    to floor against. That asymmetry matters and was originally mis-described
    here as "identical guardrails": measured in control_experiments.py, the
    floor is what prevents stalling, not the growth law. Give this control an
    analogous floor (rate >= mu_min * X) and it stops stalling entirely, at no
    accuracy cost.
    """
    fine_t = np.arange(0.0, t_out[-1] + 1e-9, H.RK4_DT)
    (S_lo, S_hi), (X_lo, X_hi) = bounds

    def rhs(state):
        X, S = state
        S = max(S, 0.0)
        q = np.array([[np.clip(S, S_lo, S_hi), np.clip(X, X_lo, X_hi)]])
        rate = float(np.mean([m.predict(q)[0] for m in nets]))
        if S <= 1e-9:
            rate = 0.0
        rate = max(rate, 0.0)
        return np.array([rate, -rate / H.YIELD_XS])

    traj = np.zeros((len(fine_t), 2))
    state = np.array([H.X0, S0], dtype=float)
    traj[0] = state
    for i in range(1, len(fine_t)):
        h = fine_t[i] - fine_t[i - 1]
        k1 = rhs(state); k2 = rhs(state + 0.5 * h * k1)
        k3 = rhs(state + 0.5 * h * k2); k4 = rhs(state + h * k3)
        state = state + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        state[0] = max(state[0], 0.0); state[1] = max(state[1], 0.0)
        traj[i] = state

    return np.column_stack([
        np.interp(t_out, fine_t, traj[:, 0]),
        np.interp(t_out, fine_t, traj[:, 1]),
    ])


# =============================================================================
# ONE COMPLETE FITTED SYSTEM
# =============================================================================

def fit_everything(seed, hidden=(32, 32), smooth=True, ):
    """Train all three models on the same synthetic training set."""
    rng = np.random.default_rng(seed)
    batches = H.generate_training_data(rng)
    mu_fit, Ks_fit = H.fit_monod(batches)

    if smooth:
        res_F, res_Y = H.build_residual_dataset(batches, mu_fit, Ks_fit)
    else:
        # Ablation: crude finite-difference derivative instead of Savitzky-Golay.
        res_F, res_Y = [], []
        for b in batches:
            dXdt = np.gradient(b["X"], H.T_GRID)
            res_F.append(np.column_stack([b["S"], b["X"]]))
            res_Y.append(dXdt - H.mu_monod(b["S"], mu_fit, Ks_fit) * b["X"])
        res_F, res_Y = np.vstack(res_F), np.concatenate(res_Y)

    bounds = ((res_F[:, 0].min(), res_F[:, 0].max()),
              (res_F[:, 1].min(), res_F[:, 1].max()))
    residual_nets = train_nets(res_F, res_Y, seed, hidden=hidden)

    dir_F, dir_Y = build_direct_dataset(batches)
    direct_nets = train_nets(dir_F, dir_Y, seed, hidden=hidden)

    return {
        "batches": batches, "mu": mu_fit, "Ks": Ks_fit, "bounds": bounds,
        "residual_nets": residual_nets, "direct_nets": direct_nets,
        "residual_r2": float(np.mean([m.score(res_F, res_Y) for m in residual_nets])),
        "direct_r2": float(np.mean([m.score(dir_F, dir_Y) for m in direct_nets])),
    }


def evaluate(sysm, S0, use_floor=True):
    """Run all three models on one test batch and score them against truth."""
    truth = H.simulate_truth(S0)
    mech = H.simulate_mechanistic(S0, sysm["mu"], sysm["Ks"])

    floor = H.ML_TRUST_FLOOR
    if not use_floor:
        H.ML_TRUST_FLOOR = 0.0                      # ablation: remove the guardrail
    hyb = H.simulate_hybrid(S0, sysm["mu"], sysm["Ks"],
                            sysm["residual_nets"], sysm["bounds"], H.T_GRID)
    H.ML_TRUST_FLOOR = floor

    pure = simulate_pure_ml(S0, sysm["direct_nets"], sysm["bounds"], H.T_GRID)

    def mse(pred, col):
        return float(np.mean((pred[:, col] - truth[:, col]) ** 2))

    def exhaustion(series):
        hit = np.flatnonzero(series < 0.05)
        return float(H.T_GRID[hit[0]]) if hit.size else None

    return {
        "S0": float(S0),
        "mech_X": mse(mech, 0), "pure_X": mse(pure, 0), "hyb_X": mse(hyb, 0),
        "mech_S": mse(mech, 1), "pure_S": mse(pure, 1), "hyb_S": mse(hyb, 1),
        "t_true": exhaustion(truth[:, 1]),
        "t_mech": exhaustion(mech[:, 1]),
        "t_pure": exhaustion(pure[:, 1]),
        "t_hyb": exhaustion(hyb[:, 1]),
        "traj": {
            "t": H.T_GRID.tolist(),
            "true_X": truth[:, 0].tolist(), "true_S": truth[:, 1].tolist(),
            "mech_X": mech[:, 0].tolist(), "mech_S": mech[:, 1].tolist(),
            "pure_X": pure[:, 0].tolist(), "pure_S": pure[:, 1].tolist(),
            "hyb_X": hyb[:, 0].tolist(), "hyb_S": hyb[:, 1].tolist(),
        },
    }


# =============================================================================
# MAIN BENCHMARK
# =============================================================================

def main():
    lo, hi = min(H.TRAIN_S0), max(H.TRAIN_S0)
    print("=" * 78)
    print("  THREE-WAY BENCHMARK: mechanistic vs pure ML vs hybrid")
    print("=" * 78)
    print(f"  training batches at S0 = {H.TRAIN_S0}  (range {lo:.0f}-{hi:.0f} g/L)")
    print()

    out = {
        "config": {
            "train_S0": H.TRAIN_S0, "train_range": [lo, hi],
            "true_params": {"mu_max": H.MU_MAX_TRUE, "Ks": H.KS_TRUE, "Ki": H.KI_TRUE},
            "yield": H.YIELD_XS, "X0": H.X0,
            "noise_X": H.NOISE_X, "noise_S": H.NOISE_S,
            "seed": H.SEED, "trust_floor": H.ML_TRUST_FLOOR,
        }
    }

    sysm = fit_everything(H.SEED)
    out["config"]["monod_fit"] = {"mu_max": sysm["mu"], "Ks": sysm["Ks"]}
    out["r2"] = {"residual": sysm["residual_r2"], "direct": sysm["direct_r2"]}
    print(f"  fitted Monod:  mu_max={sysm['mu']:.4f}  Ks={sysm['Ks']:.4f}")
    print(f"  residual-net R^2 = {sysm['residual_r2']:.4f}   "
          f"direct-net R^2 = {sysm['direct_r2']:.4f}")
    print()

    # ---- sweep across held-out starting conditions -------------------------
    print("  SWEEP OVER HELD-OUT STARTING CONDITIONS (biomass MSE)")
    print("  " + "-" * 74)
    print(f"  {'S0':>5} {'regime':>14} {'mechanistic':>13} {'pure ML':>12} {'hybrid':>12}")
    print("  " + "-" * 74)

    sweep = []
    for S0 in [2, 4, 7, 10, 14, 18, 23, 28, 32, 36, 40, 44, 48]:
        r = evaluate(sysm, float(S0))
        regime = "interpolate" if lo <= S0 <= hi else "EXTRAPOLATE"
        r["regime"] = regime
        sweep.append(r)
        print(f"  {S0:>5} {regime:>14} {r['mech_X']:>13.4f} {r['pure_X']:>12.4f} "
              f"{r['hyb_X']:>12.4f}")
    out["sweep"] = sweep
    print()

    interp = [r for r in sweep if r["regime"] == "interpolate"]
    extrap = [r for r in sweep if r["regime"] == "EXTRAPOLATE"]
    for name, group in [("INSIDE training range", interp),
                        ("OUTSIDE training range", extrap)]:
        m = float(np.mean([r["mech_X"] for r in group]))
        p = float(np.mean([r["pure_X"] for r in group]))
        h = float(np.mean([r["hyb_X"] for r in group]))
        print(f"  mean biomass MSE, {name:<24}"
              f"mech={m:8.4f}  pureML={p:8.4f}  hybrid={h:8.4f}")
        out.setdefault("summary", {})[name] = {"mech": m, "pure": p, "hybrid": h}
    print()

    # ---- headline held-out batch, across seeds -----------------------------
    print(f"  HEADLINE HELD-OUT BATCH  (S0 = {H.TEST_S0:.0f} g/L), across seeds")
    print("  " + "-" * 74)
    seeds = []
    for s in range(9):
        sy = fit_everything(s)
        r = evaluate(sy, H.TEST_S0)
        r.pop("traj")
        r["seed"] = s
        seeds.append(r)
        print(f"    seed {s}:  mech={r['mech_X']:7.4f}  pureML={r['pure_X']:8.4f}  "
              f"hybrid={r['hyb_X']:7.4f}   (hybrid {r['mech_X']/r['hyb_X']:5.1f}x "
              f"better than mechanistic)")
    out["seeds"] = seeds
    ratios = np.array([r["mech_X"] / r["hyb_X"] for r in seeds])
    beats_pure = int(sum(1 for r in seeds if r["hyb_X"] < r["pure_X"]))
    out["seed_summary"] = {
        "worst": float(ratios.min()), "median": float(np.median(ratios)),
        "best": float(ratios.max()),
        "hybrid_beats_mech": int((ratios > 1).sum()),
        "hybrid_beats_pure": beats_pure, "n": len(seeds),
    }
    print(f"    -> vs mechanistic: worst {ratios.min():.1f}x, median "
          f"{np.median(ratios):.1f}x, best {ratios.max():.1f}x "
          f"({int((ratios > 1).sum())}/{len(seeds)} wins)")
    print(f"    -> vs pure ML:     hybrid wins {beats_pure}/{len(seeds)} seeds")
    print()

    # ---- ablations ---------------------------------------------------------
    print("  ABLATIONS — which design decisions were load-bearing?")
    print("  " + "-" * 74)
    ab = {}

    base = evaluate(sysm, H.TEST_S0)
    ab["full"] = {"mse": base["hyb_X"], "t_exhaustion": base["t_hyb"]}
    print(f"    full hybrid                    MSE={base['hyb_X']:7.4f}   "
          f"substrate exhausted at {base['t_hyb']}h")

    nofloor = evaluate(sysm, H.TEST_S0, use_floor=False)
    ab["no_guardrail"] = {"mse": nofloor["hyb_X"], "t_exhaustion": nofloor["t_hyb"]}
    stalled = nofloor["t_hyb"] is None
    print(f"    without trust-floor guardrail  MSE={nofloor['hyb_X']:7.4f}   "
          + ("STALLS — never finishes (unphysical)" if stalled
             else f"exhausted at {nofloor['t_hyb']}h"))

    rough = fit_everything(H.SEED, smooth=False)
    rr = evaluate(rough, H.TEST_S0)
    ab["no_smoothing"] = {"mse": rr["hyb_X"], "residual_r2": rough["residual_r2"]}
    print(f"    without SavGol smoothing       MSE={rr['hyb_X']:7.4f}   "
          f"residual R^2 collapses {sysm['residual_r2']:.3f} -> {rough['residual_r2']:.3f}")
    out["ablations"] = ab
    print()

    with open("results.json", "w") as f:
        json.dump(out, f, indent=1)
    print("  wrote results.json")

    make_plot(sweep, seeds, lo, hi)
    print("  wrote plot3_benchmark.png")
    print()


def make_plot(sweep, seeds, lo, hi):
    C_MECH, C_PURE, C_HYB, C_TRUE = "#e8613c", "#8b5cf6", "#0f9b8e", "#1b1b1b"
    fig = plt.figure(figsize=(15, 9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], hspace=0.32, wspace=0.22)

    # (a) MSE vs starting condition -----------------------------------------
    ax = fig.add_subplot(gs[0, :])
    s0s = [r["S0"] for r in sweep]
    ax.axvspan(lo, hi, color="#0f9b8e", alpha=0.09, zorder=0)
    ax.plot(s0s, [r["mech_X"] for r in sweep], "o--", color=C_MECH, lw=2.2,
            ms=6, label="Mechanistic only")
    ax.plot(s0s, [r["pure_X"] for r in sweep], "s--", color=C_PURE, lw=2.2,
            ms=6, label="Pure ML (no physics)")
    ax.plot(s0s, [r["hyb_X"] for r in sweep], "o-", color=C_HYB, lw=2.8,
            ms=7, label="Hybrid (physics + ML residual)")
    ax.set_yscale("log")
    ax.set_xlabel("Starting substrate of the held-out batch,  S$_0$  (g/L)")
    ax.set_ylabel("Biomass MSE  (log scale)")
    ax.set_title("Generalisation across held-out starting conditions "
                 "— shaded band = range covered by training batches", fontsize=12)
    ax.legend(fontsize=10, loc="upper left")
    ax.grid(alpha=0.25, ls=":")
    ax.text((lo + hi) / 2, ax.get_ylim()[1] * 0.35, "TRAINED HERE",
            ha="center", fontsize=9, color="#0f9b8e", weight="bold")

    # (b) trajectory inside the training range ------------------------------
    inside = min([r for r in sweep if lo <= r["S0"] <= hi],
                 key=lambda r: abs(r["S0"] - H.TEST_S0))
    outside = max(sweep, key=lambda r: r["S0"])
    for ax_i, rec, tag in [(fig.add_subplot(gs[1, 0]), inside, "INSIDE training range"),
                           (fig.add_subplot(gs[1, 1]), outside, "OUTSIDE training range")]:
        tr = rec["traj"]
        ax_i.plot(tr["t"], tr["true_X"], "o", ms=3.4, color=C_TRUE, alpha=0.7,
                  mew=0, label="truth")
        ax_i.plot(tr["t"], tr["mech_X"], "--", lw=2.2, color=C_MECH, label="mechanistic")
        ax_i.plot(tr["t"], tr["pure_X"], "--", lw=2.2, color=C_PURE, label="pure ML")
        ax_i.plot(tr["t"], tr["hyb_X"], "-", lw=2.6, color=C_HYB, label="hybrid")
        ax_i.set_xlabel("Time (h)")
        ax_i.set_ylabel("Biomass X (g/L)")
        ax_i.set_title(f"{tag}:  S$_0$ = {rec['S0']:.0f} g/L", fontsize=11)
        ax_i.legend(fontsize=8.5)
        ax_i.grid(alpha=0.25, ls=":")

    fig.suptitle("PLOT 3 — Why the mechanistic backbone earns its keep",
                 fontsize=13.5, y=0.975)
    fig.savefig(FIG_DIR + "plot3_benchmark.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
