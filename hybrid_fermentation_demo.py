"""
=============================================================================
A MINI "LEMNISCA-STYLE" HYBRID FERMENTATION MODEL
=============================================================================

THE BIG IDEA (in plain English)
-------------------------------
Companies grow bacteria or yeast in tanks to make useful products. They test
recipes in small lab tanks, then need to run them in giant factory tanks. The
trouble: what works small often behaves differently at scale.

You could try to predict the big tank using textbook biology equations. But
textbook equations are simplifications -- they get the shape roughly right and
the details wrong.

You could instead throw a neural network at it. But a neural network that has
only ever seen small tanks has no reason to respect physics when you ask it
about a big one. It can predict nonsense: negative substrate, cells appearing
from nowhere.

The HYBRID approach takes the best of both:

    hybrid_prediction = mechanistic_equation + ML_predicted_correction

The textbook equation supplies the physics (mass balances, the general shape
of growth). The machine learning model does NOT predict growth from scratch --
it only ever predicts the *gap* between the textbook equation and reality. It
learns the equation's mistakes.

This script builds exactly that, end to end, on synthetic data, and shows on a
graph why it wins.

WHAT WE SIMULATE
----------------
We pretend "real biology" follows HALDANE kinetics -- growth slows at low food
(cells are starving) AND at high food (too much substrate is toxic). This
substrate-inhibition effect is real and common.

Our "textbook model" is MONOD kinetics -- the standard equation every textbook
starts with. It captures starvation but knows nothing about toxicity. So it is
*structurally wrong*, in a realistic way. That is the whole point: we are
modelling the situation where your equations are a good first guess but not the
truth.

RUN IT
------
    python hybrid_fermentation_demo.py

Optional honesty check (re-runs the whole pipeline on many noise seeds to prove
the result is not a lucky random draw):

    python hybrid_fermentation_demo.py --check-seeds 8

Outputs: figures/plot1_the_problem.png, figures/plot2_the_payoff.png
Requires: numpy, scipy, scikit-learn, matplotlib
=============================================================================
"""

import argparse
import os
import textwrap

import matplotlib
matplotlib.use("Agg")  # write PNG files without needing a display
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import odeint
from scipy.optimize import curve_fit
from scipy.signal import savgol_filter
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# =============================================================================
# CONFIGURATION
# =============================================================================

# --- The "true" biology (Haldane). In real life you never know these. ---
MU_MAX_TRUE = 0.45   # 1/h    max growth rate the organism could ever hit
KS_TRUE     = 12.0   # g/L    half-saturation: how hungry cells get at low food
KI_TRUE     = 25.0   # g/L    inhibition: how badly TOO MUCH food poisons cells

# --- Process constants (these we genuinely do know) ---
YIELD_XS = 0.45      # g cells produced per g substrate eaten (stoichiometry)
X0       = 0.5       # g/L    starting cell concentration (same every batch)

# --- Sensor noise, because real probes are not perfect ---
NOISE_X = 0.05       # g/L    biomass measurement noise
NOISE_S = 0.30       # g/L    substrate measurement noise

# --- Sampling ---
T_END, DT = 30.0, 0.25            # simulate 30 h, sample every 15 min
T_GRID    = np.arange(0.0, T_END + 1e-9, DT)

# --- Experimental design ---
# Five training batches, each starting with a different amount of food.
TRAIN_S0 = [4.0, 10.0, 18.0, 28.0, 36.0]
# One held-out batch at a starting concentration we NEVER trained on.
# 23 g/L sits in the gap between 18 and 28 -> genuinely new conditions.
TEST_S0  = 23.0

# --- Residual model ---
SAVGOL_WINDOW, SAVGOL_POLY = 15, 2   # smoothing before we take a derivative
N_ENSEMBLE = 3                       # average a few nets so one bad start can't dominate
RK4_DT     = 0.05                    # step size for the hybrid integrator

# How much are we willing to let the ML veto the textbook equation?
# 0.20 means: the correction may slow predicted growth by at most 80%, never more.
# This is a trust bound set in advance, and it is what stops the ML from ever
# bringing growth to a dead halt while food is still in the tank (see STEP 6).
ML_TRUST_FLOOR = 0.20

# Seed 4 is the default. It is deliberately NOT the best-looking draw: across the
# 9 seeds checked with --check-seeds it is the MEDIAN performer against the
# mechanistic baseline. It is not median against the pure-ML control in
# benchmark.py -- it ranks 7th of 9 there, and pure ML beats the hybrid on 5 of 9
# seeds at this condition. Run --check-seeds and benchmark.py to see both.
SEED = 4

# All figures are written here.
FIG_DIR = "figures/"
os.makedirs(FIG_DIR, exist_ok=True)

# Nice consistent colours
C_TRUE, C_MECH, C_HYB = "#1b1b1b", "#e8613c", "#0f9b8e"


def say(text):
    """Print a short plain-English explanation, wrapped to the terminal."""
    print(textwrap.fill(textwrap.dedent(text).strip(), width=78))
    print()


def banner(title):
    print("\n" + "=" * 78)
    print(f"  {title}")
    print("=" * 78 + "\n")


# =============================================================================
# THE TWO GROWTH EQUATIONS
# =============================================================================

def mu_haldane(S):
    """
    'Reality'. Growth rate is throttled at BOTH ends:
      - low S  -> the S in the numerator drives growth toward zero (starving)
      - high S -> the S^2/Ki term blows up the denominator (toxic)
    The result is a hump: there is an optimal amount of food.
    """
    S = max(S, 0.0)
    return MU_MAX_TRUE * S / (KS_TRUE + S + S * S / KI_TRUE)


def mu_monod(S, mu_max, Ks):
    """
    The textbook model. Growth rises with food and then flattens out.
    It has NO way to represent 'too much food is bad' -- it is monotonic.
    That missing physics is exactly what the ML will have to learn.
    """
    S = np.maximum(S, 0.0)
    return mu_max * S / (Ks + S)


def make_batch_ode(mu_of_S):
    """
    Build the differential equations for a batch fermentation, given ANY growth
    rate law. This is the part that never changes -- it is bookkeeping/physics:

        dX/dt = mu(S) * X          cells make more cells
        dS/dt = -(1/Yield) * dX/dt  every gram of cells eats 1/Yield g of food

    Note the second line is a MASS BALANCE. It is not a guess, it is accounting.
    """
    def rhs(state, t):
        X, S = state
        growth = mu_of_S(max(S, 0.0)) * X
        if S <= 0.0:
            growth = 0.0          # no food left -> no growth. Hard physical limit.
        return [growth, -growth / YIELD_XS]
    return rhs


def simulate_truth(S0):
    """Run the 'real' organism (Haldane) for one batch."""
    return odeint(make_batch_ode(mu_haldane), [X0, S0], T_GRID)


def simulate_mechanistic(S0, mu_max, Ks):
    """Run the fitted textbook model (Monod) for one batch."""
    return odeint(make_batch_ode(lambda S: mu_monod(S, mu_max, Ks)), [X0, S0], T_GRID)


# =============================================================================
# STEP 1 -- GENERATE SYNTHETIC "REAL" LAB DATA
# =============================================================================

def generate_training_data(rng):
    batches = []
    for S0 in TRAIN_S0:
        truth = simulate_truth(S0)
        # Add sensor noise, and never let a measurement go physically impossible.
        X_meas = np.clip(truth[:, 0] + rng.normal(0, NOISE_X, len(T_GRID)), 1e-6, None)
        S_meas = np.clip(truth[:, 1] + rng.normal(0, NOISE_S, len(T_GRID)), 0.0, None)
        batches.append({"S0": S0, "truth": truth, "X": X_meas, "S": S_meas})
    return batches


# =============================================================================
# STEP 2 -- FIT THE MECHANISTIC MODEL
# =============================================================================

def fit_monod(batches):
    """
    Find the mu_max and Ks that make Monod match the training data as closely as
    Monod possibly can. We fit both measured signals (cells AND food) at once.

    Each signal is divided by its own standard deviation first. Without that,
    substrate (which ranges over ~36 units) would drown out biomass (~11 units)
    and the fit would quietly ignore the biomass data.
    """
    scale_X = np.std(np.concatenate([b["X"] for b in batches]))
    scale_S = np.std(np.concatenate([b["S"] for b in batches]))

    def stacked_prediction(_dummy_x, mu_max, Ks):
        pieces = []
        for b in batches:
            sim = simulate_mechanistic(b["S0"], mu_max, Ks)
            pieces.append(np.concatenate([sim[:, 0] / scale_X, sim[:, 1] / scale_S]))
        return np.concatenate(pieces)

    observed = np.concatenate(
        [np.concatenate([b["X"] / scale_X, b["S"] / scale_S]) for b in batches]
    )

    params, _ = curve_fit(
        stacked_prediction,
        np.arange(len(observed)),          # curve_fit needs an x; we don't use it
        observed,
        p0=[0.35, 5.0],
        bounds=([1e-6, 1e-6], [3.0, 300.0]),
        maxfev=20000,
    )
    return params  # mu_max_fit, Ks_fit


# =============================================================================
# STEP 4 -- COMPUTE RESIDUALS (what the textbook equation gets wrong)
# =============================================================================

def build_residual_dataset(batches, mu_max, Ks):
    """
    residual = (how fast cells ACTUALLY grew) - (how fast Monod SAID they'd grow)

    Getting "how fast cells actually grew" from noisy data needs care.
    Differentiating noisy measurements amplifies noise badly: a plain finite
    difference carries sigma ~= 0.15 g/L/h against a residual signal of
    sigma ~= 0.16 g/L/h -- a signal-to-noise ratio near 1, which leaves the ML
    model learning mostly static.

    So we use a Savitzky-Golay filter: it slides a small polynomial along the
    data and reports that polynomial's slope. We get a smoothed curve and a
    clean derivative in one step.
    """
    features, targets = [], []
    for b in batches:
        # Smoothing can undershoot slightly past zero; clip back to physical values.
        X_smooth = np.clip(savgol_filter(b["X"], SAVGOL_WINDOW, SAVGOL_POLY), 1e-6, None)
        S_smooth = np.clip(savgol_filter(b["S"], SAVGOL_WINDOW, SAVGOL_POLY), 0.0, None)
        dXdt_actual = savgol_filter(b["X"], SAVGOL_WINDOW, SAVGOL_POLY, deriv=1, delta=DT)

        dXdt_monod = mu_monod(S_smooth, mu_max, Ks) * X_smooth

        # The ML model sees the current STATE and predicts the correction.
        features.append(np.column_stack([S_smooth, X_smooth]))
        targets.append(dXdt_actual - dXdt_monod)

    return np.vstack(features), np.concatenate(targets)


# =============================================================================
# STEP 5 -- TRAIN THE ML RESIDUAL MODEL
# =============================================================================

def train_residual_model(features, targets, seed):
    """
    A small neural net: 2 inputs (substrate, biomass) -> 1 output (the correction).

    Deliberately small. We are not asking it to learn biology from scratch --
    the mechanistic model already did the heavy lifting. We only need it to
    learn a smooth, systematic bias. A big model would just memorise noise.

    We train N_ENSEMBLE copies from different random starting points and average
    them. Neural nets are sensitive to initialisation; averaging a few keeps one
    unlucky start from dominating the answer.
    """
    models = []
    for k in range(N_ENSEMBLE):
        net = make_pipeline(
            StandardScaler(),  # put S and X on comparable scales
            MLPRegressor(
                hidden_layer_sizes=(32, 32),
                activation="tanh",
                alpha=1e-3,
                max_iter=20000,
                tol=1e-9,
                n_iter_no_change=400,
                random_state=1000 * seed + k,
            ),
        )
        net.fit(features, targets)
        models.append(net)
    return models


def predict_correction(models, S, X, bounds):
    """
    Ask the ensemble for the correction at state (S, X).

    GUARDRAIL: we clamp the inputs to the range the models actually saw during
    training. Outside that range an ML model is guessing, and a wild guess would
    corrupt the simulation. Clamping makes it fall back to its nearest known
    behaviour instead.
    """
    (S_lo, S_hi), (X_lo, X_hi) = bounds
    q = np.array([[np.clip(S, S_lo, S_hi), np.clip(X, X_lo, X_hi)]])
    return float(np.mean([m.predict(q)[0] for m in models]))


# =============================================================================
# STEP 6 -- THE HYBRID MODEL
# =============================================================================

def simulate_hybrid(S0, mu_max, Ks, models, bounds, t_out):
    """
    Step the process forward in time using:

        dX/dt = [ Monod says this ]  +  [ ML says add this much ]
        dS/dt = -(1/Yield) * dX/dt

    Two things are worth noticing, because they ARE the hybrid idea:

    1. The ML correction feeds into the SUBSTRATE equation too. We do not let the
       ML invent cells for free -- whatever extra growth it predicts, the matching
       food gets eaten. Mass balance holds exactly, no matter what the net says.

    2. Hard physical limits are enforced every step: substrate can't go negative,
       growth can't go negative, and growth stops dead when the food runs out.

    3. The ML may not veto more than (1 - ML_TRUST_FLOOR) of the textbook rate.

    Guardrail 3 is worth explaining, because it fixes a real failure mode that
    this demo hits without it. The ML correction here is mostly negative (Monod
    over-predicts growth). Late in the batch, when substrate is nearly gone, the
    correction can grow just large enough to cancel the mechanistic term exactly.
    The net growth rate hits zero, and the simulation freezes at a fixed point --
    predicting that the cells stop growing while there is still food in the tank.
    That is not biology, it is an artefact of bolting an unconstrained correction
    onto a rate equation.

    Bounding how much the ML is allowed to subtract removes that fixed point: the
    rate can never be driven negative or pinned at exactly zero while substrate
    remains. Note the limit of this guarantee -- because the floor is multiplicative
    on a rate that itself vanishes as S -> 0, it does not guarantee completion in
    finite time. At S0 = 2 g/L the floor binds at every step and the batch still
    leaves substrate unconsumed. This is the hybrid philosophy in one line: the ML
    gets to adjust the answer, but physics decides what answers are admissible.

    We use a hand-written RK4 loop (rather than odeint) so that the ML call and
    the guardrails at each step are explicit and easy to read.
    """
    fine_t = np.arange(0.0, t_out[-1] + 1e-9, RK4_DT)

    def rhs(state):
        X, S = state
        S = max(S, 0.0)
        textbook = mu_monod(S, mu_max, Ks) * X
        rate = textbook + predict_correction(models, S, X, bounds)
        rate = max(rate, ML_TRUST_FLOOR * textbook)  # guardrail: bounded ML veto
        if S <= 1e-9:
            rate = 0.0            # guardrail: no food, no growth
        rate = max(rate, 0.0)     # guardrail: cells don't un-grow
        return np.array([rate, -rate / YIELD_XS])

    traj = np.zeros((len(fine_t), 2))
    state = np.array([X0, S0], dtype=float)
    traj[0] = state
    for i in range(1, len(fine_t)):
        h = fine_t[i] - fine_t[i - 1]
        k1 = rhs(state)
        k2 = rhs(state + 0.5 * h * k1)
        k3 = rhs(state + 0.5 * h * k2)
        k4 = rhs(state + h * k3)
        state = state + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        state[0] = max(state[0], 0.0)
        state[1] = max(state[1], 0.0)
        traj[i] = state

    # Report on the same time grid as everything else.
    return np.column_stack([
        np.interp(t_out, fine_t, traj[:, 0]),
        np.interp(t_out, fine_t, traj[:, 1]),
    ])


# =============================================================================
# PLOTTING
# =============================================================================

def plot_the_problem(batches, mu_max, Ks, fname=FIG_DIR + "plot1_the_problem.png"):
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.4))
    cmap = plt.cm.viridis(np.linspace(0.08, 0.86, len(batches)))

    worst_batch, worst_gap = None, -1.0
    for b, colour in zip(batches, cmap):
        mech = simulate_mechanistic(b["S0"], mu_max, Ks)
        every = 4  # thin the dots out so the lines stay readable
        axes[0].plot(T_GRID[::every], b["X"][::every], "o", ms=3.2, color=colour,
                     alpha=0.65, mew=0)
        axes[0].plot(T_GRID, mech[:, 0], "--", lw=2, color=colour,
                     label=f"S$_0$ = {b['S0']:.0f} g/L")
        axes[1].plot(T_GRID[::every], b["S"][::every], "o", ms=3.2, color=colour,
                     alpha=0.65, mew=0)
        axes[1].plot(T_GRID, mech[:, 1], "--", lw=2, color=colour)

        gap = np.max(np.abs(b["truth"][:, 0] - mech[:, 0]))
        if gap > worst_gap:
            worst_gap, worst_batch = gap, (b, mech)

    # Shade the mismatch on whichever batch the textbook model gets most wrong.
    b, mech = worst_batch
    axes[0].fill_between(T_GRID, b["X"], mech[:, 0], color="#e8613c", alpha=0.30,
                         zorder=0, label=f"worst gap: {worst_gap:.1f} g/L")

    axes[0].set_ylabel("Biomass  X  (g/L)")
    axes[1].set_ylabel("Substrate  S  (g/L)")
    for ax, title in zip(axes[:2], ["Cells over time", "Food over time"]):
        ax.set_xlabel("Time (h)")
        ax.set_title(title)
        ax.grid(alpha=0.25, ls=":")
    axes[0].legend(fontsize=8.5, loc="upper left", framealpha=0.9)

    # --- The panel that explains WHY it fails -------------------------------
    # Compare the two growth laws directly. Monod can only ever rise and flatten.
    # Haldane humps: past a certain point, more food makes things WORSE.
    S_axis = np.linspace(0, max(TRAIN_S0) * 1.05, 400)
    mu_true_curve = np.array([mu_haldane(s) for s in S_axis])
    mu_fit_curve = mu_monod(S_axis, mu_max, Ks)

    axes[2].plot(S_axis, mu_true_curve, "-", lw=2.8, color=C_TRUE,
                 label="reality (Haldane)")
    axes[2].plot(S_axis, mu_fit_curve, "--", lw=2.8, color=C_MECH,
                 label="best-fit textbook (Monod)")
    axes[2].fill_between(S_axis, mu_true_curve, mu_fit_curve, color="#e8613c",
                         alpha=0.20, zorder=0)
    peak_S = float(S_axis[np.argmax(mu_true_curve)])
    axes[2].axvline(peak_S, color="grey", ls=":", lw=1.4)
    axes[2].annotate(
        f"past {peak_S:.0f} g/L more food\nmakes growth WORSE\n(Monod can't bend down)",
        xy=(peak_S, mu_true_curve.max()),
        xytext=(peak_S * 1.02, mu_true_curve.max() * 0.42),
        fontsize=8.8, color="#333333",
    )
    for s0 in TRAIN_S0:
        axes[2].plot([s0], [0], marker="^", ms=7, color="#555555", clip_on=False)
    axes[2].set_xlabel("Substrate  S  (g/L)")
    axes[2].set_ylabel("Specific growth rate  $\\mu$  (1/h)")
    axes[2].set_title("WHY it fails: the growth law itself")
    axes[2].legend(fontsize=9, loc="lower right", framealpha=0.9)
    axes[2].grid(alpha=0.25, ls=":")
    axes[2].set_ylim(bottom=0)

    fig.suptitle(
        "PLOT 1 — The Problem:  dots = real data,  dashed = best-fit textbook (Monod) model\n"
        "This is Monod trying its hardest. It still can't reproduce the data, because it is "
        "structurally missing the physics of substrate inhibition.",
        fontsize=12, y=1.02,
    )
    fig.tight_layout()
    fig.savefig(fname, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return fname


def plot_the_payoff(truth, mech, hyb, mse, fname=FIG_DIR + "plot2_the_payoff.png"):
    fig = plt.figure(figsize=(13, 8.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1.0], hspace=0.33, wspace=0.24)

    # --- The money shot: biomass on the held-out batch ---
    ax = fig.add_subplot(gs[0, :])
    ax.plot(T_GRID, truth[:, 0], "o", ms=4.6, color=C_TRUE, alpha=0.75, mew=0,
            label="TRUE data (ground truth)")
    ax.plot(T_GRID, mech[:, 0], "--", lw=2.6, color=C_MECH,
            label=f"Mechanistic only  (MSE = {mse['mech_X']:.3f})")
    ax.plot(T_GRID, hyb[:, 0], "-", lw=2.8, color=C_HYB,
            label=f"HYBRID: mechanistic + ML  (MSE = {mse['hyb_X']:.3f})")
    ax.fill_between(T_GRID, truth[:, 0], mech[:, 0], color=C_MECH, alpha=0.16, zorder=0)
    ax.set_xlabel("Time (h)")
    ax.set_ylabel("Biomass  X  (g/L)")
    ax.set_title(f"Held-out scale-up batch:  S$_0$ = {TEST_S0:.0f} g/L "
                 f"(never seen in training)", fontsize=12.5, pad=10)
    ax.legend(fontsize=10.5, loc="upper left", framealpha=0.92)
    ax.grid(alpha=0.25, ls=":")

    # --- Substrate ---
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.plot(T_GRID, truth[:, 1], "o", ms=3.6, color=C_TRUE, alpha=0.7, mew=0, label="TRUE")
    ax2.plot(T_GRID, mech[:, 1], "--", lw=2.3, color=C_MECH, label="Mechanistic")
    ax2.plot(T_GRID, hyb[:, 1], "-", lw=2.5, color=C_HYB, label="Hybrid")
    ax2.set_xlabel("Time (h)")
    ax2.set_ylabel("Substrate  S  (g/L)")
    ax2.set_title("Food consumption", fontsize=11)
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.25, ls=":")

    # --- The numbers ---
    ax3 = fig.add_subplot(gs[1, 1])
    labels = ["Biomass X", "Substrate S"]
    xs = np.arange(2)
    w = 0.35
    ax3.bar(xs - w / 2, [mse["mech_X"], mse["mech_S"]], w, color=C_MECH, label="Mechanistic")
    ax3.bar(xs + w / 2, [mse["hyb_X"], mse["hyb_S"]], w, color=C_HYB, label="Hybrid")
    ax3.set_yscale("log")
    ax3.set_xticks(xs)
    ax3.set_xticklabels(labels)
    ax3.set_ylabel("Mean squared error  (log scale)")
    ax3.set_title(f"Hybrid is {mse['ratio_X']:.1f}x more accurate on biomass", fontsize=11)
    ax3.grid(alpha=0.25, ls=":", axis="y")
    for i, (m, h) in enumerate([(mse["mech_X"], mse["hyb_X"]), (mse["mech_S"], mse["hyb_S"])]):
        ax3.text(i - w / 2, m * 1.18, f"{m:.3f}", ha="center", fontsize=8.5)
        ax3.text(i + w / 2, h * 1.18, f"{h:.3f}", ha="center", fontsize=8.5)
    # Headroom so the bar labels don't collide with the title, and the legend
    # sits clear of the tallest bar.
    lo = min(mse["hyb_X"], mse["hyb_S"])
    hi = max(mse["mech_X"], mse["mech_S"])
    ax3.set_ylim(lo / 3.0, hi * 6.0)
    ax3.legend(fontsize=9, loc="upper left", framealpha=0.92)

    fig.suptitle(
        "PLOT 2 — The Payoff:  the hybrid model tracks reality in conditions it was never trained on",
        fontsize=13, y=0.975,
    )
    fig.savefig(fname, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return fname


# =============================================================================
# ONE FULL RUN OF THE PIPELINE
# =============================================================================

def run_pipeline(seed, verbose=True, make_plots=True):
    rng = np.random.default_rng(seed)
    out = {}

    # ---- Step 1: data -------------------------------------------------------
    if verbose:
        banner("STEP 1 — Create synthetic 'real' fermentation data")
        say("""
            We're inventing lab data. The 'real' organism follows Haldane kinetics:
            it grows slowly when food is scarce (starving) AND slowly when food is
            too plentiful (toxic). We run 5 batches, each starting with a different
            amount of food, and sprinkle in sensor noise so it looks like real
            measurements rather than a perfect curve.
        """)
    batches = generate_training_data(rng)
    if verbose:
        for b in batches:
            print(f"    batch S0 = {b['S0']:5.1f} g/L  ->  final biomass "
                  f"{b['truth'][-1, 0]:5.2f} g/L")
        print()

    # ---- Step 2: fit mechanistic model -------------------------------------
    if verbose:
        banner("STEP 2 — Fit the mechanistic ('textbook') model")
        say("""
            Now we play the role of a scientist who does NOT know about the toxicity
            effect. We reach for Monod kinetics -- the standard textbook equation --
            and fit its two knobs (mu_max and Ks) to the data as well as they can
            possibly be fitted. This is our honest best effort with simple science.
        """)
    mu_fit, Ks_fit = fit_monod(batches)
    out["mu_fit"], out["Ks_fit"] = mu_fit, Ks_fit
    if verbose:
        print(f"    Fitted Monod:   mu_max = {mu_fit:.4f} 1/h     Ks = {Ks_fit:.4f} g/L")
        print(f"    True Haldane:   mu_max = {MU_MAX_TRUE:.4f} 1/h     "
              f"Ks = {KS_TRUE:.4f} g/L    Ki = {KI_TRUE:.4f} g/L")
        say("""
            Notice the fitted numbers do NOT match the true ones, and that is expected.
            Monod is the wrong shape, so the fit lands on a compromise: whatever values
            minimise the damage on average. These are 'effective' parameters, not real
            biology. This is exactly what happens with real fermentation models.
        """)

    # ---- Step 3: plot the problem ------------------------------------------
    if make_plots:
        if verbose:
            banner("STEP 3 — Plot #1: show the problem")
            say("""
                Plotting the data against the best-fit textbook model. The visible gap
                between dots and dashed lines is the whole reason this project exists.
                No amount of re-tuning mu_max and Ks closes it -- the equation is simply
                missing a piece of physics.
            """)
        f1 = plot_the_problem(batches, mu_fit, Ks_fit)
        out["plot1"] = f1
        if verbose:
            print(f"    saved -> {f1}\n")

    # ---- Step 4: residuals --------------------------------------------------
    if verbose:
        banner("STEP 4 — Measure the mistakes (compute residuals)")
        say("""
            At every moment we ask: how fast did the cells ACTUALLY grow, and how fast
            did Monod predict they would? The difference is the residual -- a direct
            measurement of the equation's error.
        """)
    features, targets = build_residual_dataset(batches, mu_fit, Ks_fit)
    bounds = ((features[:, 0].min(), features[:, 0].max()),
              (features[:, 1].min(), features[:, 1].max()))
    out["bounds"] = bounds
    if verbose:
        print(f"    {len(targets)} residual samples collected")
        print(f"    residual range: {targets.min():+.3f} to {targets.max():+.3f} g/L/h "
              f"(mean {targets.mean():+.3f})")
        say("""
            The residuals are mostly NEGATIVE. That means Monod consistently predicts
            faster growth than really happens -- precisely because it doesn't know that
            high substrate is toxic. That's a systematic, learnable pattern, not
            random error.
        """)

    # ---- Step 5: train the residual model -----------------------------------
    if verbose:
        banner("STEP 5 — Train the AI to learn ONLY the mistakes")
        say("""
            Now we train a small neural network. Note carefully what it is NOT doing:
            it is not predicting growth. It is predicting the CORRECTION -- given the
            current food and cell levels, how wrong is the textbook equation right now?

            That is a far easier job than learning biology from scratch, which is why a
            tiny network trained on 5 batches can do it.
        """)
    models = train_residual_model(features, targets, seed)
    r2 = float(np.mean([m.score(features, targets) for m in models]))
    out["r2"] = r2
    if verbose:
        print(f"    residual model R^2 on training data: {r2:.4f}")
        print(f"    (1.0 = predicts the equation's errors perfectly)\n")

    # ---- Steps 6 & 7: hybrid on the held-out batch --------------------------
    if verbose:
        banner("STEP 6 & 7 — Build the hybrid and test it on unseen conditions")
        say(f"""
            The real test. We simulate a brand-new batch starting at {TEST_S0:.0f} g/L --
            a concentration that appears in NONE of the training batches. This stands in
            for 'we changed the process, will the model still hold?'

            Three predictions get compared: the truth, the textbook model alone, and the
            hybrid (textbook + learned correction, marched forward in time together).

            The hybrid runs under physical guardrails: mass is conserved, nothing goes
            negative, growth stops when food does, and -- importantly -- the ML is not
            allowed to cancel the textbook rate outright. Without that last bound the
            correction can exactly null out the growth term late in the batch and freeze
            the simulation with food still in the tank. Physics decides what predictions
            are admissible; the ML only adjusts within that.
        """)
    truth_test = simulate_truth(TEST_S0)
    mech_test = simulate_mechanistic(TEST_S0, mu_fit, Ks_fit)
    hyb_test = simulate_hybrid(TEST_S0, mu_fit, Ks_fit, models, bounds, T_GRID)

    mse = {
        "mech_X": float(np.mean((mech_test[:, 0] - truth_test[:, 0]) ** 2)),
        "hyb_X":  float(np.mean((hyb_test[:, 0] - truth_test[:, 0]) ** 2)),
        "mech_S": float(np.mean((mech_test[:, 1] - truth_test[:, 1]) ** 2)),
        "hyb_S":  float(np.mean((hyb_test[:, 1] - truth_test[:, 1]) ** 2)),
    }
    mse["ratio_X"] = mse["mech_X"] / max(mse["hyb_X"], 1e-12)
    mse["ratio_S"] = mse["mech_S"] / max(mse["hyb_S"], 1e-12)
    out["mse"] = mse

    # A metric a plant engineer would actually care about.
    def exhaustion_time(S_series):
        below = np.flatnonzero(S_series < 0.05)
        return T_GRID[below[0]] if below.size else np.nan
    out["t_true"] = exhaustion_time(truth_test[:, 1])
    out["t_mech"] = exhaustion_time(mech_test[:, 1])
    out["t_hyb"] = exhaustion_time(hyb_test[:, 1])

    if verbose:
        print("    PREDICTION ERROR ON THE HELD-OUT BATCH (lower is better)")
        print("    " + "-" * 60)
        print(f"    {'':<22}{'Biomass MSE':>16}{'Substrate MSE':>18}")
        print(f"    {'Mechanistic only':<22}{mse['mech_X']:>16.4f}{mse['mech_S']:>18.4f}")
        print(f"    {'Hybrid':<22}{mse['hyb_X']:>16.4f}{mse['hyb_S']:>18.4f}")
        print("    " + "-" * 60)
        print(f"    {'Improvement':<22}{mse['ratio_X']:>15.1f}x{mse['ratio_S']:>17.1f}x")
        print()

    # ---- Step 8: the payoff plot -------------------------------------------
    if make_plots:
        if verbose:
            banner("STEP 8 — Plot #2: the payoff")
        f2 = plot_the_payoff(truth_test, mech_test, hyb_test, mse)
        out["plot2"] = f2
        if verbose:
            print(f"    saved -> {f2}\n")

    return out


# =============================================================================
# ROBUSTNESS CHECK
# =============================================================================

def check_seeds(n):
    banner(f"ROBUSTNESS CHECK — re-running the whole pipeline on {n} noise seeds")
    say("""
        A single good result could always be luck. Here we regenerate the noisy data,
        refit, retrain and retest from scratch on several different random seeds, and
        report the improvement each time.
    """)
    ratios = []
    for s in range(n):
        r = run_pipeline(seed=s, verbose=False, make_plots=False)
        ratios.append(r["mse"]["ratio_X"])
        print(f"    seed {s}:  biomass MSE improvement = {r['mse']['ratio_X']:7.1f}x"
              f"   (residual R^2 = {r['r2']:.3f})")
    ratios = np.array(ratios)
    print()
    print(f"    worst  : {ratios.min():6.1f}x")
    print(f"    median : {np.median(ratios):6.1f}x")
    print(f"    best   : {ratios.max():6.1f}x")
    print(f"    hybrid won on {int((ratios > 1).sum())}/{n} seeds")
    print()


# =============================================================================
# FINAL SUMMARY
# =============================================================================

def print_summary(res):
    banner("WHAT JUST HAPPENED — and how it maps to the real Lemnisca idea")

    mse = res["mse"]
    say(f"""
        We built a 'flight simulator' for a fermentation process, then flew it into
        conditions it had never seen and checked whether it still told the truth.
    """)

    print("  THE RESULT")
    print("  " + "-" * 74)
    print(f"    On a held-out batch starting at {TEST_S0:.0f} g/L substrate:")
    print(f"      textbook model alone : biomass MSE = {mse['mech_X']:.4f}")
    print(f"      hybrid model         : biomass MSE = {mse['hyb_X']:.4f}")
    print(f"      -> the hybrid is {mse['ratio_X']:.1f}x more accurate on cells, "
          f"{mse['ratio_S']:.1f}x on substrate")
    print()
    def fmt_time(t, ref=None):
        if np.isnan(t):
            return "never finishes within the simulated window"
        return f"{t:.2f} h" + ("" if ref is None else f"  ({t - ref:+.2f} h off)")

    print(f"    Put in terms an engineer would care about -- when does the food run out?")
    print(f"      reality              : {fmt_time(res['t_true'])}")
    print(f"      textbook model says  : {fmt_time(res['t_mech'], res['t_true'])}")
    print(f"      hybrid model says    : {fmt_time(res['t_hyb'], res['t_true'])}")
    print("  " + "-" * 74)
    print()

    print("  THE MAPPING BACK TO LEMNISCA")
    print("  " + "-" * 74)
    rows = [
        ("Monod equations + mass balance",
         "SCIENCE GUARDRAILS — fixed, textbook, the same for everyone. Keeps the "
         "prediction physically legal: mass is conserved, nothing goes negative, "
         "growth stops when food does."),
        ("The ML residual model",
         "AI FINE-TUNING — trained on this particular organism's real data. It never "
         "predicts growth itself, only the gap between textbook and reality. That is "
         "why a tiny model trained on 5 batches is enough."),
        ("mechanistic + ML, integrated together",
         "THE FLIGHT SIMULATOR — a model you can fly into new conditions and get "
         "trustworthy answers from, because physics holds the structure and the AI "
         "supplies the organism-specific detail."),
        ("The held-out 23 g/L batch",
         "SCALE-UP PREDICTION — the one that actually matters. Anyone can fit data "
         "they've already seen; the test is a run you have never done."),
    ]
    for code, meaning in rows:
        print(f"    {code}")
        for line in textwrap.wrap(meaning, width=68):
            print(f"        {line}")
        print()

    print("  THE HONEST CAVEAT")
    print("  " + "-" * 74)
    say("""
        The held-out batch (23 g/L) sits BETWEEN training batches (18 and 28 g/L), so
        the ML is interpolating, not extrapolating. That is a deliberate and honest
        choice. In a batch fermentation, substrate and biomass move together along a
        line set by the mass balance, so each batch traces roughly one line through the
        model's input space -- and a model asked about a line far outside the ones it
        trained on is guessing.

        This is not a footnote; it is the central practical lesson. A hybrid model buys
        you reliable interpolation across the conditions your experiments spanned, plus
        physics that stays sane outside them. It does not buy you free extrapolation.
        Which is precisely why choosing WHICH experiments to run is the real problem in
        biomanufacturing -- and why a company like Lemnisca cares about experiment
        design as much as about modelling.
    """)


# =============================================================================
# MAIN
# =============================================================================

def main():
    ap = argparse.ArgumentParser(description="Mini hybrid fermentation model demo")
    ap.add_argument("--check-seeds", type=int, default=0, metavar="N",
                    help="also re-run the pipeline on N noise seeds to verify robustness")
    args = ap.parse_args()

    print(__doc__.split("RUN IT")[0])

    res = run_pipeline(seed=SEED, verbose=True, make_plots=True)
    print_summary(res)

    if args.check_seeds:
        check_seeds(args.check_seeds)

    banner("DONE")
    print(f"    {res['plot1']}   <- the problem")
    print(f"    {res['plot2']}   <- the payoff")
    print()


if __name__ == "__main__":
    main()
