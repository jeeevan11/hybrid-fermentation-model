"""
Verification of the three critical audit findings, run directly.

  A. Does the extrapolation advantage (hybrid >> pure ML above the training
     range) survive reseeding, or is it a seed-4 artefact?
  B. Is the "physical validity" win attributable to the mechanistic backbone,
     or to the ML_TRUST_FLOOR that only the hybrid receives?
  C. If the pure-ML control is given an ANALOGOUS floor, does its stalling stop?

Outputs verify_audit.json
"""
import json
import numpy as np

import hybrid_fermentation_demo as H
import benchmark as B

SEEDS = list(range(9))
COND = [23.0, 40.0, 44.0, 48.0]
MU_MIN = 0.02          # 1/h  symmetric floor for the unstructured control


def simulate_pure_ml_floored(S0, nets, bounds, t_out, mu_min=MU_MIN):
    """Pure-ML rollout with a floor analogous to the hybrid's trust floor.

    The hybrid floors its rate at 0.20 * (Monod rate). An unstructured model has
    no mechanistic reference rate, so the closest analogue is a small minimum
    specific growth rate while substrate remains: rate >= mu_min * X.
    """
    fine_t = np.arange(0.0, t_out[-1] + 1e-9, H.RK4_DT)
    (S_lo, S_hi), (X_lo, X_hi) = bounds

    def rhs(state):
        X, S = state
        S = max(S, 0.0)
        q = np.array([[np.clip(S, S_lo, S_hi), np.clip(X, X_lo, X_hi)]])
        rate = float(np.mean([m.predict(q)[0] for m in nets]))
        rate = max(rate, mu_min * X)          # <-- the symmetric guardrail
        if S <= 1e-9:
            rate = 0.0
        rate = max(rate, 0.0)
        return np.array([rate, -rate / H.YIELD_XS])

    traj = np.zeros((len(fine_t), 2))
    st = np.array([H.X0, S0], float)
    traj[0] = st
    for i in range(1, len(fine_t)):
        h = fine_t[i] - fine_t[i - 1]
        k1 = rhs(st); k2 = rhs(st + .5 * h * k1)
        k3 = rhs(st + .5 * h * k2); k4 = rhs(st + h * k3)
        st = st + (h / 6.) * (k1 + 2 * k2 + 2 * k3 + k4)
        st[0] = max(st[0], 0.); st[1] = max(st[1], 0.)
        traj[i] = st
    return np.column_stack([np.interp(t_out, fine_t, traj[:, 0]),
                            np.interp(t_out, fine_t, traj[:, 1])])


def exhaust(series):
    hit = np.flatnonzero(series < 0.05)
    return float(H.T_GRID[hit[0]]) if hit.size else None


def main():
    out = {"cond": COND, "seeds": SEEDS, "cells": []}
    print(f"{'seed':>4} {'S0':>5} {'mech':>9} {'pure':>9} {'hybrid':>9} "
          f"{'hyb_nofloor':>12} {'pure_floored':>13}  winner")
    print("-" * 88)

    for seed in SEEDS:
        sysm = B.fit_everything(seed)
        for S0 in COND:
            truth = H.simulate_truth(S0)
            mech = H.simulate_mechanistic(S0, sysm["mu"], sysm["Ks"])
            hyb = H.simulate_hybrid(S0, sysm["mu"], sysm["Ks"],
                                    sysm["residual_nets"], sysm["bounds"], H.T_GRID)
            pure = B.simulate_pure_ml(S0, sysm["direct_nets"], sysm["bounds"], H.T_GRID)

            saved = H.ML_TRUST_FLOOR
            H.ML_TRUST_FLOOR = 0.0
            hyb_nf = H.simulate_hybrid(S0, sysm["mu"], sysm["Ks"],
                                       sysm["residual_nets"], sysm["bounds"], H.T_GRID)
            H.ML_TRUST_FLOOR = saved

            pure_fl = simulate_pure_ml_floored(S0, sysm["direct_nets"],
                                               sysm["bounds"], H.T_GRID)

            def mse(p): return float(np.mean((p[:, 0] - truth[:, 0]) ** 2))
            cell = {
                "seed": seed, "S0": S0,
                "mech": mse(mech), "pure": mse(pure), "hyb": mse(hyb),
                "hyb_nofloor": mse(hyb_nf), "pure_floored": mse(pure_fl),
                "t_true": exhaust(truth[:, 1]),
                "t_hyb": exhaust(hyb[:, 1]),
                "t_pure": exhaust(pure[:, 1]),
                "t_hyb_nofloor": exhaust(hyb_nf[:, 1]),
                "t_pure_floored": exhaust(pure_fl[:, 1]),
            }
            out["cells"].append(cell)
            w = "HYBRID" if cell["hyb"] < cell["pure"] else "pure ML"
            print(f"{seed:>4} {S0:>5.0f} {cell['mech']:>9.4f} {cell['pure']:>9.4f} "
                  f"{cell['hyb']:>9.4f} {cell['hyb_nofloor']:>12.4f} "
                  f"{cell['pure_floored']:>13.4f}  {w}")

    C = out["cells"]
    print("\n" + "=" * 88)
    print("A. EXTRAPOLATION ADVANTAGE ACROSS SEEDS  (hybrid vs pure ML)")
    for S0 in COND:
        g = [c for c in C if c["S0"] == S0]
        wins = sum(1 for c in g if c["hyb"] < c["pure"])
        mh = float(np.mean([c["hyb"] for c in g]))
        mp = float(np.mean([c["pure"] for c in g]))
        med_h = float(np.median([c["hyb"] for c in g]))
        med_p = float(np.median([c["pure"] for c in g]))
        print(f"  S0={S0:>4.0f}: hybrid wins {wins}/{len(g)} | mean hyb={mh:8.4f} "
              f"pure={mp:8.4f} | median hyb={med_h:7.4f} pure={med_p:7.4f}")
    tot = sum(1 for c in C if c["hyb"] < c["pure"])
    print(f"  OVERALL: hybrid beats pure ML on {tot}/{len(C)} cells")

    print("\nB. WHO PREVENTS THE STALL?  (of conditions where truth exhausts)")
    valid = [c for c in C if c["t_true"] is not None]
    for k, lbl in [("t_hyb", "hybrid (with floor)"), ("t_hyb_nofloor", "hybrid (NO floor)"),
                   ("t_pure", "pure ML (no floor)"), ("t_pure_floored", "pure ML (WITH floor)")]:
        n = sum(1 for c in valid if c[k] is None)
        print(f"  {lbl:<26} stalls {n}/{len(valid)}")

    print("\nC. DOES THE FLOOR COST THE CONTROL ACCURACY?  (S0=23)")
    g = [c for c in C if c["S0"] == 23.0]
    print(f"  pure ML median MSE  unfloored={np.median([c['pure'] for c in g]):.4f}  "
          f"floored={np.median([c['pure_floored'] for c in g]):.4f}")

    with open("verify_audit.json", "w") as f:
        json.dump(out, f, indent=1)
    print("\nwrote verify_audit.json")


if __name__ == "__main__":
    main()
