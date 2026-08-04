"""
Two figures for the README that visualize what control_experiments.py found:
    plot4_retraction.png  -- hybrid vs pure-ML, per seed x condition
    plot5_guardrail.png   -- what actually prevents stalling

Run after control_experiments.py (needs verify_audit.json).
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

C_HYB, C_PURE, C_MECH, C_WARN, C_TRUE = (
    "#0F9B8E", "#7C5CD6", "#E8613C", "#B4741A", "#1B1B1B",
)

d = json.load(open("verify_audit.json"))
cells = d["cells"]
seeds = d["seeds"]
cond = d["cond"]


def fig_retraction():
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    grid = np.zeros((len(seeds), len(cond)))
    for c in cells:
        i, j = seeds.index(c["seed"]), cond.index(c["S0"])
        grid[i, j] = 1.0 if c["hyb"] < c["pure"] else 0.0

    cmap = matplotlib.colors.ListedColormap([C_PURE, C_HYB])
    ax.imshow(grid, cmap=cmap, vmin=0, vmax=1, aspect="auto")

    for i in range(len(seeds)):
        for j in range(len(cond)):
            c = [c for c in cells if c["seed"] == seeds[i] and c["S0"] == cond[j]][0]
            win = c["hyb"] < c["pure"]
            ax.text(j, i, "H" if win else "P", ha="center", va="center",
                    fontsize=12, fontweight="bold",
                    color="white" if win else "white")

    ax.set_xticks(range(len(cond)))
    ax.set_xticklabels([f"S₀={int(s)}" for s in cond], fontsize=11)
    ax.set_yticks(range(len(seeds)))
    ax.set_yticklabels([f"seed {s}" for s in seeds], fontsize=10)
    ax.set_xlabel("held-out starting condition", fontsize=10.5)

    # highlight seed 4's row -- the one that was plotted and made default
    idx4 = seeds.index(4)
    ax.add_patch(plt.Rectangle((-.5, idx4 - .5), len(cond), 1, fill=False,
                                edgecolor=C_WARN, lw=3))
    ax.annotate("this row was the plotted default", xy=(len(cond) - 0.5, idx4),
                xytext=(len(cond) + 0.15, idx4), fontsize=10, color=C_WARN,
                va="center", annotation_clip=False)

    wins = int(grid.sum())
    total = grid.size
    ax.set_title(f"Hybrid beats a matched pure-ML control on {wins} of {total} "
                 f"seed × condition cells", fontsize=13, pad=14)

    handles = [plt.Rectangle((0, 0), 1, 1, color=C_HYB, label="hybrid wins (H)"),
              plt.Rectangle((0, 0), 1, 1, color=C_PURE, label="pure ML wins (P)")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.18),
             ncol=2, frameon=False, fontsize=10.5)

    fig.tight_layout()
    fig.savefig("figures/plot4_retraction.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig_guardrail():
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    valid = [c for c in cells if c["t_true"] is not None]
    n = len(valid)

    rows = [
        ("Hybrid + trust floor", sum(1 for c in valid if c["t_hyb"] is None), C_HYB),
        ("Hybrid, no floor", sum(1 for c in valid if c["t_hyb_nofloor"] is None), C_WARN),
        ("Pure ML, no floor", sum(1 for c in valid if c["t_pure"] is None), C_WARN),
        ("Pure ML + analogous floor", sum(1 for c in valid if c["t_pure_floored"] is None), C_HYB),
    ]
    ys = np.arange(len(rows))[::-1]
    vals = [r[1] for r in rows]
    colors = [r[2] for r in rows]

    ax.barh(ys, vals, color=colors, height=0.58, zorder=3, left=0.35)
    ax.set_xlim(0, n * 1.22)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], fontsize=12.5)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(f"rollouts that never exhaust substrate  (of {n})", fontsize=11)
    ax.grid(axis="x", alpha=0.25, ls=":", zorder=0)
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)

    for y, v in zip(ys, vals):
        ax.text(v + n * 0.025, y, f"{v}/{n}", va="center", fontsize=14, fontweight="bold")

    ax.set_title("What actually prevents stalling: the guardrail, not the growth law",
                fontsize=13.5, pad=16)
    fig.text(0.5, 0.015, "same rate floor  →  same result, with or without physics",
             ha="center", fontsize=10.5, color="#666666")

    fig.tight_layout(rect=[0, 0.05, 1, 1])
    fig.savefig("figures/plot5_guardrail.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_retraction()
    fig_guardrail()
    print("wrote figures/plot4_retraction.png, figures/plot5_guardrail.png")
