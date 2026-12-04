"""Figure for the CS238 report: solver quality vs compute, reversal cost 10.

Run from the repo root after writeup/juli/solver_table.py (needs matplotlib):
    python writeup/juli/plot_solvers.py
SARSOP is solved offline (10 or 60 s per setting, labelled) and then acts in
milliseconds; the exact planner builds its table in 0.06-0.32 s per setting.
Reads writeup/juli/solver_table.csv; writes
writeup/juli/CS238_Final_Project/solvers.png.
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
PROFILES = [("immediate", "Immediate replies"), ("default", "Default delay"),
            ("fixed_3", "Fixed 3-step delay")]
STYLE = {"pomcp": ("tab:red", "o", "POMCP"), "despot": ("tab:blue", "s", "DESPOT"),
         "sarsop": ("tab:green", "^", "SARSOP")}


def budget_label(name):
    budget = name.rsplit("_", 1)[1]
    return f"{budget[:-1]} s offline" if budget.endswith("s") else f"{int(budget):,}"


def main():
    rows = [r for r in csv.DictReader(open(HERE / "solver_table.csv"))
            if r["reversal_cost"] == "10"]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True, sharex=True, layout="constrained")
    for ax, (profile, title) in zip(axes, PROFILES):
        ax.axhline(0, color="black", lw=1)
        ax.text(0.3, 1.0, "exact planner", fontsize=8, va="bottom")
        for solver, (color, marker, label) in STYLE.items():
            sel = sorted((r for r in rows if r["delay_profile"] == profile and
                          r["policy"].startswith(solver)),
                         key=lambda r: float(r["seconds_per_episode"]))
            if not sel:
                continue
            x = [max(float(r["seconds_per_episode"]), 0.01) for r in sel]
            y = [float(r["gap_to_planner"]) for r in sel]
            err = [[yy - float(r["gap_ci_low"]) for yy, r in zip(y, sel)],
                   [float(r["gap_ci_high"]) - yy for yy, r in zip(y, sel)]]
            ax.errorbar(x, y, yerr=err, color=color, marker=marker, lw=1, capsize=2,
                        label=label)
            for i, (xx, yy, r) in enumerate(zip(x, y, sel)):
                offset = {"sarsop": (4, -10 - 9 * i), "despot": (4, 5)}.get(solver, (4, -10))
                ax.annotate(budget_label(r["policy"]), (xx, yy), textcoords="offset points",
                            xytext=offset, fontsize=7, color=color)
        ax.set_xscale("log")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("online decision time per episode (s)")
    axes[0].set_ylabel("reward gap to exact planner")
    axes[0].legend(fontsize=8, loc="lower right")
    fig.savefig(HERE / "CS238_Final_Project" / "solvers.png", dpi=200)


if __name__ == "__main__":
    main()
