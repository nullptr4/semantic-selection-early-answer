"""Generate Figure 3: stacked token savings across descriptive 10-70% and pre-registered 80-125% cuts."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
ver = json.loads((ROOT / "coordination" / "revision_verified.json").read_text(encoding="utf-8"))
rb = ver["budgets"]["revision_budget"]
cc = ver["budgets"]["client_contracts"]

cuts = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 125]
root_pct, pref_pct, cont_pct = [], [], []
for c in cuts:
    src = rb[str(c)] if c <= 70 else cc[str(c)]
    base = src["base"]
    br = src["by_reason"]
    assert br["batch"] == 0
    root_pct.append(100.0 * br["root"] / base)
    pref_pct.append(100.0 * br["prefix"] / base)
    cont_pct.append(100.0 * br["continuation"] / base)

plt.rcParams.update({
    "pdf.fonttype": 42,
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.65,
    "axes.edgecolor": "#5e6871",
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
})

fig, ax = plt.subplots(figsize=(3.48, 2.22))
fig.subplots_adjust(left=0.145, right=0.985, top=0.81, bottom=0.22)

navy, teal, orange, gray = "#20456B", "#00796D", "#AD4710", "#555969"
x = list(range(len(cuts)))
w = 0.72

ax.axvspan(-0.52, 6.5, color="#EEF2F5", lw=0, zorder=0)
ax.axvline(6.5, color="#7A8691", ls="--", lw=0.85, zorder=2)
ax.set_axisbelow(True)
ax.grid(axis="y", color="#DCE1E6", lw=0.55, zorder=1)

b1 = root_pct
b2 = [a + b for a, b in zip(root_pct, pref_pct)]
ax.bar(x, root_pct, width=w, color=navy, label="Root ($B<L$)", zorder=3)
ax.bar(x, pref_pct, width=w, bottom=b1, color=teal, label="Prefix dual", zorder=3)
ax.bar(x, cont_pct, width=w, bottom=b2, color=orange, label="Continuation", zorder=3)

# Regime headers
ax.text(3.0, 104.5, "Descriptive (10–70%)\n43.6% saved", ha="center", va="bottom",
        fontsize=6.4, color="#334150", weight="bold")
ax.text(9.0, 104.5, "Pre-reg. (80–125%)\n0.79% saved", ha="center", va="bottom",
        fontsize=6.4, color="#334150", weight="bold")

# Callout at 70% (zero root, pure incremental dual pruning)
tot70 = root_pct[6] + pref_pct[6] + cont_pct[6]
ax.annotate("17.8%\n(0 root)", xy=(6, tot70), xytext=(6.25, 42),
            ha="center", va="bottom", fontsize=6.1, color=teal, weight="bold",
            arrowprops=dict(arrowstyle="-", color=teal, lw=0.75))

ax.set_xticks(x)
ax.set_xticklabels([f"{c}" for c in cuts], fontsize=6.5, rotation=0)
ax.set_yticks([0, 25, 50, 75, 100])
ax.set_yticklabels(["0", "25", "50", "75", "100%"], fontsize=7.1)
ax.set_ylim(0, 121)
ax.set_xlim(-0.55, len(cuts) - 0.45)
ax.set_xlabel("Budget cutoff (% of census padded tokens)", fontsize=7.5, labelpad=3)
ax.set_ylabel("Baseline tokens saved (%)", fontsize=7.5, labelpad=2)
ax.legend(loc="upper center", bbox_to_anchor=(0.48, 1.24), ncol=3, frameon=False,
          fontsize=6.4, handlelength=1.0, handletextpad=0.32, columnspacing=0.75)

fig.savefig(ROOT / "paper" / "budgets.pdf", metadata={"CreationDate": None, "ModDate": None})
fig.savefig(ROOT / "coordination" / "budget_preview.png", dpi=180)
print("Saved paper/budgets.pdf and coordination/budget_preview.png")
