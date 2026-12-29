"""Generate Panel (a) of Figure 1: exact marginal-5% vs conditional-at-B=9 failure rates."""
from math import comb
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
N, K = 15, 9
TAU_NUM, TAU_DEN = 9, 10

negs = list(range(0, 7))  # 7+ negatives have Pr(E_9) = 0
marg = []
cond = []
for b in negs:
    M = N - b
    pe = comb(M, K) / comb(N, K)
    fails = 2 * M * TAU_DEN < TAU_NUM * (N + M)
    marg.append(100.0 * (pe if fails else 0.0))
    cond.append(100.0 if (fails and pe > 0) else 0.0)

# Exact sanity assertions
assert abs(marg[3] - 100.0 * 220 / 5005) < 1e-12
assert max(marg) < 5.0
assert cond[2] == 0.0 and cond[3] == 100.0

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

fig, ax = plt.subplots(figsize=(3.42, 1.92))
fig.subplots_adjust(left=0.145, right=0.975, top=0.73, bottom=0.225)

navy, orange, gray = "#20456B", "#AD4710", "#555969"
w = 0.37
x = list(range(len(negs)))

ax.set_axisbelow(True)
ax.grid(axis="y", color="#E0E4E8", lw=0.55)
ax.bar([i - w / 2 for i in x], marg, width=w, color=navy, label=r"Marginal $\Pr_Y(M)$", zorder=3)
ax.bar([i + w / 2 for i in x], cond, width=w, color=orange, label=r"Timely $\Pr_Y(M \mid E_9)$", zorder=3)
ax.axhline(5.0, color=gray, ls="--", lw=0.85, zorder=2)
ax.text(0.05, 8.8, r"Target $\delta = 5\%$", fontsize=6.6, color=gray)

# Direct callouts for the decisive 3-negative bar
ax.text(3 - w / 2, marg[3] + 3.0, "4.4%", ha="center", va="bottom", fontsize=6.4, color=navy, weight="bold")
ax.text(3 + w / 2, 102.5, "100%", ha="center", va="bottom", fontsize=6.3, color=orange, weight="bold")
ax.text(4 + w / 2, 102.5, "100%", ha="center", va="bottom", fontsize=6.0, color=orange)

ax.set_xticks(x)
ax.set_xticklabels([str(b) for b in negs], fontsize=7.5)
ax.set_yticks([0, 25, 50, 75, 100])
ax.set_yticklabels(["0", "25", "50", "75", "100%"], fontsize=7.2)
ax.set_ylim(0, 117)
ax.set_xlabel(r"Negative keys among $n=15$ ($B=9$, $\tau=.90$)", fontsize=7.5, labelpad=2)
ax.set_ylabel("Failure (%)", fontsize=7.5, labelpad=2)
ax.set_title("(a) Valid marginal plan ($4.40\\% \\to 100\\%$)", loc="left", fontsize=7.9, weight="bold", pad=17)
ax.legend(loc="upper center", bbox_to_anchor=(0.48, 1.18), ncol=2, frameon=False,
          fontsize=6.5, handlelength=1.1, handletextpad=0.35, columnspacing=0.9)

fig.savefig(ROOT / "paper" / "marginal_trap.pdf", metadata={"CreationDate": None, "ModDate": None})
fig.savefig(ROOT / "coordination" / "marginal_trap_preview.png", dpi=180)
print("Saved paper/marginal_trap.pdf and coordination/marginal_trap_preview.png")
