"""Fig. 1: the agents and the shared research graph."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams["font.family"] = "Times New Roman"
fig, ax = plt.subplots(figsize=(3.5, 3.55))
ax.set(xlim=(0, 100), ylim=(0, 102))
ax.axis("off")
INK, GREEN, PALE = "#1b1b1b", "#1f4e43", "#e7efec"


def box(x, y, w, h, title, sub="", fill="white", color=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.6", fc=fill, ec=GREEN, lw=.9))
    ax.text(x + w / 2, y + h / 2 + (2.3 if sub else 0), title, ha="center", va="center", fontsize=8, weight="bold", color=color)
    if sub:
        ax.text(x + w / 2, y + h / 2 - 2.7, sub, ha="center", va="center", fontsize=6.6, color=color)


def arrow(a, b, style="-|>", dashed=False, bend=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=7, lw=.9, color=INK, shrinkA=0, shrinkB=0,
                                 ls=(0, (3, 2)) if dashed else "-", connectionstyle=f"arc3,rad={bend}"))


box(20, 92, 42, 9, "Research question")
steps = [("Planning agent", "subject, sub-questions"), ("Search agents", "papers, web, tables, in parallel"),
         ("Verification agent", "similarity, then NLI"), ("Synthesis agent", "writes from claims"), ("Citation agent", "tests and numbers citations")]
y = [76, 60, 44, 28, 12]
for (title, sub), b in zip(steps, y):
    box(20, b, 42, 11, title, sub)
box(20, 0, 42, 8, "Traceable report", fill=PALE)
arrow((41, 92), (41, 87))
for top, below in zip(y, y[1:]):
    arrow((41, top), (41, below + 11))
arrow((41, 12), (41, 8))
box(77, 12, 22, 75, "", fill=GREEN)
ax.text(88, 60, "Shared\nresearch\ngraph", ha="center", va="center", fontsize=8.5, weight="bold", color="white")
ax.text(88, 38, "query\nsub-questions\nsources\nclaims\nlinks", ha="center", va="center", fontsize=7, color="white", linespacing=1.35)
for b in y:
    arrow((62, b + 5.5), (77, b + 5.5), "<|-|>")
box(0, 52, 14, 19, "", fill=PALE)
ax.text(7, 61.5, "Orches-\ntrator", ha="center", va="center", fontsize=7.6, weight="bold", color=INK)
arrow((20, 47), (7, 52), dashed=True, bend=-.25)
arrow((7, 71), (20, 82), dashed=True, bend=-.25)
ax.text(1, 45.4, "gaps", fontsize=6.6, style="italic", color=INK)
ax.text(0, 80, "new query", fontsize=6.6, style="italic", color=INK)
out = Path(__file__).parent / "figures"
out.mkdir(exist_ok=True)
fig.savefig(out / "architecture.png", dpi=400, bbox_inches="tight", pad_inches=.03)
