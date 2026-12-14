"""Draw the two English figures shown in README.md from results/summary.json.

Usage:  python make_readme_figs.py
Writes: figs/readme_method_comparison.png, figs/readme_robustness.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
S = json.loads((ROOT / "results" / "summary.json").read_text(encoding="utf-8"))
OUT = ROOT / "figs"
OUT.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlelocation": "left", "legend.frameon": False,
    "savefig.dpi": 200, "savefig.bbox": "tight",
})

CLASSICAL, SHALLOW, DEEP = "#6B6B6B", "#4C78A8", "#D55E00"

# ---------- Figure 1: method comparison ----------
methods = [  # key in summary.json, label, family colour
    ("A", "A: classical pipeline", CLASSICAL),
    ("A'", "A′: rule tree on superpixels", CLASSICAL),
    ("B0", "B0: logistic regression", SHALLOW),
    ("B", "B: random forest", SHALLOW),
    ("B+", "B+: RF + neighbour features", SHALLOW),
    ("B++", "B++: RF + wide-window features", SHALLOW),
    ("C-", "C⁻: shallow U-Net", DEEP),
    ("C", "C: U-Net, ResNet-18 (3 seeds)", DEEP),
]
T = S["main_table"]
from matplotlib.patches import Patch

# value printed on each bar: two decimals, three where two would hide a difference
LABEL = {"B+": "{:.3f}", "B++": "{:.3f}"}
fig, ax = plt.subplots(figsize=(6.6, 3.2))
for i, (k, label, col) in enumerate(methods):
    mean, sd = T[k]["miou_min3"]
    lo, hi = T[k]["ci95_min3_seed0"]
    y = len(methods) - 1 - i
    ax.barh(y, mean, color=col, height=0.62)
    ax.plot([lo, hi], [y, y], color="black", lw=1)
    txt = LABEL.get(k, "{:.2f}").format(mean) + (f" ± {sd:.2f}" if k == "C" else "")
    ax.text(hi + 0.012, y, txt, va="center", fontsize=8)
ax.set_yticks(range(len(methods)))
ax.set_yticklabels([m[1] for m in methods][::-1], fontsize=8)
ax.set_xlim(0, 1.08)
ax.set_xlabel("mIoU on 322 test images (min3 expert labels)")
ax.set_title("Learned features beat hand-crafted ones; U-Net is best by a wide margin")
fig.legend(handles=[Patch(color=CLASSICAL, label="classical image processing"),
                    Patch(color=SHALLOW, label="shallow machine learning"),
                    Patch(color=DEEP, label="deep learning"),
                    plt.Line2D([], [], color="black", lw=1, label="95% bootstrap CI")],
           loc="lower center", ncol=4, bbox_to_anchor=(0.55, -0.1), fontsize=8)
fig.savefig(OUT / "readme_method_comparison.png")
fig_cmp = fig

# ---------- Figure 2: robustness to synthetic degradation ----------
R = S["robustness"]
clean = {k: T[k]["miou_min3"][0] for k in ["A", "B", "B+", "C"]}
series = [("A", "A: classical", CLASSICAL, "o", "-"),
          ("B", "B: random forest", SHALLOW, "s", "--"),
          ("B+", "B+: RF + neighbours", "#9ECAE9", "^", ":"),
          ("C", "C: U-Net", DEEP, "D", "-")]
panels = [  # title, x label, (x value, condition key or None for clean)
    ("Brightness change (gamma)", "gamma (1 = original image)",
     [(0.5, "gamma_0.5"), (0.7, "gamma_0.7"), (1.0, None), (1.5, "gamma_1.5"), (1.8, "gamma_1.8")]),
    ("Gaussian noise", "noise σ (grey levels)",
     [(0, None), (5, "noise_5"), (10, "noise_10"), (20, "noise_20")]),
    ("Motion blur", "blur length (pixels)",
     [(0, None), (5, "blur_5"), (9, "blur_9"), (15, "blur_15")]),
]
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7), sharey=True)
for ax, (title, xl, pts) in zip(axs, panels):
    for k, lab, col, mk, ls in series:
        xs = [x for x, _ in pts]
        ys = [clean[k] if c is None else R[c][k] for _, c in pts]
        ax.plot(xs, ys, color=col, marker=mk, ls=ls, lw=1.4, ms=4, label=lab)
    ax.set_title(title)
    ax.set_xlabel(xl)
    ax.set_xticks([x for x, _ in pts])
    ax.set_ylim(0, 0.92)
    ax.margins(x=0.06)
axs[0].set_ylabel("mIoU (min3)")
handles, labels = axs[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.08))
fig.suptitle("U-Net collapses under blur, while the classical pipeline barely changes",
             x=0.01, ha="left", fontsize=9)
fig.tight_layout(rect=(0, 0.04, 1, 0.97))
fig.savefig(OUT / "readme_robustness.png")
fig_rob = fig

print("wrote", OUT / "readme_method_comparison.png", "and", OUT / "readme_robustness.png")
