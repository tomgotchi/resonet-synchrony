"""Draw sentiment by theme for the hand-labelled YouTube comments."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUT = Path(__file__).parent / "output"
COLORS = {"positive": "#2a78d6", "neutral": "#b8b7b0", "negative": "#d9622b"}
d = pd.read_csv(OUT / "youtube_hand_labelled.csv")
t = d.assign(tag=d.tags.fillna("").str.split("; ")).explode("tag")
t = t[t.tag != ""].reset_index(drop=True)


def draw(ax, group):
    g = t[t.group == group]
    c = pd.crosstab(g.tag, g.sentiment).reindex(columns=COLORS, fill_value=0)
    c = c.loc[c.sum(axis=1).sort_values(kind="stable").index]
    overall = d[d.group == group].sentiment.value_counts().reindex(COLORS, fill_value=0)
    c.loc["ALL COMMENTS"] = overall
    left = 0
    for s, color in COLORS.items():
        b = ax.barh(c.index, c[s], left=left, color=color, label=s, edgecolor="white", linewidth=1.2)
        ax.bar_label(b, [v or "" for v in c[s]], label_type="center", fontsize=9,
                     color="black" if s == "neutral" else "white")
        left = left + c[s]
    ax.set_title(f"{group} (n = {overall.sum()})", loc="left", fontsize=11)
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.set_xticks([])


def save(groups, name, heights):
    fig, axes = plt.subplots(len(groups), 1, figsize=(9, sum(heights) + .6), squeeze=False,
                             gridspec_kw={"height_ratios": heights})
    for ax, g in zip(axes[:, 0], groups):
        draw(ax, g)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .96 if len(groups) > 1 else .92))
    fig.savefig(OUT / name, dpi=180)


groups = ["Vicks drops - Philippines", "Vicks drops - other countries", "Rival menthol candy - Philippines"]
save(groups[:1], "youtube_philippines.png", [4.2])
save(groups, "youtube_all_groups.png", [3.8, 4.2, 3.8])
