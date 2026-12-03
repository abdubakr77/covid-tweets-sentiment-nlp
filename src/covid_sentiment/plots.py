import os

import matplotlib.pyplot as plt
import pandas as pd

from . import config

COLORS = {"bad": "#ec4647", "good": "#257de0"}
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"


def _style(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
    ax.tick_params(colors=INK_SECONDARY, length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _save(fig, name):
    if name:
        fig.savefig(os.path.join(config.FIGURES_DIR, name), dpi=150, bbox_inches="tight")


def top_items_by_label(items, labels, top_n=15, title="", name=None):
    """Horizontal stacked bars: how often each item (mention, hashtag ...) appears in bad and good tweets.

    items: Series of lists (items found in each tweet), labels: Series of "bad" / "good".
    """
    df = pd.DataFrame({"item": items, "label": labels}).explode("item").dropna()
    table = pd.crosstab(df["item"], df["label"]).reindex(columns=config.LABELS, fill_value=0)
    table = table.loc[table.sum(axis=1).sort_values(ascending=False).index[:top_n]].iloc[::-1]

    fig, ax = plt.subplots(figsize=(9, 0.38 * len(table) + 1.2))
    left = pd.Series(0, index=table.index)
    for label in config.LABELS:
        ax.barh(table.index, table[label], left=left, color=COLORS[label], height=0.7,
                edgecolor="white", linewidth=1.5, label=label)
        left += table[label]
    total = table.sum(axis=1)
    bad_share = table["bad"] / total * 100
    for y, (t, b) in enumerate(zip(total, bad_share)):
        ax.text(t, y, f"  {t:,}  ({b:.0f}% bad)", va="center", fontsize=8.5, color=INK_SECONDARY)
    _style(ax)
    ax.set_xlim(0, total.max() * 1.28)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.set_title(title, loc="left", color=INK, fontsize=12)
    ax.legend(loc="lower right", frameon=False, labelcolor=INK_SECONDARY)
    plt.tight_layout()
    _save(fig, name)
    plt.show()


def bad_rate(masks, labels, title="", name=None):
    """Horizontal bars: % of bad tweets in each group, against the % of bad tweets overall.

    masks: dict {group name: boolean Series}, labels: Series of "bad" / "good".
    """
    base = (labels == "bad").mean() * 100
    names = list(masks)[::-1]
    rates = [(labels[masks[n]] == "bad").mean() * 100 for n in names]
    sizes = [int(masks[n].sum()) for n in names]

    fig, ax = plt.subplots(figsize=(9, 0.45 * len(names) + 1.2))
    ax.barh(names, rates, color=COLORS["bad"], height=0.6)
    ax.axvline(base, color=INK_SECONDARY, linestyle="--", linewidth=1)
    ax.text(base, len(names) - 0.4, f" all tweets: {base:.1f}% bad", color=INK_SECONDARY, fontsize=8.5, va="bottom")
    for y, (r, s) in enumerate(zip(rates, sizes)):
        ax.text(r, y, f"  {r:.1f}%  (n={s:,})", va="center", fontsize=8.5, color=INK_SECONDARY)
    _style(ax)
    ax.set_xlim(0, max(rates + [base]) * 1.3)
    ax.set_xlabel("% of tweets that are bad", color=INK_SECONDARY)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.set_title(title, loc="left", color=INK, fontsize=12)
    plt.tight_layout()
    _save(fig, name)
    plt.show()
