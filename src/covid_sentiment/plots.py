import os

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay
from wordcloud import WordCloud

from . import config

COLORS = {"bad": "#ec4647", "good": "#257de0"}
# Feature sets compared in the model notebooks (not red or blue, those mean bad and good)
SET_COLORS = {"raw": "#f2a600", "clean": "#00b894",
              "BoW": "#f2a600", "TF-IDF word": "#00b894", "TF-IDF char": "#6a4ce2", "TF-IDF word + char": "#ee7fac",
              "GloVe": "#f2a600", "FastText": "#6a4ce2",
              "MiniLM": "#f2a600", "Qwen3": "#6a4ce2",
              "validation": "#c2c2c2", "test": "#6a4ce2",
              "Handcrafted counts": "#f2a600", "Words and n-grams": "#00b894", "Embeddings": "#ee7fac", "Transformers": "#6a4ce2"}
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


def _per_tweet(groups, labels):
    """One row per (tweet, group). A tweet with the same group twice is counted once."""
    df = pd.DataFrame({"group": groups.apply(lambda g: sorted(set(g)) if isinstance(g, list) else g),
                       "bad": labels.eq("bad")})
    return df.explode("group").dropna()


def top_words_by_label(words, labels, top_n=20, title="", name=None):
    """Two panels: the top_n words of bad tweets and of good tweets, as % of that class's tweets that use the word.

    words: Series of word lists, labels: Series of "bad" / "good".
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.3 * top_n + 1.6))
    for ax, label in zip(axes, config.LABELS):
        class_words = words[labels == label]
        share = (class_words.apply(set).explode().value_counts().head(top_n) / len(class_words) * 100).iloc[::-1]
        ax.barh(share.index, share.values, color=COLORS[label], height=0.7)
        for y, v in enumerate(share.values):
            ax.text(v, y, f" {v:.1f}%", va="center", fontsize=8.5, color=INK_SECONDARY)
        _style(ax)
        ax.set_xlim(0, share.max() * 1.18)
        ax.tick_params(axis="y", labelcolor=INK)
        ax.set_xlabel("% of tweets that use the word", color=INK_SECONDARY)
        ax.set_title(f"{label} tweets (n={len(class_words):,})", loc="left", color=INK, fontsize=11)
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=13)
    plt.tight_layout()
    _save(fig, name)
    plt.show()


def lean_by_group(groups, labels, min_count=100, top_n=None, title="", name=None):
    """Diverging bars: % bad of each group minus % bad of all tweets.

    Red bars to the right: the group has more bad tweets than usual. Blue bars to the left: more good.
    groups: Series with one group per tweet, or a list of groups per tweet (words, countries ...).
    Groups with fewer than min_count tweets are left out. top_n keeps the top_n strongest on each side.
    """
    base = labels.eq("bad").mean() * 100
    stats = _per_tweet(groups, labels).groupby("group")["bad"].agg(n="size", rate="mean")
    stats = stats[stats["n"] >= min_count]
    stats["diff"] = stats["rate"] * 100 - base
    stats = stats.sort_values("diff")
    if top_n:
        stats = pd.concat([stats.head(top_n), stats.tail(top_n)]).drop_duplicates()

    fig, ax = plt.subplots(figsize=(9, 0.34 * len(stats) + 1.6))
    colors = [COLORS["bad"] if d > 0 else COLORS["good"] for d in stats["diff"]]
    ax.barh(stats.index, stats["diff"], color=colors, height=0.7)
    ax.axvline(0, color=INK_SECONDARY, linewidth=1)
    span = stats["diff"].abs().max()
    for y, (d, r, n) in enumerate(zip(stats["diff"], stats["rate"], stats["n"])):
        ax.text(d, y, f"  {r * 100:.0f}% bad, n={n:,}  ", va="center", ha="left" if d > 0 else "right",
                fontsize=8, color=INK_SECONDARY)
    _style(ax)
    ax.set_xlim(-span * 1.7, span * 1.7)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.set_xlabel(f"points above / below the {base:.1f}% bad of all tweets", color=INK_SECONDARY)
    ax.text(0.99, 1.0, "more bad  >", transform=ax.transAxes, ha="right", va="bottom", color=COLORS["bad"], fontsize=9)
    ax.text(0.01, 1.0, "<  more good", transform=ax.transAxes, ha="left", va="bottom", color=COLORS["good"], fontsize=9)
    ax.set_title(title, loc="left", color=INK, fontsize=12, pad=18)
    plt.tight_layout()
    _save(fig, name)
    plt.show()


def word_clouds(words, labels, min_count=30, min_lean=10, max_words=80, name=None):
    """One word cloud per class, in the class color, with only the words that lean to that class.

    A word leans to bad when its % of bad tweets is at least min_lean points above the % bad of all
    tweets (and to good when it is min_lean points below). Words shared by both classes (covid,
    supermarket ...) are left out, so each cloud shows what is special to its class.
    Word size = number of tweets of that class that use the word.
    """
    base = labels.eq("bad").mean()
    stats = _per_tweet(words, labels).groupby("group")["bad"].agg(n="size", rate="mean")
    stats = stats[stats["n"] >= min_count]
    lean = {"bad": stats.index[stats["rate"] >= base + min_lean / 100],
            "good": stats.index[stats["rate"] <= base - min_lean / 100]}
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, label in zip(axes, config.LABELS):
        freq = words[labels == label].apply(set).explode().value_counts()
        freq = freq[freq.index.isin(lean[label])]
        cloud = WordCloud(width=900, height=520, background_color="white", max_words=max_words,
                          color_func=lambda *args, **kwargs: COLORS[label], random_state=config.SEED)
        ax.imshow(cloud.generate_from_frequencies(freq.to_dict()), interpolation="bilinear")
        ax.set_title(f"words that lean to {label} tweets", loc="left", color=INK, fontsize=12)
        ax.axis("off")
    plt.tight_layout()
    _save(fig, name)
    plt.show()


def tweets_over_time(dates, labels, split, min_tweets=100, name=None):
    """Two panels sharing the date axis.

    Top: tweets per day, bad and good stacked. Bottom: % bad per day (only days with at least
    min_tweets tweets, so a day with 20 tweets does not make a fake peak), against the overall % bad.
    The days of each file (split = "train" / "test") are marked above the top panel.
    """
    df = pd.DataFrame({"date": dates, "label": labels, "split": split})
    daily = pd.crosstab(df["date"], df["label"]).reindex(columns=config.LABELS, fill_value=0)
    daily = daily.reindex(pd.date_range(daily.index.min(), daily.index.max()), fill_value=0)
    total = daily.sum(axis=1)
    rate = (daily["bad"] / total * 100).where(total >= min_tweets)
    base = labels.eq("bad").mean() * 100

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(13, 7), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    bottom_stack = pd.Series(0, index=daily.index)
    for label in config.LABELS:
        top.bar(daily.index, daily[label], bottom=bottom_stack, color=COLORS[label], width=0.8,
                edgecolor="white", linewidth=1, label=label)
        bottom_stack += daily[label]
    for part, days in df.groupby("split")["date"]:
        start, end = days.min() - pd.Timedelta(hours=12), days.max() + pd.Timedelta(hours=12)
        top.annotate("", xy=(start, 1.02), xytext=(end, 1.02), xycoords=("data", "axes fraction"),
                     arrowprops={"arrowstyle": "|-|", "color": INK_SECONDARY, "linewidth": 1})
        top.text(start + (end - start) / 2, 1.05, f"{part} file", transform=top.get_xaxis_transform(),
                 ha="center", va="bottom", color=INK_SECONDARY, fontsize=9)
    top.set_ylabel("tweets per day", color=INK_SECONDARY)
    top.legend(loc="upper right", frameon=False, labelcolor=INK_SECONDARY)

    bottom.plot(rate.index, rate.values, color=INK, linewidth=2, marker="o", markersize=4)
    bottom.axhline(base, color=INK_SECONDARY, linestyle="--", linewidth=1)
    bottom.text(rate.index[0], base, f"all tweets: {base:.1f}% bad", color=INK_SECONDARY, fontsize=8.5, va="bottom")
    bottom.set_ylabel("% bad", color=INK_SECONDARY)
    bottom.set_title(f"% of bad tweets per day (days with {min_tweets}+ tweets)", loc="left", color=INK, fontsize=11)

    for ax in (top, bottom):
        _style(ax)
        ax.xaxis.grid(False)
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    bottom.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    bottom.xaxis.set_major_locator(mdates.DayLocator(interval=3))
    top.set_title("Tweets per day and their label", loc="left", color=INK, fontsize=12, pad=28)
    plt.tight_layout()
    _save(fig, name)
    plt.show()


def feature_lean(feats, labels, title="", name=None):
    """Diverging bars: correlation of each feature with the bad label.

    Red bars to the right: the bigger the feature, the more often the tweet is bad. Blue bars to the left: good.
    Features with a single value (always 0, for example) are left out.
    """
    feats = feats.loc[:, feats.nunique() > 1]
    corr = feats.corrwith(labels.eq("bad").astype(int)).sort_values()

    fig, ax = plt.subplots(figsize=(9, 0.32 * len(corr) + 1.6))
    colors = [COLORS["bad"] if c > 0 else COLORS["good"] for c in corr]
    ax.barh(corr.index, corr.values, color=colors, height=0.7)
    ax.axvline(0, color=INK_SECONDARY, linewidth=1)
    span = corr.abs().max()
    for y, c in enumerate(corr.values):
        ax.text(c, y, f"  {c:+.3f}  ", va="center", ha="left" if c > 0 else "right", fontsize=8, color=INK_SECONDARY)
    _style(ax)
    ax.set_xlim(-span * 1.5, span * 1.5)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.set_xlabel("correlation with the bad label", color=INK_SECONDARY)
    ax.text(0.99, 1.0, "more bad  >", transform=ax.transAxes, ha="right", va="bottom", color=COLORS["bad"], fontsize=9)
    ax.text(0.01, 1.0, "<  more good", transform=ax.transAxes, ha="left", va="bottom", color=COLORS["good"], fontsize=9)
    ax.set_title(title, loc="left", color=INK, fontsize=12, pad=18)
    plt.tight_layout()
    _save(fig, name)
    plt.show()


def model_scores(table, title="", xlabel="", name=None):
    """Grouped horizontal bars: one score per model (rows) and feature set (columns), the best model on top."""
    table = table.loc[table.max(axis=1).sort_values().index]
    sets = list(table.columns)
    height = 0.8 / len(sets)

    fig, ax = plt.subplots(figsize=(9, 0.4 * len(table) * len(sets) + 1.6))
    for i, feature_set in enumerate(sets):
        y = [k + ((len(sets) - 1) / 2 - i) * height for k in range(len(table))]
        ax.barh(y, table[feature_set], height=height, color=SET_COLORS.get(feature_set, INK_SECONDARY),
                edgecolor="white", linewidth=2, label=feature_set)
        for yy, v in zip(y, table[feature_set]):
            ax.text(v, yy, f" {v:.3f}", va="center", fontsize=8, color=INK_SECONDARY)
    ax.set_yticks(range(len(table)), table.index)
    _style(ax)
    ax.set_xlim(0, table.max().max() * 1.3)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.set_xlabel(xlabel, color=INK_SECONDARY)
    ax.set_title(title, loc="left", color=INK, fontsize=12)
    ax.legend(loc="lower right", frameon=False, labelcolor=INK_SECONDARY)
    plt.tight_layout()
    _save(fig, name)
    plt.show()


def score_ranking(scores, groups, baseline=None, title="", xlabel="", name=None):
    """Horizontal bars, the highest score on top, one color per group.

    scores: Series label -> score. groups: Series label -> group name. baseline: score of a model that
    learns nothing, drawn as a dashed line.
    """
    scores = scores.sort_values()

    fig, ax = plt.subplots(figsize=(9, 0.36 * len(scores) + 1.6))
    for group in groups.drop_duplicates():
        rows = [k for k, label in enumerate(scores.index) if groups[label] == group]
        ax.barh(rows, scores.iloc[rows], height=0.7, color=SET_COLORS.get(group, INK_SECONDARY), label=group)
    for k, v in enumerate(scores):
        ax.text(v, k, f" {v:.3f}", va="center", fontsize=9, color=INK_SECONDARY)
    ax.set_yticks(range(len(scores)), scores.index)
    _style(ax)
    if baseline is not None:
        ax.axvline(baseline, color=INK, linewidth=1, linestyle="--")
        ax.text(baseline, len(scores) - 0.35, f" majority class {baseline:.3f}", ha="left", va="bottom", fontsize=8.5, color=INK_SECONDARY)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1])
    ax.set_xlim(0, scores.max() * 1.4)
    ax.set_ylim(-0.6, len(scores) + 0.1)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.set_xlabel(xlabel, color=INK_SECONDARY)
    ax.set_title(title, loc="left", color=INK, fontsize=12)
    ax.legend(loc="lower right", frameon=False, labelcolor=INK_SECONDARY)
    plt.tight_layout()
    _save(fig, name)
    plt.show()


def mistakes(table, title="", name=None):
    """Stacked horizontal bars: wrong tweets of each model, the fewest on top.

    table: one row per model with the columns bad_as_good (bad tweets called good) and good_as_bad.
    """
    table = table.loc[table[["bad_as_good", "good_as_bad"]].sum(axis=1).sort_values(ascending=False).index]
    parts = {"bad_as_good": ("bad tweets called good", COLORS["bad"]), "good_as_bad": ("good tweets called bad", COLORS["good"])}

    fig, ax = plt.subplots(figsize=(9, 0.5 * len(table) + 1.6))
    left = pd.Series(0, index=table.index)
    for column, (label, color) in parts.items():
        ax.barh(range(len(table)), table[column], left=left, height=0.65, color=color, edgecolor="white", linewidth=2, label=label)
        for k, v in enumerate(table[column]):
            ax.text(left.iloc[k] + v / 2, k, f"{v:,.0f}", ha="center", va="center", fontsize=9, color="white")
        left = left + table[column]
    for k, v in enumerate(left):
        ax.text(v, k, f" {v:,.0f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(table)), table.index)
    _style(ax)
    ax.set_xlim(0, left.max() * 1.1)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.set_xlabel("wrong tweets", color=INK_SECONDARY)
    ax.set_title(title, loc="left", color=INK, fontsize=12)
    ax.legend(loc="upper right", frameon=False, labelcolor=INK_SECONDARY)
    plt.tight_layout()
    _save(fig, name)
    plt.show()


def feature_importance(importance, color=INK_SECONDARY, top_n=20, title="", name=None):
    """Horizontal bars: the top_n most important features of a model (importance: Series feature -> value)."""
    importance = importance.sort_values().tail(top_n)

    fig, ax = plt.subplots(figsize=(9, 0.32 * len(importance) + 1.4))
    ax.barh(importance.index, importance.values, color=color, height=0.7)
    for y, v in enumerate(importance.values):
        ax.text(v, y, f" {v:.3f}", va="center", fontsize=8, color=INK_SECONDARY)
    _style(ax)
    ax.set_xlim(0, importance.max() * 1.15)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.set_xlabel("share of the total importance", color=INK_SECONDARY)
    ax.set_title(title, loc="left", color=INK, fontsize=12)
    plt.tight_layout()
    _save(fig, name)
    plt.show()


def confusion_matrix(y_true, y_pred, title="", name=None):
    """Confusion matrix with the label names: rows are the true labels, columns the predicted ones."""
    fig, ax = plt.subplots(figsize=(5, 4.2))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, display_labels=config.LABELS, cmap="Blues",
                                            values_format=",", colorbar=False, ax=ax)
    ax.set_title(title, loc="left", color=INK, fontsize=12)
    plt.tight_layout()
    _save(fig, name)
    plt.show()


def training_history(history, name=None):
    """Loss (left) and scores (right) of a fine-tuning run, epoch by epoch, on train and validation."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(history["epoch"], history["train_loss"], label="Train Loss", marker="o")
    axes[0].plot(history["epoch"], history["val_loss"], label="Val Loss", marker="o")
    axes[0].set_title("Training & Validation Loss")
    axes[0].set_ylabel("Loss")

    axes[1].plot(history["epoch"], history["val_accuracy"], label="Val Accuracy", marker="o")
    axes[1].plot(history["epoch"], history["val_f1_macro"], label="Val Macro F1", marker="o")
    axes[1].plot(history["epoch"], history["val_roc_auc"], label="Val ROC AUC", marker="o")
    axes[1].plot(history["epoch"], history["train_accuracy"], label="Train Accuracy", marker="o")
    axes[1].set_title("Training & Validation Metrics")
    axes[1].set_ylabel("Score")

    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.6)
    _save(fig, name)
    plt.show()


def term_weights(weights, top_n=20, title="", name=None):
    """Two panels: the top_n terms that push a linear model most to bad, and most to good.

    weights: Series term -> weight of a model where good = 1 (negative weight = pushes to bad).
    """
    weights = weights.sort_values()
    sides = {"bad": weights.head(top_n).abs(), "good": weights.tail(top_n)[::-1]}

    fig, axes = plt.subplots(1, 2, figsize=(12, 0.3 * top_n + 1.6))
    for ax, label in zip(axes, config.LABELS):
        side = sides[label].iloc[::-1]
        ax.barh(side.index, side.values, color=COLORS[label], height=0.7)
        for y, v in enumerate(side.values):
            ax.text(v, y, f" {v:.2f}", va="center", fontsize=8.5, color=INK_SECONDARY)
        _style(ax)
        ax.set_xlim(0, side.max() * 1.18)
        ax.tick_params(axis="y", labelcolor=INK)
        ax.set_xlabel("size of the weight", color=INK_SECONDARY)
        ax.set_title(f"push to {label}", loc="left", color=INK, fontsize=11)
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=13)
    plt.tight_layout()
    _save(fig, name)
    plt.show()
