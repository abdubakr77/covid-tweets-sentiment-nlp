"""Handcrafted numeric features of a tweet.

The same function works on the raw tweet and on the clean text: a link is either a URL or the
LINK token, a mention is either @name or the USER token.
"""
import re
import string

import pandas as pd

from . import text_stats

LINK_RE = r"(?i:https?://\S+|www\.\S+)|\bLINK\b"
MENTION_RE = r"@\w+|\bUSER\b"
HASHTAG_RE = r"#\w+"
HTML_RE = r"(?i)&(?:amp|gt|lt|quot|apos|nbsp|#\d+);?|<[^>]+>"
SYMBOL_RE = "[" + re.escape(string.punctuation) + "]"
CAPS_WORD_RE = r"\b[A-Z]{2,}\b"

COVID_RE = r"(?i)covid|corona(?:\s?virus)?|virus|sars"
TRUMP_RE = r"(?i)trump"

# Swear words and insults. Some are written with stars (f**k, sh*t)
ABUSIVE_WORDS = [
    r"f+u+c+k+\w*", r"f\*+(?:k\w*)?", r"fck\w*", r"wtf", r"stfu", r"omfg",
    r"shit\w*", r"sh\*+t?\w*", r"bullshit\w*", r"crap\w*",
    r"damn\w*", r"goddamn\w*", r"dammit",
    r"bitch\w*", r"bastards?", r"ass(?:es|holes?)?", r"arse(?:holes?)?", r"dick(?:s|head)?",
    r"piss(?:ed)?", r"hell", r"bloody", r"freaking", r"sucks?",
    r"idiot\w*", r"stupid\w*", r"morons?", r"moronic", r"dumb(?:ass)?", r"retard\w*",
    r"twats?", r"wankers?", r"cunts?", r"scum\w*",
]
ABUSIVE_RE = r"(?i)(?<!\w)(?:" + "|".join(ABUSIVE_WORDS) + r")(?!\w)"

# Negation words, and the n't endings. In the raw text the apostrophe can be broken (isn, two odd
# characters, t) or lost (don t, dont), so 1 to 3 odd characters or one space may stand between n and t.
NEGATION_RE = (
    r"(?i)\b(?:not|no|never|nothing|nobody|none|nor|neither|nowhere|cannot|without)\b"
    r"|\b(?:do|does|did|is|are|was|were|has|have|had|could|would|should|must|need|ca|wo|ai)"
    r"n(?:[^\sA-Za-z0-9]{1,3}| )?t\b"
)

WORD_RE = r"[a-z]+(?:-[a-z]+)*"


def body(texts):
    """The text without links and mentions, so their letters and digits are not counted."""
    return texts.str.replace(LINK_RE, " ", regex=True).str.replace(MENTION_RE, " ", regex=True)


def abusive_words(texts):
    """The abusive words of each tweet, lowercased (a list per tweet)."""
    return texts.str.lower().str.findall(ABUSIVE_RE)


def negations(texts):
    """The negations of each tweet, lowercased, with broken apostrophes decoded (a list per tweet)."""
    return texts.apply(text_stats.decode_broken).str.lower().str.findall(NEGATION_RE)


def hashtags(texts):
    """The hashtags of each tweet, lowercased (a list per tweet)."""
    return texts.str.lower().str.findall(HASHTAG_RE)


def mentions(texts):
    """The @mentions of each tweet, lowercased (a list per tweet)."""
    return texts.str.lower().str.findall(text_stats.MENTION_RE)


def lexicon_counts(texts, positive, negative):
    """Number of positive and of negative opinion words in each tweet."""
    tokens = texts.str.lower().str.findall(WORD_RE)
    n_pos = tokens.apply(lambda words: sum(word in positive for word in words))
    n_neg = tokens.apply(lambda words: sum(word in negative for word in words))
    return n_pos, n_neg


def extract(texts, positive, negative):
    """One row of numeric features per tweet."""
    plain = body(texts)
    n_words = texts.str.split().str.len()
    n_letters = plain.str.count(r"[A-Za-z]")
    n_pos, n_neg = lexicon_counts(texts, positive, negative)

    feats = pd.DataFrame(index=texts.index)
    feats["n_chars"] = texts.str.len()
    feats["n_words"] = n_words
    feats["avg_word_len"] = n_letters / plain.str.split().str.len().clip(lower=1)
    feats["n_spaces"] = texts.str.count(r"\s")
    feats["n_digits"] = plain.str.count(r"\d")
    feats["n_symbols"] = plain.str.count(SYMBOL_RE)
    feats["n_upper"] = plain.str.count(r"[A-Z]")
    feats["upper_ratio"] = feats["n_upper"] / n_letters.clip(lower=1)
    feats["n_caps_words"] = plain.str.count(CAPS_WORD_RE)
    feats["n_mentions"] = texts.str.count(MENTION_RE)
    feats["n_hashtags"] = texts.str.count(HASHTAG_RE)
    feats["n_links"] = texts.str.count(LINK_RE)
    feats["n_html"] = texts.str.count(HTML_RE)
    feats["n_question"] = texts.str.count(r"\?")
    feats["n_exclaim"] = texts.str.count("!")
    feats["n_dots"] = texts.str.count(text_stats.DOTS_RE)
    feats["n_stretched"] = plain.str.count(text_stats.STRETCHED_RE)
    feats["n_covid"] = texts.str.count(COVID_RE)
    feats["n_trump"] = texts.str.count(TRUMP_RE)
    feats["n_abusive"] = texts.str.count(ABUSIVE_RE)
    feats["n_negation"] = texts.str.count(NEGATION_RE)
    feats["n_positive"] = n_pos
    feats["n_negative"] = n_neg
    feats["pos_minus_neg"] = n_pos - n_neg
    feats["is_short_7"] = (n_words < 7).astype(int)
    feats["is_short_10"] = (n_words < 10).astype(int)
    return feats
