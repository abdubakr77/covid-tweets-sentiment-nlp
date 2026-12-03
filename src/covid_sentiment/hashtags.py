import re
from collections import Counter
from functools import lru_cache

import wordsegment

wordsegment.load()

# CamelCase and letter/digit borders: "StayHome" -> "Stay Home", "NHSWorkers" -> "NHS Workers", "covid19" -> "covid 19"
_CAMEL_RE = r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])|(?<=[A-Za-z])(?=\d)|(?<=\d)(?=[A-Za-z])"


def tweet_vocabulary(texts, min_count=5):
    """Words (3+ letters) that appear at least min_count times in the given texts."""
    counts = Counter(w for text in texts for w in re.findall(r"[a-z]{3,}", text.lower()))
    return {w: c for w, c in counts.items() if c >= min_count}


def add_words(vocab, scale=1_000_000):
    """Teach wordsegment words it does not know and would break into tiny pieces ("covid" -> "co vid").

    A word it already splits into real words ("toiletpaper" -> "toilet paper") is not added,
    otherwise the hashtag would stay one word. Returns how many words were added.
    """
    added = 0
    for word, count in vocab.items():
        if word in wordsegment.UNIGRAMS:
            continue
        pieces = wordsegment.segment(word)
        if len(pieces) > 1 and min(len(p) for p in pieces) <= 2:
            wordsegment.UNIGRAMS[word] = count * scale
            added += 1
    split_hashtag.cache_clear()
    return added


@lru_cache(maxsize=None)
def split_hashtag(tag):
    """'#StayHomeSaveLives' -> 'stay home save lives', '#COVID?19' -> 'covid 19', '#toiletpaper' -> 'toilet paper'."""
    body = re.sub(r"[^A-Za-z0-9]+", " ", tag.lstrip("#"))
    body = re.sub(_CAMEL_RE, " ", body)
    words = []
    for chunk in body.split():
        words.extend(wordsegment.segment(chunk) if chunk.isalpha() else [chunk.lower()])
    return " ".join(words)
