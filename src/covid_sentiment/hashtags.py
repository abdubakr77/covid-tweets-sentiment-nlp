import re
from collections import Counter
from functools import lru_cache

import wordsegment

wordsegment.load()

# CamelCase and letter/digit borders: "StayHome" -> "Stay Home", "NHSWorkers" -> "NHS Workers", "covid19" -> "covid 19".
# An abbreviation in plural is not split: "SMBs", "CEOs" stay one piece.
_CAMEL_RE = (r"(?<=[a-z])(?=[A-Z])"
             r"|(?<=[A-Z])(?=[A-Z][a-z])(?![A-Z]s(?:[A-Z\d]|$))"
             r"|(?<=[A-Za-z])(?=\d)|(?<=\d)(?=[A-Za-z])")
# Short all-caps pieces (NHS, PPE, WHO) and abbreviations in plural (SMBs, CEOs) are kept whole.
# Longer all-caps pieces (STAYHOME) are still split.
_ABBREVIATION_RE = r"[A-Z]{2,4}|[A-Z]{2,}s"

# A piece of a split must be a real word: a word of the tweets, or one of the 50,000 most common
# English words (5,000 for short pieces of 2-3 letters, which are easy to cut out by mistake: "covid i ots").
# The only one-letter words are "a" and "i".
# Otherwise the split is wrong ("confinementotal" -> "confinement otal") and the chunk is kept whole.
_BY_FREQUENCY = sorted(wordsegment.UNIGRAMS, key=wordsegment.UNIGRAMS.get, reverse=True)
KNOWN_WORDS = set(_BY_FREQUENCY[:50_000])
KNOWN_SHORT_WORDS = set(_BY_FREQUENCY[:5_000])
# Position of the 50,000 most common English words (0 is the most common), before any tweet word is
# added. Used to find the word a stretched word stands for ("sooo" -> "so").
ENGLISH_RANK = {word: i for i, word in enumerate(_BY_FREQUENCY[:50_000])}


def _is_word(piece):
    if len(piece) == 1:
        return piece in ("a", "i")
    return piece in (KNOWN_SHORT_WORDS if len(piece) <= 3 else KNOWN_WORDS)


def tweet_vocabulary(texts, min_count=5):
    """Words (3+ letters) that appear at least min_count times in the given texts."""
    counts = Counter(w for text in texts for w in re.findall(r"[a-z]{3,}", text.lower()))
    return {w: c for w, c in counts.items() if c >= min_count}


def add_words(vocab, scale=1_000_000):
    """Teach wordsegment the words of the tweets.

    Every tweet word becomes a known word. A word wordsegment would break into tiny pieces
    ("covid" -> "co vid") is also added to its unigrams so it stays whole. A word it already
    splits into real words ("toiletpaper" -> "toilet paper") is not added, otherwise the hashtag
    would stay one word. Returns how many words were added to the unigrams.
    """
    KNOWN_WORDS.update(vocab)
    KNOWN_SHORT_WORDS.update(vocab)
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


def split_chunk(chunk):
    """Split one CamelCase piece into words, or keep it whole when the split is not trusted.

    'toiletpaper' -> ['toilet', 'paper'], 'NHS' -> ['nhs'], 'SMBs' -> ['smbs'],
    'confinementotal' -> ['confinementotal'] (the split 'confinement otal' has a piece that is not a word).
    """
    if re.fullmatch(_ABBREVIATION_RE, chunk):
        return [chunk.lower()]
    pieces = wordsegment.segment(chunk)
    if len(pieces) > 1 and not all(_is_word(p) for p in pieces):
        return [chunk.lower()]
    return pieces


@lru_cache(maxsize=None)
def split_hashtag(tag):
    """'#StayHomeSaveLives' -> 'stay home save lives', '#COVID?19' -> 'covid 19', '#toiletpaper' -> 'toilet paper'."""
    body = re.sub(r"[^A-Za-z0-9]+", " ", tag.lstrip("#"))
    body = re.sub(_CAMEL_RE, " ", body)
    words = []
    for chunk in body.split():
        words.extend(split_chunk(chunk) if chunk.isalpha() else [chunk.lower()])
    return " ".join(words)
