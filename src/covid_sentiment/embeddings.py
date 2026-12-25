"""Pretrained word vectors: rewrite the words of a tweet in the form an embedding knows, then one vector per tweet.
Also the training log of Doc2Vec."""
import re
import time

import numpy as np
from gensim.models.callbacks import CallbackAny2Vec

# A number as one word: 2, 2020, 100,000, 3.5
NUMBER_RE = re.compile(r"\d[\d,.]*")


def word_to_vocab(word, vectors, replace):
    """One word of a tweet as a list of words the embedding has, when another form of it is there.

    In order: the replace dict ({word in our text: word in the embedding}), the word itself, the
    word with a capital first letter or in capitals ("kroger" -> "Kroger", "n95" -> "N95", for
    FastText that keeps the case while our text is lowercase), a possessive split off ("people's" -> "people", "'s"), a word with hyphens split into its parts
    (each part checked again), a number written as GloVe's "<number>". A word with no other form
    is kept as it is.
    """
    word = replace.get(word, word)
    if word in vectors:
        return [word]
    for form in (word.capitalize(), word.upper()):
        if form in vectors:
            return [form]
    if word.endswith("'s") and word[:-2] in vectors:
        return [word[:-2], "'s"]
    if "-" in word.strip("-"):
        return [part for piece in word.split("-") if piece for part in word_to_vocab(piece, vectors, replace)]
    if NUMBER_RE.fullmatch(word) and "<number>" in vectors:
        return ["<number>"]
    return [word]


def text_to_vocab(texts, vectors, replace):
    """word_to_vocab on every word of every text (a Series). Each distinct word is looked up once.

    Keys of replace with a space ("covid 19") are replaced in the whole text first, as words.
    """
    phrases = {phrase: word for phrase, word in replace.items() if " " in phrase}
    phrase_re = re.compile(r"\b(?:" + "|".join(map(re.escape, phrases)) + r")\b") if phrases else None
    cache = {}

    def rewrite(text):
        if phrase_re:
            text = phrase_re.sub(lambda match: phrases[match.group()], text)
        words = []
        for word in text.split():
            if word not in cache:
                cache[word] = word_to_vocab(word, vectors, replace)
            words += cache[word]
        return " ".join(words)

    return texts.map(rewrite)


def coverage(texts, vectors):
    """How many words of the texts (a Series) have a vector in the embedding.

    Counted two ways: on every word as many times as it appears (tokens) and on each distinct word once.
    """
    counts = texts.str.split().explode().value_counts()
    found = counts[[word in vectors for word in counts.index]]
    return {"tokens": counts.sum(), "tokens found %": 100 * found.sum() / counts.sum(),
            "distinct words": len(counts), "distinct found %": 100 * len(found) / len(counts)}


# Statistics of the word vectors of a tweet, taken on each of the vector's numbers separately
STATS = {"mean": np.mean, "std": np.std, "median": np.median, "max": np.max}


def pool(texts, vectors, normalize=False):
    """Mean, std, median and max of the word vectors of each text (a Series), number by number.

    Words the embedding does not have are skipped, a text with none of its words gets zeros.
    normalize=True divides every word vector by its length first, so every word counts the same
    (the mean is then FastText's sentence vector).
    Returns {statistic: array of shape (number of texts, vector size)}.
    """
    pooled = {stat: np.zeros((len(texts), vectors.vector_size), dtype=np.float32) for stat in STATS}
    for i, text in enumerate(texts):
        words = [word for word in text.split() if word in vectors]
        if words:
            matrix = vectors[words]
            if normalize:
                matrix = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
            for stat, function in STATS.items():
                pooled[stat][i] = function(matrix, axis=0)
    return pooled


class EpochLogger(CallbackAny2Vec):
    """Training log of a gensim model (Doc2Vec): the epoch and the time since the start, every `every` epochs."""

    def __init__(self, every=10):
        self.every = every
        self.epoch = 0
        self.start = None

    def on_train_begin(self, model):
        self.start = time.time()

    def on_epoch_end(self, model):
        self.epoch += 1
        if self.epoch % self.every == 0 or self.epoch == model.epochs:
            print(f"    epoch {self.epoch:3d}/{model.epochs} | {time.time() - self.start:6.1f}s")
