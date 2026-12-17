"""Pretrained word vectors: rewrite the words of a tweet in the form an embedding knows."""
import re

# A number as one word: 2, 2020, 100,000, 3.5
NUMBER_RE = re.compile(r"\d[\d,.]*")


def word_to_vocab(word, vectors, replace):
    """One word of a tweet as a list of words the embedding has, when another form of it is there.

    In order: the replace dict ({word in our text: word in the embedding}), the word itself, a
    possessive split off ("people's" -> "people", "'s"), a word with hyphens split into its parts
    (each part checked again), a number written as GloVe's "<number>". A word with no other form
    is kept as it is.
    """
    word = replace.get(word, word)
    if word in vectors:
        return [word]
    if word.endswith("'s") and word[:-2] in vectors:
        return [word[:-2], "'s"]
    if "-" in word.strip("-"):
        return [part for piece in word.split("-") if piece for part in word_to_vocab(piece, vectors, replace)]
    if NUMBER_RE.fullmatch(word) and "<number>" in vectors:
        return ["<number>"]
    return [word]
