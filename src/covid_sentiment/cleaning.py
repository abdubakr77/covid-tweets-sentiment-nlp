"""Tweet cleaning: one function per step, and clean_tweet() that runs them all in order.

Hashtag splitting uses wordsegment. Before cleaning, teach it the words of the training
tweets with hashtags.add_words(hashtags.tweet_vocabulary(...)), so the same vocabulary
is used for train and test.
"""
import re
import unicodedata
from functools import lru_cache

import contractions
import nltk
from nltk.stem import PorterStemmer, WordNetLemmatizer

from . import hashtags
from . import text_stats as ts

USER_TOKEN = "USER"
LINK_TOKEN = "LINK"
SYMBOLS_RE = "[" + re.escape("".join(sorted(ts.SYMBOLS))) + "]"

# Non-ASCII characters with a fixed replacement. Everything else that is not a letter becomes a space.
TO_ASCII = {
    chr(0x2018): "'", chr(0x2019): "'",     # curly single quotes: "we’ve" -> "we've". A quote that is not
                                            # inside a word ("‘war’") is removed later with the symbols
    chr(0xAD): "",                          # soft hyphen: invisible, inside a word
    chr(0xDF): "ss",                        # German: "heißt" -> "heisst"
    chr(0xF8): "o", chr(0xD8): "O",         # Danish: "Brøndby" -> "Brondby"
    chr(0xF0): "d",                         # Icelandic: "Góðaferð" -> "Godaferd"
}
# En and em dashes, "…", bullets and non-breaking spaces are not in TO_ASCII: they separate words and
# carry no meaning, so they become a space. "æ" is left out too: its only use is a phonetic spelling.


def _ascii_char(ch):
    """ASCII stays, TO_ASCII is applied, a letter loses its accent (é -> e, ü -> u), anything else is a space."""
    if ch.isascii():
        return ch
    if ch in TO_ASCII:
        return TO_ASCII[ch]
    base = "".join(c for c in unicodedata.normalize("NFKD", ch) if c.isascii())
    return base if ch.isalpha() and base.isalpha() else " "


def replace_line_breaks(text):
    return re.sub(ts.LINE_BREAK_RE, " ", text)


def replace_urls(text):
    """A URL becomes LINK (with a 'via' before it removed), and a 'via' left at the end of the tweet is removed.

    'LINK' written by the user becomes 'link' first, so the token LINK always means a URL.
    """
    text = re.sub(r"\bLINK\b", "link", text)
    text = re.sub(ts.URL_REMOVE_RE, " " + LINK_TOKEN + " ", text)
    return re.sub(ts.VIA_END_RE, " ", text)


def remove_html(text):
    """&amp; &gt; &lt; ... and a lonely 'amp'."""
    text = re.sub(ts.HTML_ENTITY_RE, " ", text)
    return re.sub(ts.LONELY_AMP_RE, " ", text)


def fix_broken(text):
    """'Â\\x92' -> "'", 'cafÃ©' -> 'cafe'. Dashes, '…' and other non-ASCII characters (£, curly double quotes ...) become a space."""
    return "".join(_ascii_char(ch) for ch in ts.decode_broken(text))


def restore_apostrophes(text):
    """A contraction whose apostrophe became a space gets it back: 'don t' -> "don't", 'I m' -> "I'm", 'it s' -> "it's"."""
    return re.sub(ts.LOST_APOSTROPHE_RE, lambda m: "'".join(m.group().rsplit(" ", 1)), text)


# Single letters next to each other that are short forms, fixed by hand. All are from the training tweets.
SPACED_FIXES = [
    (r"\bd o n\s+t\b", "don't"),              # "so d o n   t panic"
    (r"\bC-O-R-O-N-A\b", "CORONA"),           # letters joined by "-": the only one that is not an abbreviation
    (r"\bQ\s+A\b", "Q and A"),                # "Q&A" that lost its "&"
    (r"\bB C\s+D\b", "B C and D"),            # "plan B C&D"
    (r"\bG T\b", "gin and tonic"),            # "without access to a G&T is unthinkable"
    (r"\bI b n\b", "I been in"),              # "I b n stores people wearing gloves"
    (r"\bu r\b", "you are"),                  # "if u r a healthy young person"
    (r"\bN C s\b", "NC's"),                   # "N C s top consumer watchdog"
    (r"\bP s\b", "PS"),                       # "wish me luck P s I dread"
    (r"\bN Y\b", "NY"), (r"\bU S\b", "US"),   # "Scarsdale N Y", "a U S food bank"
]


def fix_spaced_letters(text):
    """Words written letter by letter are joined back: 'M O N D A Y' -> 'MONDAY', 'B E  C A R E F U L' -> 'BE CAREFUL'.

    The short forms in SPACED_FIXES are fixed by hand first. Then every run of single letters joined by
    spaces that spells a known word is joined (text_stats.join_spaced). Abbreviations written with "-"
    (H-E-B, y-o-y) are kept as they are.
    """
    for pattern, fix in SPACED_FIXES:
        text = re.sub(pattern, fix, text)
    return re.sub(ts.SPACED_RUN_RE,
                  lambda m: m.group() if "-" in m.group() else ts.join_spaced(m.group(), hashtags.KNOWN_WORDS), text)


def shorten_stretched(text):
    """A stretched word becomes the word it stands for: 'sooo' -> 'so', 'goooood' -> 'good'. BBB and zzz are kept."""
    return re.sub(ts.STRETCHED_RE, lambda m: ts.shorten_word(m.group(), hashtags.ENGLISH_RANK), text)


def split_hashtags(text):
    """'#StayHomeSaveLives' -> 'stay home save lives', a 'via' before the hashtag is removed."""
    return re.sub(ts.HASHTAG_WITH_VIA_RE,
                  lambda m: " " + hashtags.split_hashtag(m.group().split("#", 1)[1]) + " ", text)


def lowercase(text):
    """Every word in small letters, except the LINK token."""
    return re.sub(r"\S+", lambda m: m.group() if m.group() == LINK_TOKEN else m.group().lower(), text)


def replace_mentions(text):
    """'@BorisJohnson' -> 'USER', a 'via' before the mention is removed."""
    return re.sub(ts.MENTION_REMOVE_RE, " " + USER_TOKEN + " ", text)


def remove_times(text):
    """'at 23:31', '6:00 p.m.'"""
    return re.sub(ts.TIME_REMOVE_RE, " ", text)


def remove_question_marks(text):
    return text.replace("?", " ")


def space_exclaims(text):
    """'wow!!' -> 'wow !', so '!' is its own token."""
    return re.sub(ts.EXCLAIM_RE, " ! ", text)


def _keep_symbol(text, i, keep):
    ch = text[i]
    prev = text[i - 1] if i > 0 else ""
    nxt = text[i + 1] if i + 1 < len(text) else ""
    if ch in keep:
        return True
    if ch == "'":
        return prev.isalpha() and nxt.isalpha()     # don't, it's
    if ch == "-":
        return prev.isalnum() and nxt.isalnum()     # covid-19, self-isolation
    if ch in ".,":
        return prev.isdigit() and nxt.isdigit()     # 2.5, 3,000
    return False


def remove_symbols(text, keep="!"):
    """Every symbol becomes a space, except: ' between letters, - between letters/digits,
    . and , between digits, and the symbols in `keep`. So 'public.will' -> 'public will'."""
    return re.sub(SYMBOLS_RE, lambda m: m.group() if _keep_symbol(text, m.start(), keep) else " ", text)


def squeeze_spaces(text):
    return " ".join(text.split())


STEPS = [
    replace_line_breaks,
    replace_urls,
    remove_html,
    fix_broken,
    restore_apostrophes,
    fix_spaced_letters,
    shorten_stretched,
    split_hashtags,
    lowercase,
    replace_mentions,
    remove_times,
    remove_question_marks,
    space_exclaims,
    remove_symbols,
    squeeze_spaces,
]


def clean_tweet(text):
    for step in STEPS:
        text = step(text)
    return text


# ---------------------------------------------------------------- after cleaning: contractions and stop words

# Expansions of contractions.fix that are wrong in these tweets, replaced by the right one.
CONTRACTION_FIXES = {
    "shell": "shell",           # Shell, the oil company, not "she will"
    "shed": "shed",             # not "she would"
    "sos": "sos",               # SOS, not "so is"
    "cause": "cause",           # mostly the noun ("the cause"), not "because"
    "imo": "in my opinion",     # not "i am going to"
}
for _word, _fix in CONTRACTION_FIXES.items():
    contractions.add(_word, _fix)


def expand_contractions(text):
    """Contractions and slang written in full: "don't" -> 'do not', "i'm" -> 'i am', 'u' -> 'you', 'ppl' -> 'people'.

    Uses contractions.fix with the fixes in CONTRACTION_FIXES. A possessive stays ("people's"), and a word
    with a "-" is not touched, so 'u-turn' does not become 'you-turn'.
    """
    return " ".join(w if "-" in w else contractions.fix(w) for w in text.split())


# The stop words that are removed: picked from the nltk English list. Words that carry the feeling of a
# tweet are not in it: not, no, nor, but, against, and the "n't" forms.
STOP_WORDS = [
    "a", "about", "above", "after", "again", "all", "am", "an", "and", "any", "are", "as", "at",
    "be", "because", "been", "before", "being", "below", "between", "both", "by",
    "can", "did", "do", "does", "doing", "down", "during",
    "each", "few", "for", "from", "further",
    "had", "has", "have", "having", "he", "her", "here", "hers", "herself", "him", "himself", "his", "how",
    "i", "if", "in", "into", "is", "it", "its", "itself",
    "just", "me", "more", "most", "my", "myself",
    "now", "of", "off", "on", "once", "only", "or", "other", "our", "ours", "ourselves", "out", "over", "own",
    "same", "she", "should", "so", "some", "such",
    "than", "that", "the", "their", "theirs", "them", "themselves", "then", "there", "these", "they", "this", "those", "through", "to", "too",
    "under", "until", "up", "very",
    "was", "we", "were", "what", "when", "where", "which", "while", "who", "whom", "why", "will", "with",
    "you", "your", "yours", "yourself", "yourselves",
]
_STOP_SET = set(STOP_WORDS)


def remove_stop_words(text):
    """Every word in STOP_WORDS is removed: 'i do not like the panic' -> 'not like panic'."""
    return " ".join(w for w in text.split() if w not in _STOP_SET)


# ---------------------------------------------------------------- stemming and lemmatization
# Both need nltk data: nltk.download("wordnet") and nltk.download("averaged_perceptron_tagger_eng").

_STEMMER = PorterStemmer()
_LEMMATIZER = WordNetLemmatizer()
# First letter of a Penn Treebank tag (nltk.pos_tag) -> WordNet part of speech. Anything else is a noun.
_WORDNET_POS = {"J": "a", "V": "v", "N": "n", "R": "r"}
_KEEP = {USER_TOKEN, LINK_TOKEN, "!"}


def stem(text):
    """Porter stem of every word, cut by rules: 'prices buying supplies' -> 'price buy suppli'."""
    return " ".join(w if w in _KEEP else _STEMMER.stem(w) for w in text.split())


@lru_cache(maxsize=None)
def _lemma(word, pos):
    return _LEMMATIZER.lemmatize(word, pos)


def lemmatize(text):
    """WordNet lemma of every word, with its part of speech from nltk.pos_tag:
    'prices were rising' -> 'price be rise', 'bought' -> 'buy', 'supplies' -> 'supply'.

    The tags come from the whole tweet, so run it before the stop words are removed.
    """
    tagged = nltk.pos_tag(text.split())
    return " ".join(w if w in _KEEP else _lemma(w, _WORDNET_POS.get(tag[0], "n")) for w, tag in tagged)
