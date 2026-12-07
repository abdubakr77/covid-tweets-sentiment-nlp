"""Patterns and counting helpers used to explore the tweets."""
import html
import itertools
import re
import string
import unicodedata
from . import config

# Patterns that contain letters start with (?i) so "via", "Via" and "VIA" all match.
_VIA = r"(?:\bvia\b\s*:?\s*)?"

LINE_BREAK_RE = r"[\r\n]+"

URL_RE = r"(?i)https?://\S+|www\.\S+"
URL_REMOVE_RE = r"(?i)" + _VIA + r"(?:https?://\S+|www\.\S+)"
# "via" just before a link, mention or hashtag, and "via" left at the end of a tweet ("... More via")
VIA_RE = r"(?i)\bvia\b\s*:?\s*(?=https?://|www\.|@|#)"
VIA_END_RE = r"(?i)\bvia\b[\s:]*$"

HTML_ENTITY_RE = r"(?i)&(?:amp|gt|lt|quot|apos|nbsp|#\d+);?"
# "amp" left alone after its "&" and ";" were lost: "food amp water"
LONELY_AMP_RE = r"(?i)(?<!&)\bamp\b"

# Text read with latin-1 where UTF-8 was saved twice: "Â" or "Ã" + one character in \x80-\xbf.
BROKEN_RE = r"[ÂÃ][\x80-\xbf]"

MENTION_RE = r"@\w+"
MENTION_REMOVE_RE = r"(?i)" + _VIA + MENTION_RE

# A hashtag runs until the next space, so "#COVID?19" (lost emoji inside) is one hashtag.
HASHTAG_RE = r"#\S+"
HASHTAG_WITH_VIA_RE = r"(?i)" + _VIA + HASHTAG_RE

# 23:31, 6:00 pm, 6:00 p.m.
_TIME = r"\b\d{1,2}:\d{2}(?::\d{2})?(?:\s?[ap]\.?m\b\.?)?"
TIME_RE = r"(?i)" + _TIME
TIME_REMOVE_RE = r"(?i)(?:\bat\s+)?" + _TIME

# Letters written one by one: "M O N D A Y", "C-O-R-O-N-A", "B E \r\n C A R E F U L". The letters of a word
# are joined by one space or a "-", two words by 2+ spaces or a line break. A run does not touch another
# letter, digit, apostrophe, "&" or "-", so it is never a piece of a longer word or of "Q&A".
SPACED_RUN_RE = r"(?<![\w'&@#-])[A-Za-z](?:(?:\s{2,6}|[ -])[A-Za-z]){2,}(?![\w'&-])"

# A contraction whose apostrophe became a space: "don t", "I m", "it s", "you re", "we ll", "I d".
# Each ending only after the words it can follow, so "U S" or "vitamin d" are not touched.
_CONTRACTIONS = {
    "t": r"don|can|won|isn|aren|doesn|didn|wasn|weren|couldn|shouldn|wouldn|haven|hasn|hadn|ain|mustn|needn|gov",
    "s": r"(?!(?:the|to|of|and|in|on|for|at|is|as|or|an|by|from|with) s\b)[a-z]{2,}",   # "Joe s", not "the s"
    "m": r"i",
    "re": r"you|we|they|who|what",
    "ve": r"i|you|we|they|who|would|could|should|might|must",
    "ll": r"i|you|he|she|it|we|they|that|there|who|what",
    "d": r"i|you|he|she|we|they|who|that|there",
}
LOST_APOSTROPHE_RE = r"(?i)\b(?:" + "|".join(f"(?:{words}) {end}" for end, words in _CONTRACTIONS.items()) + r")\b"

# A letter written 3+ times in a row: "sooo", "pleaseeee", "waaaay". Not inside a mention or hashtag.
STRETCHED_RE = r"(?<![\w@#'])[A-Za-z]*([A-Za-z])\1{2,}[A-Za-z]*(?![\w'])"

QUESTION_RUN_RE = r"\?{2,}"
EXCLAIM_RE = r"!+"
DOTS_RE = r"\.{2,}"

SYMBOLS = set(string.punctuation) # !"#$%&'()*+,-./:;<=>?@[\]^_`{|}~

def broken_char(piece):
    """The character a broken piece stands for: 'Â\\x92' -> right single quotation mark, 'Ã©' -> 'é'."""
    ch = piece.encode(config.ENCODING).decode(config.DECODING)
    if "\x80" <= ch <= "\x9f":
        ch = bytes([ord(ch)]).decode("cp1252", errors="replace")
    return ch


def decode_broken(text):
    """Every broken piece becomes the real character it stands for: 'weÂ\\x92ve' -> 'we’ve', 'cafÃ©' -> 'café'.

    Lone characters in \\x80-\\x9f (cp1252 read as latin-1) are decoded too. Nothing is removed or
    turned into ASCII: the text is only shown the way it was written.
    """
    text = re.sub(BROKEN_RE, lambda m: broken_char(m.group()), text)
    return re.sub(r"[\x80-\x9f]", lambda m: bytes([ord(m.group())]).decode("cp1252", errors="replace"), text)


def broken_char_name(piece):
    """Name of the character a broken piece stands for, and the character itself.

    'Â\\x92' -> 'right single quotation mark: ’', 'Â\\xa0' -> 'no-break space: \\xa0'.
    """
    ch = broken_char(piece)
    return f"{unicodedata.name(ch, 'unknown').lower()}: {show_char(ch)}"


def show_char(text):
    """Control and invisible characters written as escapes, so 'Â' + chr(0x94) prints as Â\\x94.

    The en dash and em dash are written as \\u2013 and \\u2014 too, so they are not mistaken for '-'.
    """
    return re.sub(r"[\x00-\x1f\x7f-\xa0\xad\u2013\u2014]",
                  lambda m: f"\\u{ord(m.group()):04x}" if m.group() > "\xff" else repr(m.group())[1:-1], text)


def show_context(text, piece, n=3, width=25):
    """Print n places where a broken piece appears, with `width` characters around it, broken and decoded."""
    shown = 0
    for i, tweet in text.items():
        for m in re.finditer(re.escape(piece), tweet):
            around = tweet[max(0, m.start() - width): m.end() + width]
            print(f"[{i}] {show_char(around)!s:<{2 * width + 12}}  ->  {_visible(decode_broken(around))}")
            shown += 1
            break
        if shown == n:
            break
    print()


def plain_text(text):
    """Text without URLs, HTML entities, mentions and hashtags.

    Used only for counting symbols, digits and letter case, so a '.' inside a link or the
    capitals of '@BorisJohnson' are not counted. Nothing is cleaned with it.
    """
    for pattern in (URL_RE, HTML_ENTITY_RE, LONELY_AMP_RE, MENTION_RE, HASHTAG_RE):
        text = re.sub(pattern, " ", text)
    return text


def words(text, stop_words=()):
    """Lowercase words of a tweet (2+ letters, "don't" kept whole, accents kept), without URLs, HTML,
    mentions, hashtags and stop words. Broken pieces are decoded first, so "weÂ\\x92ve" is "we've"."""
    text = decode_broken(plain_text(text)).lower().replace("’", "'")
    found = re.findall(r"[^\W\d_](?:[^\W\d_]|')*[^\W\d_]", text)
    return [w for w in found if w not in stop_words]


def spaced_runs(text):
    """Runs of 3+ single letters in the tweet (URLs, mentions and hashtags left out): 'H A P P Y', 'I m a'.

    HTML entities and a lonely 'amp' are turned into '&' first, so 'Q&amp;A' and 'Q amp A' are 'Q&A',
    and not 'Q   A' (a gap read as two words).
    """
    text = re.sub(LONELY_AMP_RE, "&", html.unescape(decode_broken(text)))
    return re.findall(SPACED_RUN_RE, plain_text(text))


def _spaced_parts(run, known_words):
    """(letters before, words, letters after) of a run of single letters, or None when it is ordinary text.

    Single letters next to each other can be normal text: 'I m a' (I'm a, apostrophe lost),
    'N Y a' (NY, a), 'P s I' (P.S. I), 'u r a' (you are a). So:
    1. a letter at an end whose case is not the case of its neighbour is its own word and is
       left out of the word ('I m a' -> 'm a', 'x H E B' -> 'x' + 'H E B');
    2. what is left must be 3+ letters, all capitals or all small letters;
    3. every word of 2+ letters, joined back, must be a known word ('u r a' -> 'ura' is not).
    """
    parts = re.split(r"(\s{2,}|[ -])", run)
    letters, seps = parts[0::2], parts[1::2]             # seps[i] sits between letters[i] and letters[i + 1]
    start, end = 0, len(letters)
    while end - start > 1 and letters[start].isupper() != letters[start + 1].isupper():
        start += 1
    while end - start > 1 and letters[end - 1].isupper() != letters[end - 2].isupper():
        end -= 1
    kept = letters[start:end]
    if len(kept) < 3 or len({ch.isupper() for ch in kept}) > 1:
        return None
    words = [kept[0]]
    for sep, ch in zip(seps[start:end - 1], kept[1:]):
        if len(sep) > 1:
            words.append(ch)
        else:
            words[-1] += ch
    if not all(w.lower() in known_words for w in words if len(w) > 1):
        return None
    return letters[:start], words, letters[end:]


def spaced_word(run, known_words):
    """The word(s) a run of single letters spells, or None when the run is ordinary text.

    'M O N D A Y' -> 'monday', 'B E \\n C A R E F U L' -> 'be careful', 'x H E B' -> 'heb', 'I m a' -> None.
    """
    parts = _spaced_parts(run, known_words)
    return " ".join(parts[1]).lower() if parts else None


def join_spaced(run, known_words):
    """The run with its letters joined back into words: 'M O N D A Y' -> 'MONDAY', 'x H E B' -> 'x HEB'.
    A run that is ordinary text ('I m a') comes back unchanged."""
    parts = _spaced_parts(run, known_words)
    return " ".join(parts[0] + parts[1] + parts[2]) if parts else run


def spaced_words(text, known_words):
    """Words written letter by letter in the tweet: 'HAPPY M O N D A Y Friends' -> ['monday']."""
    found = (spaced_word(run, known_words) for run in spaced_runs(text))
    return [w for w in found if w]


def lost_apostrophes(text):
    """Contractions that lost their apostrophe: "I m sure it s fine" -> ['I m', 'it s']."""
    return re.findall(LOST_APOSTROPHE_RE, plain_text(text))


def stretched_words(text):
    """Words with a letter written 3+ times in a row: 'sooo goooood' -> ['sooo', 'goooood']."""
    return [m.group() for m in re.finditer(STRETCHED_RE, decode_broken(plain_text(text)))]


def shorten_word(word, rank):
    """The word a stretched word stands for: 'sooo' -> 'so', 'goooood' -> 'good', 'pleaseeee' -> 'please'.

    Every letter written 3+ times is tried twice and once ('sooo' -> 'soo', 'so'). Of these and the word
    itself, the most common English word wins (rank: word -> position by frequency, 0 is the most common).
    When none is a word, each stretched letter is written twice ('bruhhh' -> 'bruhh').
    Kept as they are: words in capitals of up to 5 letters, which are abbreviations (BBB, ACCC),
    and words of a single repeated letter (zzz, xxx).
    """
    low = word.lower()
    if (word.isupper() and len(word) <= 5) or len(set(low)) == 1:
        return word
    runs = re.findall(r"(([a-z])\2*)", low)
    options = [[r] if len(r) < 3 else [ch * 2, ch] for r, ch in runs]
    candidates = {"".join(c) for c in itertools.product(*options)} | {low}
    known = [c for c in candidates if len(c) > 1 and c in rank]
    if known:
        return min(known, key=rank.get)
    return "".join(r if len(r) < 3 else ch * 2 for r, ch in runs)


def find_symbols(text):
    """ASCII punctuation characters in the text (letters, digits and spaces excluded)."""
    return [ch for ch in text if ch in SYMBOLS]


def inner_symbols(text):
    """(symbol, word) for every symbol that sits inside a word: "don't" -> ("'", "don't")."""
    found = []
    for token in text.split():
        core = token.strip(string.punctuation)
        found.extend((ch, core) for ch in core if ch in SYMBOLS)
    return found


def count_upper(text):
    """Uppercase ASCII letters only, so symbols and other characters are not counted."""
    return sum(ch.isascii() and ch.isupper() for ch in text)


def count_lower(text):
    """Lowercase ASCII letters only."""
    return sum(ch.isascii() and ch.islower() for ch in text)


def count_upper_words(text):
    """Words written fully in capitals with at least 2 letters, e.g. PLEASE, STOP."""
    return len(re.findall(r"\b[A-Z]{2,}\b", text))


def _visible(text):
    """One line for printing: control characters and line breaks are shown as \\x92, \\r, \\n."""
    return re.sub(r"\s+", " ", show_char(text)).strip()


def show_changes(before, after, n=3, only=None, random=False, seed=None, index=None):
    """Print tweets that changed between two versions of the text.

    n: how many tweets. By default the first n changed tweets are shown.
    only: boolean Series, pick only among the tweets where it is True.
    random: pick n changed tweets at random, from anywhere in the data (a new pick on every run,
        unless a seed is given).
    index: one index or a list of indexes to show exactly those tweets (n, only and random are not
        used). Each one is reported as not in the data, not changed, or shown before and after.
    """
    if index is not None:
        for i in (index if isinstance(index, (list, tuple, range)) else [index]):
            if i not in before.index:
                print(f"[{i}] not in the data")
            elif before[i] == after[i]:
                print(f"[{i}] not changed: {_visible(before[i])}")
            else:
                print(f"[{i}] before: {_visible(before[i])}")
                print(f"[{i}] after : {_visible(after[i])}")
            print()
        return
    changed = before != after
    if only is not None:
        changed &= only
    picked = before.index[changed]
    if len(picked) == 0:
        print("No tweet changed.\n")
        return
    if random:
        picked = picked.to_series().sample(min(n, len(picked)), random_state=seed).index
    for i in picked[:n]:
        print(f"[{i}] before: {_visible(before[i])}")
        print(f"[{i}] after : {_visible(after[i])}")
        print()


def show_examples(text, mask=None, n=3, random=False, seed=None, index=None):
    """Print tweets where mask is True.

    n: how many tweets. By default the first n tweets where mask is True are shown.
    random: pick n of them at random, from anywhere in the data (a new pick on every run, unless a seed is given).
    index: one index or a list of indexes to show exactly those tweets (mask, n and random are not used).
        An index that is not in the data is reported, and one where mask is False is shown with a note.
    """
    if index is not None:
        for i in (index if isinstance(index, (list, tuple, range)) else [index]):
            if i not in text.index:
                print(f"[{i}] not in the data")
            elif mask is not None and not mask[i]:
                print(f"[{i}] (pattern not found) {_visible(text[i])}")
            else:
                print(f"[{i}] {_visible(text[i])}")
        print()
        return
    picked = text.index if mask is None else text.index[mask]
    if random:
        picked = picked.to_series().sample(min(n, len(picked)), random_state=seed).index
    for i in picked[:n]:
        print(f"[{i}] {_visible(text[i])}")
    print()
