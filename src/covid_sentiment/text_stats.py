"""Patterns and counting helpers used to explore the tweets."""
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


def show_examples(text, mask, n=3):
    """Print n tweets where mask is True."""
    for i in text.index[mask][:n]:
        print(f"[{i}] {_visible(text[i])}")
    print()
