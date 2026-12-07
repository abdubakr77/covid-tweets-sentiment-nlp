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

# The only non-ASCII characters that are kept, written as plain ASCII.
# Every other non-ASCII character (é, ü, ñ, ç, £, €, curly double quotes ...) is removed.
TO_ASCII = {
    chr(0x2018): "'", chr(0x2019): "'",   # single quotes
    chr(0x2013): "-", chr(0x2014): "-",   # dashes
    chr(0x2022): " ",                     # bullet
    chr(0xA0): " ",                       # non-breaking space
}


def broken_char(piece):
    """The character a broken piece stands for: 'Â\\x92' -> right single quotation mark, 'Ã©' -> 'é'."""
    ch = piece.encode(config.ENCODING).decode(config.DECODING)
    if "\x80" <= ch <= "\x9f":
        ch = bytes([ord(ch)]).decode("cp1252", errors="replace")
    return ch


def ascii_char(ch):
    """What is left of a character: ASCII stays, characters in TO_ASCII become ASCII, anything else ''."""
    if ch in TO_ASCII:
        return TO_ASCII[ch]
    return ch if ch.isascii() else ""


def broken_char_name(piece):
    """Name of the character a broken piece stands for, and what is left of it.

    'Â\\x92' -> "right single quotation mark -> \"'\"", 'Ã©' -> 'latin small letter e with acute (removed)'.
    """
    ch = broken_char(piece)
    name = unicodedata.name(ch, "unknown").lower()
    left = ascii_char(ch)
    return f"{name} -> {left!r}" if left else f"{name} (removed)"


def plain_text(text):
    """Text without URLs, HTML entities, mentions and hashtags.

    Used only for counting symbols, digits and letter case, so a '.' inside a link or the
    capitals of '@BorisJohnson' are not counted. Nothing is cleaned with it.
    """
    for pattern in (URL_RE, HTML_ENTITY_RE, LONELY_AMP_RE, MENTION_RE, HASHTAG_RE):
        text = re.sub(pattern, " ", text)
    return text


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
    text = re.sub(r"[\x00-\x1f\x7f-\x9f]", lambda m: repr(m.group())[1:-1], text)
    return re.sub(r"\s+", " ", text).strip()


def show_changes(before, after, n=3, only=None):
    """Print n tweets that changed between two versions of the text."""
    changed = before != after
    if only is not None:
        changed &= only
    for i in before.index[changed][:n]:
        print(f"[{i}] before: {_visible(before[i])}")
        print(f"[{i}] after : {_visible(after[i])}")
        print()


def show_examples(text, mask, n=3):
    """Print n tweets where mask is True."""
    for i in text.index[mask][:n]:
        print(f"[{i}] {_visible(text[i])}")
    print()
