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

# Non-ASCII characters with a fixed ASCII replacement.
TO_ASCII = {
    chr(0x2018): "'", chr(0x2019): "'",     # single quotes
    chr(0x2013): "-", chr(0x2014): "-",     # dashes
    chr(0x2026): "...",                     # ellipsis
    chr(0x2022): " ", chr(0xB7): " ",       # bullet, middle dot
    chr(0xA0): " ",                         # non-breaking space
    chr(0xAD): "",                          # soft hyphen (invisible, inside a word)
    chr(0xDF): "ss", chr(0xE6): "ae", chr(0xF8): "o", chr(0xD8): "O", chr(0xF0): "d",
}


def broken_char(piece):
    """The character a broken piece stands for: 'Â\\x92' -> right single quotation mark, 'Ã©' -> 'é'."""
    ch = piece.encode(config.ENCODING).decode(config.DECODING)
    if "\x80" <= ch <= "\x9f":
        ch = bytes([ord(ch)]).decode("cp1252", errors="replace")
    return ch


def ascii_char(ch):
    """The ASCII left of a character.

    ASCII stays, characters in TO_ASCII are replaced, a letter loses its accent (é -> e, ü -> u, ñ -> n),
    anything else (curly double quotes, £, €, ™ ...) becomes a space.
    """
    if ch.isascii():
        return ch
    if ch in TO_ASCII:
        return TO_ASCII[ch]
    base = "".join(c for c in unicodedata.normalize("NFKD", ch) if c.isascii())
    return base if ch.isalpha() and base else " "


def fix_broken(text):
    """Every broken piece and every other non-ASCII character becomes its ASCII: 'cafÃ©' -> 'cafe', 'weÂ\\x92ve' -> "we've"."""
    text = re.sub(BROKEN_RE, lambda m: broken_char(m.group()), text)
    text = re.sub(r"[\x80-\x9f]", lambda m: bytes([ord(m.group())]).decode("cp1252", errors="replace"), text)
    return "".join(ascii_char(ch) for ch in text)


def broken_char_name(piece):
    """Name of the character a broken piece stands for, and the ASCII left of it.

    'Â\\x92' -> "right single quotation mark -> '", 'Ã©' -> 'latin small letter e with acute -> e'.
    """
    ch = broken_char(piece)
    name = unicodedata.name(ch, "unknown").lower()
    left = ascii_char(ch)
    return f"{name} -> " + {" ": "space", "": "nothing"}.get(left, left)


def show_char(text):
    """Control and invisible characters written as escapes, so 'Â' + chr(0x94) prints as Â\\x94."""
    return re.sub(r"[\x00-\x1f\x7f-\xa0\xad]", lambda m: repr(m.group())[1:-1], text)


def show_context(text, piece, n=3, width=25):
    """Print n places where a broken piece appears, with `width` characters around it, before and after fixing."""
    shown = 0
    for i, tweet in text.items():
        for m in re.finditer(re.escape(piece), tweet):
            around = tweet[max(0, m.start() - width): m.end() + width]
            print(f"[{i}] {show_char(around)!s:<{2 * width + 12}}  ->  {_visible(fix_broken(around))}")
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
    """Lowercase words of a tweet (2+ letters, "don't" kept whole), without URLs, HTML, mentions,
    hashtags and stop words. Broken characters are fixed first, so "weÂ\\x92ve" is "we've"."""
    found = re.findall(r"[a-z][a-z']*[a-z]", fix_broken(plain_text(text)).lower())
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
