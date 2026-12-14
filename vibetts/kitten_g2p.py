"""Text -> phonemes for Kitten TTS 2 Mini, without PyTorch, transformers, spaCy or num2words.

Ported from:
- `kittenml` (Apache-2.0, https://github.com/KittenML/KittenTTS): English text normalisation, the
  fallback for words the dictionaries lack, and the symbol folds of its phonemizer v2;
- `misaki` 0.9.4 (Apache-2.0, https://github.com/hexgrad/misaki): the English dictionary lookup
  (with its US gold and silver lists) and the espeak symbol map for the other languages.

The pronunciations in `cmu_misaki_us.json` come from the CMU Pronouncing Dictionary, Copyright (C)
1993-2015 Carnegie Mellon University, All rights reserved (BSD 2-clause). The small word model
(`g2p_bart_en_us`, PeterReid/graphemes_to_phonemes_en_us) is Apache-2.0.

English: normalize() -> tag() -> Lexicon -> CMUdict -> word model. Branches of misaki that the
normalised text does not reach (currency, links, British English, ratings) are left out.
Other languages: espeak-ng, through the phonemizer that ships with kokoro-onnx.
"""
from __future__ import annotations

import json
import logging
import math
import re
import struct
import threading
import time
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)


# ---------------------------------------------------------------- English number words

_SMALL = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
          "fifteen sixteen seventeen eighteen nineteen").split()
_TENS = "- - twenty thirty forty fifty sixty seventy eighty ninety".split()
_GROUPS = ["", *("thousand million billion trillion quadrillion quintillion sextillion septillion "
                 "octillion nonillion decillion").split()]
_ORDINAL = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth",
            "nine": "ninth", "twelve": "twelfth"}


def _below_1000(n: int) -> str:
    parts = []
    if n > 99:
        parts.append(_SMALL[n // 100] + " hundred")
        n %= 100
    if n:
        parts.append(_SMALL[n] if n < 20
                     else _TENS[n // 10] + ("-" + _SMALL[n % 10] if n % 10 else ""))
    return " and ".join(parts)


def _digits(text: str) -> str:
    return " ".join(_SMALL[int(c)] for c in text if c.isdecimal())


def cardinal(n: int) -> str:
    """1234 -> 'one thousand, two hundred and thirty-four' (the wording of num2words)."""
    if n < 0:
        return "minus " + cardinal(-n)
    if n == 0:
        return "zero"
    if n >= 1000 ** len(_GROUPS):
        return _digits(str(n))  # no name for it: read the digits
    groups, rest = [], n
    while rest:
        groups.append(rest % 1000)
        rest //= 1000
    parts = [_below_1000(v) + (" " + _GROUPS[i] if i else "")
             for i, v in reversed(list(enumerate(groups))) if v]
    if len(parts) > 1 and 0 < groups[0] < 100:
        return ", ".join(parts[:-1]) + " and " + parts[-1]
    return ", ".join(parts)


def ordinal(n: int) -> str:
    words = cardinal(n)
    i = max(words.rfind(" "), words.rfind("-")) + 1
    last = words[i:]
    return words[:i] + (_ORDINAL.get(last)
                        or (last[:-1] + "ieth" if last.endswith("y") else last + "th"))


def year(n: int) -> str:
    """1905 -> 'nineteen oh-five'; 2026 -> 'twenty twenty-six'; 2005 -> 'two thousand and five'."""
    high, low = divmod(n, 100)
    if n < 0 or high == 0 or (high % 10 == 0 and low < 10) or high >= 100:
        return cardinal(n)
    if low == 0:
        return cardinal(high) + " hundred"
    return cardinal(high) + " " + ("oh-" if low < 10 else "") + cardinal(low)


def _decimal(tok: str) -> str:
    """'1,234.50' -> '... point five zero'; text without a digit comes back unchanged."""
    tok = tok.replace(",", "")
    if not any(c.isdecimal() for c in tok):
        return tok
    if "." in tok:
        whole, frac = tok.split(".", 1)
        return f"{cardinal(int(whole or 0))} point {_digits(frac)}"
    return cardinal(int(tok))


# ---------------------------------------------------------------- English text normalisation

_MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
           "October", "November", "December"]
_UNITS = {
    "km": "kilometres", "mi": "miles", "cm": "centimetres", "mm": "millimetres",
    "kg": "kilograms", "lb": "pounds", "lbs": "pounds", "oz": "ounces",
    "ml": "millilitres", "l": "litres", "ft": "feet", "in": "inches",
    "hr": "hours", "hrs": "hours", "min": "minutes", "mins": "minutes",
    "sec": "seconds", "secs": "seconds", "ms": "milliseconds",
    "gb": "gigabytes", "mb": "megabytes", "kb": "kilobytes", "tb": "terabytes",
    "hz": "hertz", "khz": "kilohertz", "mhz": "megahertz", "ghz": "gigahertz",
    "kw": "kilowatts", "mph": "miles per hour", "kph": "kilometres per hour",
}
_MAGNITUDES = {"k": "thousand", "m": "million", "b": "billion", "t": "trillion"}
_FRACTIONS = {(1, 2): "a half", (1, 3): "a third", (2, 3): "two thirds",
              (1, 4): "a quarter", (3, 4): "three quarters", (1, 8): "an eighth"}
_DAYS_MONTHS = {  # case-sensitive: "Sat." is a day, "sat." is not
    "Mon": "Monday", "Tue": "Tuesday", "Tues": "Tuesday", "Wed": "Wednesday",
    "Weds": "Wednesday", "Thu": "Thursday", "Thur": "Thursday", "Thurs": "Thursday",
    "Fri": "Friday", "Sat": "Saturday", "Sun": "Sunday",
    "Jan": "January", "Feb": "February", "Mar": "March", "Apr": "April", "Jun": "June",
    "Jul": "July", "Aug": "August", "Sep": "September", "Sept": "September", "Oct": "October",
    "Nov": "November", "Dec": "December"}
_ABBREVIATIONS = {
    "mr": "Mister", "mrs": "Missus", "ms": "Miss", "dr": "Doctor",
    "prof": "Professor", "rev": "Reverend", "hon": "Honourable",
    "ext": "extension", "approx": "approximately", "vs": "versus",
    "est": "estimated", "dept": "department", "univ": "university",
    "fig": "figure", "eq": "equation", "ref": "reference", "vol": "volume",
    "incl": "including", "excl": "excluding", "min": "minimum",
    "max": "maximum", "avg": "average", "mt": "mount", "ft": "fort",
    "appt": "appointment", "pp": "pages", "jr": "Junior", "sr": "Senior",
    "inc": "Incorporated", "ltd": "Limited", "corp": "Corporation",
    "mins": "minutes", "hrs": "hours", "wks": "weeks", "yrs": "years",
}
_SYMBOLS = {"%": " percent ", "&": " and ", "@": " at ", "+": " plus ",
            "=": " equals ", "×": " times ", "÷": " divided by ",
            "<": " less than ", ">": " greater than ", "~": " about ",
            "°": " degrees ", "€": " euros ", "£": " pounds ", "¥": " yen ",
            "©": " copyright ", "™": " trademark ", "§": " section "}
_ROMAN = {"i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5, "vi": 6, "vii": 7,
          "viii": 8, "ix": 9, "x": 10, "xi": 11, "xii": 12}
_ROMAN_CONTEXT = ("(?:chapter|section|part|volume|book|act|phase|appendix|world war|type|class|"
                  "figure|table|step|stage)")


def _year(y: int) -> str:
    return year(y) if 1100 <= y <= 2099 else cardinal(y)


def _dates(s: str) -> str:
    def spoken(whole: str, y: int, month: int, day: int) -> str:
        if not (1 <= month <= 12 and 1 <= day <= 31):
            return whole
        return f"{_MONTHS[month - 1]} {ordinal(day)}, {_year(y)}"

    def iso(m: re.Match) -> str:
        return spoken(m[0], int(m[1]), int(m[2]), int(m[3]))

    def slash(m: re.Match) -> str:
        y = int(m[3])
        if y < 100:
            y += 2000 if y < 50 else 1900
        return spoken(m[0], y, int(m[1]), int(m[2]))

    s = re.sub(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", iso, s)
    s = re.sub(r"\b(\d{1,2})/(\d{1,2})/(\d{2,4})\b", slash, s)
    return re.sub(r"\b(" + "|".join(_MONTHS) + r")\s+(\d{1,2}),?\s+(\d{4})\b",
                  lambda m: f"{m[1]} {ordinal(int(m[2]))}, {_year(int(m[3]))}", s, flags=re.I)


def _keep_final_dot(m: re.Match, out: str) -> str:
    """'3:45pm.' at the end of a sentence: the am/pm pattern swallowed the full stop."""
    if not m[0].endswith("."):
        return out
    rest = m.string[m.end():]
    if not rest.strip() or (rest[:1].isspace() and rest.strip()[:1].isupper()):
        return out + "."
    return out


def _times(s: str) -> str:
    def clock(m: re.Match) -> str:
        h, mi, ampm = int(m[1]), int(m[2]), (m[3] or "").lower()
        if h > 23 or mi > 59:
            return m[0]
        suffix = ""
        if ampm:
            suffix = " AM" if ampm.startswith("a") else " PM"
        elif h == 0:
            h, suffix = 12, " AM"
        hour = cardinal(h if h <= 12 or not suffix else h - 12)
        if mi == 0:
            spoken = hour if suffix else f"{hour} o'clock"
        else:
            spoken = f"{hour} {'oh ' if mi < 10 else ''}{cardinal(mi)}"
        return _keep_final_dot(m, spoken + suffix)

    def bare_hour(m: re.Match) -> str:
        h = int(m[1])
        if not 1 <= h <= 12:
            return m[0]
        return _keep_final_dot(m, f"{cardinal(h)} {'AM' if m[2].lower() == 'a' else 'PM'}")

    s = re.sub(r"\b(\d{1,2}):(\d{2})(?:\s*([ap]\.?m\.?))?", clock, s, flags=re.I)
    return re.sub(r"\b(\d{1,2})\s*([ap])\.?m\.?(?![a-z])", bare_hour, s, flags=re.I)


def _phones(s: str) -> str:
    def phone(m: re.Match) -> str:
        digits = re.sub(r"\D", "", m[0])
        if not 7 <= len(digits) <= 11:
            return m[0]
        groups = []
        if len(digits) == 11 and digits[0] == "1":
            groups.append("one")
            digits = digits[1:]
        groups += [_digits(d) for d in (digits[:3], digits[3:6], digits[6:]) if d]
        return ", ".join(groups)
    return re.sub(r"\b(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]\d{3}[-.\s]?\d{0,4}\b", phone, s)


def _money(s: str) -> str:
    def dollars(n: str) -> str:
        return f"{cardinal(int(n))} dollar{'' if int(n) == 1 else 's'}"

    def spoken(m: re.Match) -> str:
        amount, magnitude = m[1].replace(",", ""), (m[2] or "").lower()
        whole, _, cents = amount.partition(".")
        if magnitude:
            number = _decimal(amount) if cents.strip("0") else cardinal(int(whole))
            return f"{number} {_MAGNITUDES[magnitude]} dollars"
        cents = (cents + "00")[:2]
        if int(cents) == 0:
            return dollars(whole)
        return f"{dollars(whole)} and {cardinal(int(cents))} cent{'' if int(cents) == 1 else 's'}"
    return re.sub(r"\$\s?(\d[\d,]*(?:\.\d+)?)(?:\s?([KkMmBbTt])\b)?", spoken, s)


def _fractions(s: str) -> str:
    def spoken(m: re.Match) -> str:
        a, b = int(m[1]), int(m[2])
        if (a, b) in _FRACTIONS:
            return _FRACTIONS[(a, b)]
        return m[0] if b == 0 else f"{cardinal(a)} {ordinal(b)}{'s' if a != 1 else ''}"
    return re.sub(r"\b(\d{1,3})/(\d{1,3})\b", spoken, s)


def _units(s: str) -> str:
    def unit(m: re.Match) -> str:
        word = _UNITS[m[2].lower()]
        if m[1].replace(",", "") in ("1", "1.0"):
            word = word.removesuffix("s")
        return f"{_decimal(m[1])} {word}"

    def degrees(m: re.Match) -> str:
        minus = "minus " if m[1][0] in "-−" else ""
        scale = "Celsius" if m[2].upper() == "C" else "Fahrenheit"
        return f"{minus}{_decimal(m[1].lstrip('-−'))} degrees {scale}"

    names = "|".join(sorted(_UNITS, key=len, reverse=True))
    s = re.sub(r"\b(\d[\d,]*(?:\.\d+)?)\s?(" + names + r")\b", unit, s, flags=re.I)
    return re.sub(r"([-−]?[\d.]+)\s?°\s?([CF])\b", degrees, s)


def _abbreviations(s: str) -> str:
    # "St. Paul" is Saint, "Paul St." is Street; a "St." that ends the sentence keeps its dot
    s = re.sub(r"\bSt\.\s+(?=[A-Z])", "Saint ", s)
    s = re.sub(r"\bSt\.(?=\s*$)", "Street.", s)
    s = re.sub(r"\bSt\.(?=\s*[\"'\)])", "Street.", s)
    s = re.sub(r"\bSt\.(?!\s+[A-Z])", "Street", s)
    s = re.sub(r"\bAve\.", "Avenue", s)
    s = re.sub(r"\bRd\.", "Road", s)
    s = re.sub(r"\bBlvd\.", "Boulevard", s)
    s = re.sub(r"\bNo\.\s*(?=\d)", "number ", s)
    s = re.sub(r"\bNos\.\s*(?=\d)", "numbers ", s)
    for short, word in _DAYS_MONTHS.items():
        s = re.sub(rf"\b{short}\.", word, s)
    for short, word in _ABBREVIATIONS.items():
        s = re.sub(rf"\b{short}\.", word, s, flags=re.I)
    return s


def _romans(s: str) -> str:
    def spoken(m: re.Match) -> str:
        n = _ROMAN.get(m[2].lower())
        return f"{m[1]} {cardinal(n)}" if n else m[0]
    return re.sub(rf"\b({_ROMAN_CONTEXT})\s+([IVX]{{1,4}})\b", spoken, s, flags=re.I)


def _numbers(s: str) -> str:
    def spoken(m: re.Match) -> str:
        tok = m[0]
        # a bare 4-digit number is usually a year in prose; "1,234" is not
        if re.fullmatch(r"\d{4}", tok) and 1100 <= int(tok) <= 2099:
            return year(int(tok))
        return _decimal(tok)
    s = re.sub(r"(?<![\w.])[-−](\d)", r"minus \1", s)
    return re.sub(r"\b\d[\d,]*(?:\.\d+)?\b", spoken, s)


def normalize(text: str) -> str:
    """English text -> its spoken form: dates, times, money, units, abbreviations, numbers.
    Keeps . , ! ? ; and dashes, which the model uses for intonation. The order matters:
    dates and times must run before the plain numbers."""
    s = unicodedata.normalize("NFKC", text)
    s = (s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
         .replace("—", " - ").replace("–", "-").replace("…", "..."))
    s = re.sub(r"https?://\S+|www\.\S+", " link ", s)
    s = re.sub(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b", " email address ", s)
    s = re.sub(r"\be\.\s?g\.", "for example,", s, flags=re.I)
    s = re.sub(r"\bi\.\s?e\.", "that is,", s, flags=re.I)
    s = re.sub(r"\betc\.", "etcetera", s, flags=re.I)
    s = re.sub(r"\bvs\.?\b", "versus", s, flags=re.I)
    s = _dates(s)
    s = _times(s)
    s = _phones(s)
    s = _money(s)
    s = re.sub(r"\b(\d+)\.(\d+)\.(\d+)\b",  # versions: 2.0.1
               lambda m: " point ".join(cardinal(int(g)) for g in m.groups()), s)
    s = _fractions(s)
    s = re.sub(r"\b(\d[\d,]*(?:\.\d+)?)\s*([KMBT])\b",
               lambda m: f"{_decimal(m[1])} {_MAGNITUDES[m[2].lower()]}", s)
    s = _units(s)
    s = _abbreviations(s)
    s = _romans(s)
    s = re.sub(r"\b(\d+)(?:st|nd|rd|th)\b", lambda m: ordinal(int(m[1])), s, flags=re.I)
    s = re.sub(r"\b(\d+)\s?[-–—]\s?(\d+)\b",  # ranges: 10-15
               lambda m: f"{cardinal(int(m[1]))} to {cardinal(int(m[2]))}", s)
    for symbol, word in _SYMBOLS.items():
        s = s.replace(symbol, word)
    s = _numbers(s)
    s = s.replace(":", ",")
    s = re.sub(r"[_*`^|\\/\[\]{}<>]", " ", s)
    s = re.sub(r"\s+([.,!?;])", r"\1", s)
    s = re.sub(r"([.,!?;])(?=[^\s\"',.!?;])", r"\1 ", s)
    return re.sub(r"\s{2,}", " ", s).strip()


# ---------------------------------------------------------------- rule tagger (instead of spaCy)

@dataclass
class _Token:
    text: str
    tag: str = ""
    space: str = ""                 # the whitespace after it
    phonemes: str | None = None
    prespace: bool = False          # a space goes before it when its word is put together


_TOKEN = re.compile(r"\d[\d.,:]*\d(?:[a-z]+)?|\.{2,}|[^\W_](?:[^\W_]|['.&](?=[^\W_]))*'?|\s+|.",
                    re.S)


def _words(text: str) -> frozenset[str]:
    return frozenset(text.split())


_DT = _words("a an the this that these those each every some any no another either neither")
_POSSESSIVE = _words("my your his her its our their whose")
_PREPOSITION = _words("of in on at by for with from into about over under between through during "
                      "without within against among toward towards upon after before near per via "
                      "than as like")
_SUBJECT = _words("i you he she it we they who")
_MODAL = _words("will would can could shall should may might must do does did don't doesn't didn't "
                "won't can't cannot couldn't wouldn't shouldn't mustn't to let let's please i'll "
                "you'll he'll she'll it'll we'll they'll i'd you'd he'd she'd we'd they'd never")
_HAVE_BE = _words("have has had having i've you've we've they've been be is are was were am being "
                  "isn't aren't wasn't weren't hasn't haven't hadn't i'm you're he's she's it's "
                  "we're they're get got gets")
_ADVERB = _words("not also always often never just still only really simply quickly ever already "
                 "then usually soon")
_DETERMINING = _DT | _POSSESSIVE
_NOT_A_NOUN = (_PREPOSITION | _DETERMINING | _MODAL | _HAVE_BE | _SUBJECT
               | _words("and or to that which who"))


def _punct_tag(tokens: list[_Token], i: int) -> str:
    tk = tokens[i]
    if tk.text in ('"', "'"):
        return "''" if i > 0 and not tokens[i - 1].space else "``"  # closing or opening
    if tk.text in ".?!":
        return "."
    if tk.text == "-":
        return ":" if tk.space else "HYPH"
    if tk.text == ";" or set(tk.text) == {"."}:
        return ":"
    return {",": ",", "(": "-LRB-", ")": "-RRB-", "$": "$"}.get(tk.text, "SYM")


def _word_tag(text: str, prev: str, before: str, nxt: str, start: bool) -> str:
    """Penn tag of one word from the (lower case) words around it: `before`, `prev`, word, `nxt`."""
    low = text.lower()
    if text[0].isdigit():
        return "CD"
    if low == "to":
        return "TO"
    if low == "that":
        if ((start and prev != ",") or not nxt[:1].isalnum()
                or (nxt in _HAVE_BE | _MODAL | _PREPOSITION and nxt != "to")
                or prev in _PREPOSITION or prev in ("and", "but", "like", "do", "did")):
            return "DT"
        return "IN"
    if low == "used":
        return "VBN" if prev in _HAVE_BE else "VBD"
    if low in ("use", "uses"):
        verb = (prev in _MODAL | _SUBJECT
                or (prev and prev not in _DETERMINING | _PREPOSITION and nxt in _DETERMINING))
        return "VB" if verb else "NN"
    if low in ("live", "lives", "lived"):
        if (low == "lived" or nxt in _PREPOSITION
                or prev in _MODAL | _SUBJECT | _HAVE_BE or prev in ("and", "that")):
            return "VB"
        return "NN" if low == "lives" else "JJ"
    if low == "close":
        near = (nxt in ("to", "by", "upon", "at", "behind", "and") or nxt[:1] in ".,;!?"
                or prev in _HAVE_BE or prev in ("too", "so", "very"))
        return "JJ" if near else "VB"
    if low in _DT:
        return "DT"
    if low in _POSSESSIVE:
        return "PRP$"
    if low in _SUBJECT or low in ("me", "him", "us", "them"):
        return "PRP"
    if low in _PREPOSITION:
        return "IN"
    if low in _MODAL:
        return "MD"
    if (text[0].isupper() and not start) or (len(text) > 1 and text.isupper()):
        return "NNP"
    p = before if prev in _ADVERB else prev  # "I never read": look past the adverb
    if p in _MODAL:
        return "VB"
    if p in _HAVE_BE:
        return "VBN" if low.endswith(("ed", "en", "n", "t", "d")) else "JJ"
    if p in _SUBJECT:
        return "VBP"
    if p in _DETERMINING or p in _PREPOSITION:
        return "JJ" if nxt.isalpha() and nxt not in _NOT_A_NOUN else "NN"
    if start and prev in ("", ".", "!", "?") and (nxt in _DETERMINING or nxt in ("it", "them")):
        return "VB"
    if low.endswith("ly"):
        return "RB"
    if nxt in _DETERMINING or nxt in ("it", "them", "him", "me", "us"):
        return "VB"
    return "NN"


def tag(text: str) -> list[_Token]:
    """Split normalised English text and give each token the Penn tag the dictionary needs.
    It only separates what changes a pronunciation (I read / to read, live, close, use...)."""
    tokens: list[_Token] = []
    for m in _TOKEN.finditer(text):
        if not m[0].isspace():
            tokens.append(_Token(m[0]))
        elif tokens:
            tokens[-1].space = " "
    prev = before = ""  # the last two tokens, quotes skipped
    start = True        # at the start of a clause
    for i, tk in enumerate(tokens):
        if tk.text[0].isalnum():
            nxt = tokens[i + 1].text.lower() if i + 1 < len(tokens) else ""
            tk.tag = _word_tag(tk.text, prev, before, nxt, start)
            start = False
        else:
            tk.tag = _punct_tag(tokens, i)
            start = start or tk.tag in (".", ":", "``")
            if tk.tag in ("''", "``"):
                continue
        before, prev = prev, tk.text.lower()
    return tokens


# ---------------------------------------------------------------- English dictionary (misaki)

_PRIMARY, _SECONDARY = "ˈ", "ˌ"
_VOWELS = frozenset("AIOQWYaiuæɑɒɔəɛɜɪʊʌᵻ")
_CONSONANTS = frozenset("bdfhjklmnpstvwzðŋɡɹɾʃʒʤʧθ")
_DIPHTHONGS = frozenset("AIOQWYʤʧ")
_US_TAUS = frozenset("AIOWYiuæɑəɛɪɹʊʌ")
_PAUSES = frozenset(";:,.!?—…")
_PUNCT_TAGS = {"-LRB-": "(", "-RRB-": ")", "``": "“", "''": "”", "$": ""}  # else the text itself
_JUNK = frozenset("',-._/")
_ASCII_LETTERS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")
_ORDINAL_ENDS = ("st", "nd", "rd", "th")
_NUMBER_ENDS = ("ing", "'d", "ed", "'s", *_ORDINAL_ENDS, "s")


def _subtoken_pattern() -> re.Pattern:
    letters = [chr(c) for c in range(0x530)]  # Latin, Greek and Cyrillic
    up = "".join(c for c in letters if c.isupper())
    lo = "".join(c for c in letters if c.islower())
    any_ = r"[^\W\d_]"
    return re.compile(rf"^'+|[{up}](?=[{up}][{lo}])|(?:^-)?(?:\d?[,.]?\d)+|[-_]+|'{{2,}}"
                      rf"|{any_}*?(?:'{any_})*?[{lo}](?=[{up}])|{any_}+(?:'{any_})*"
                      rf"|(?:[^-\w']|(?!{any_})[^-_'\d])|'+$")


_SUBTOKEN = _subtoken_pattern()  # iPhone -> i, Phone; 16GB -> 16, GB


def _apply_stress(ps: str | None, stress: float | None) -> str | None:
    """Add (0, 0.5, 2), raise (2), lower (0, -0.5) or remove (-2) the stress marks of one word."""
    if ps is None or stress is None:
        return ps
    if stress < -1:
        return ps.replace(_PRIMARY, "").replace(_SECONDARY, "")
    if _PRIMARY in ps:
        return ps if stress > 0 else ps.replace(_SECONDARY, "").replace(_PRIMARY, _SECONDARY)
    if _SECONDARY in ps:
        return ps.replace(_SECONDARY, _PRIMARY) if stress >= 1 else ps
    first = next((i for i, c in enumerate(ps) if c in _VOWELS), None)
    if first is None or stress < 0:
        return ps
    return ps[:first] + (_PRIMARY if stress > 1 else _SECONDARY) + ps[first:]


def _parent_tag(tag_: str | None) -> str | None:
    for start, parent in (("VB", "VERB"), ("NN", "NOUN"), ("RB", "ADV"), ("JJ", "ADJ")):
        if tag_ is not None and tag_.startswith(start):
            return parent
    return tag_


@dataclass
class _Context:
    """What follows the word: "the" before a vowel is ði, "used" before "to" is jˈust."""
    vowel: bool | None = None
    to: bool = False

    def before(self, ps: str | None, token: _Token) -> _Context:
        """The context for the word in front of `token`, which is said as `ps`."""
        vowel = self.vowel
        for c in ps or "":
            if c in _PAUSES:
                vowel = None
                break
            if c in _VOWELS or c in _CONSONANTS:
                vowel = c in _VOWELS
                break
        return _Context(vowel, token.text in ("to", "To")
                        or (token.text == "TO" and token.tag in ("TO", "IN")))


def _ending_s(stem: str | None) -> str | None:
    if not stem:
        return None
    return stem + ("s" if stem[-1] in "ptkfθ" else "ᵻz" if stem[-1] in "szʃʒʧʤ" else "z")


def _ending_ed(stem: str | None) -> str | None:
    if not stem:
        return None
    if stem[-1] in "pkfθʃsʧ":
        return stem + "t"
    if stem[-1] == "d":
        return stem + "ᵻd"
    if stem[-1] != "t":
        return stem + "d"
    if len(stem) < 2:
        return stem + "ɪd"
    return stem[:-1] + "ɾᵻd" if stem[-2] in _US_TAUS else stem + "ᵻd"


def _ending_ing(stem: str | None) -> str | None:
    if not stem:
        return None
    if len(stem) > 1 and stem[-1] == "t" and stem[-2] in _US_TAUS:
        return stem[:-1] + "ɾɪŋ"
    return stem + "ɪŋ"


class Lexicon:
    """misaki's US dictionaries: gold first, then silver, with -s, -ed and -ing endings.
    An entry is a phoneme string, or one string per Penn tag for words spelled alike."""

    def __init__(self, gold: dict[str, Any], silver: dict[str, Any]) -> None:
        self.gold, self.silver = self._grow(gold), self._grow(silver)

    @staticmethod
    def _grow(d: dict[str, Any]) -> dict[str, Any]:
        """Add 'Word' for 'word' and the other way round."""
        more = {}
        for k, v in d.items():
            if len(k) < 2:
                continue
            if k == k.lower():
                if k != k.capitalize():
                    more[k.capitalize()] = v
            elif k == k.lower().capitalize():
                more[k.lower()] = v
        return {**more, **d}

    def _spell(self, word: str) -> str | None:
        """An abbreviation, letter by letter, stressed on the last one."""
        letters = [self.gold.get(c.upper()) for c in word if c.isalpha()]
        if None in letters:
            return None
        return _PRIMARY.join((_apply_stress("".join(letters), 0) or "").rsplit(_SECONDARY, 1))

    def _special(self, word: str, tag_: str, stress: float | None, ctx: _Context) -> str | None:
        if ("." in word.strip(".") and word.replace(".", "").isalpha()
                and len(max(word.split("."), key=len)) < 3):
            return self._spell(word)
        if word in ("a", "A"):
            return "ɐ" if tag_ == "DT" else "ˈA"
        if word in ("am", "Am", "AM"):
            if tag_.startswith("NN"):
                return self._spell(word)
            return self.gold["am"] if ctx.vowel is None or word != "am" or stress else "ɐm"
        if word in ("an", "An", "AN"):
            return self._spell(word) if word == "AN" and tag_.startswith("NN") else "ɐn"
        if word == "I" and tag_ == "PRP":
            return _SECONDARY + "I"
        if word in ("by", "By", "BY") and _parent_tag(tag_) == "ADV":
            return "bˈI"
        if word in ("to", "To") or (word == "TO" and tag_ in ("TO", "IN")):
            return self.gold["to"] if ctx.vowel is None else "tʊ" if ctx.vowel else "tə"
        if word in ("in", "In") or (word == "IN" and tag_ != "NNP"):
            return (_PRIMARY if ctx.vowel is None or tag_ != "IN" else "") + "ɪn"
        if word in ("the", "The") or (word == "THE" and tag_ == "DT"):
            return "ði" if ctx.vowel else "ðə"
        if word in ("used", "Used", "USED"):
            return self.gold["used"]["VBD" if tag_ in ("VBD", "JJ") and ctx.to else "DEFAULT"]
        return None

    def _known(self, word: str) -> bool:
        if word in self.gold or word in self.silver:
            return True
        if not word or not _ASCII_LETTERS.issuperset(word):
            return False
        if len(word) == 1 or (word == word.upper() and word.lower() in self.gold):
            return True
        return word[1:] == word[1:].upper()

    def _lookup(self, word: str, tag_: str | None, stress: float | None,
                ctx: _Context | None) -> str | None:
        name = False
        if word == word.upper() and word not in self.gold:
            word = word.lower()
            name = tag_ == "NNP"
        ps = self.gold.get(word)
        if ps is None and not name:
            ps = self.silver.get(word)
        if isinstance(ps, dict):
            if ctx and ctx.vowel is None and "None" in ps:
                tag_ = "None"
            elif tag_ not in ps:
                tag_ = _parent_tag(tag_)
            ps = ps.get(tag_, ps["DEFAULT"])
        if ps is None or (name and _PRIMARY not in ps):
            return self._spell(word)
        return _apply_stress(ps, stress)

    def _with_s(self, word: str, tag_: str, stress: float | None, ctx: _Context) -> str | None:
        if len(word) < 3 or not word.endswith("s"):
            return None
        if not word.endswith("ss") and self._known(word[:-1]):
            stem = word[:-1]
        elif ((word.endswith("'s") or (len(word) > 4 and word.endswith("es")
                                       and not word.endswith("ies")))
              and self._known(word[:-2])):
            stem = word[:-2]
        elif len(word) > 4 and word.endswith("ies") and self._known(word[:-3] + "y"):
            stem = word[:-3] + "y"
        else:
            return None
        return _ending_s(self._lookup(stem, tag_, stress, ctx))

    def _with_ed(self, word: str, tag_: str, stress: float | None, ctx: _Context) -> str | None:
        if len(word) < 4 or not word.endswith("d"):
            return None
        if not word.endswith("dd") and self._known(word[:-1]):
            stem = word[:-1]
        elif (len(word) > 4 and word.endswith("ed") and not word.endswith("eed")
              and self._known(word[:-2])):
            stem = word[:-2]
        else:
            return None
        return _ending_ed(self._lookup(stem, tag_, stress, ctx))

    def _with_ing(self, word: str, tag_: str, stress: float | None, ctx: _Context) -> str | None:
        if len(word) < 5 or not word.endswith("ing"):
            return None
        if len(word) > 5 and self._known(word[:-3]):
            stem = word[:-3]
        elif self._known(word[:-3] + "e"):
            stem = word[:-3] + "e"
        elif (len(word) > 5 and re.search(r"([bcdgklmnprstvxz])\1ing$|cking$", word)
              and self._known(word[:-4])):
            stem = word[:-4]
        else:
            return None
        return _ending_ing(self._lookup(stem, tag_, stress, ctx))

    def _word(self, word: str, tag_: str, stress: float | None, ctx: _Context) -> str | None:
        ps = self._special(word, tag_, stress, ctx)
        if ps is not None:
            return ps
        low = word.lower()
        endings = (self._with_s, self._with_ed, self._with_ing)
        if (len(word) > 1 and word.replace("'", "").isalpha() and word != low
                and (tag_ != "NNP" or len(word) > 7)
                and word not in self.gold and word not in self.silver
                and (word == word.upper() or word[1:] == word[1:].lower())
                and (low in self.gold or low in self.silver
                     or any(fn(low, tag_, stress, ctx) for fn in endings))):
            word = low
        if self._known(word):
            return self._lookup(word, tag_, stress, ctx)
        if word.endswith("s'") and self._known(word[:-2] + "'s"):
            return self._lookup(word[:-2] + "'s", tag_, stress, ctx)
        if word.endswith("'") and self._known(word[:-1]):
            return self._lookup(word[:-1], tag_, stress, ctx)
        return (self._with_s(word, tag_, stress, ctx) or self._with_ed(word, tag_, stress, ctx)
                or self._with_ing(word, tag_, 0.5 if stress is None else stress, ctx))

    def _number(self, word: str, is_head: bool) -> str | None:
        """Digits that normalize() left because letters touch them: the 90 of "90s"."""
        end = re.search(r"[a-z']+$", word)
        suffix = end.group() if end else ""
        word = word.removesuffix(suffix)
        out: list[str | None] = []
        if word.startswith("-"):
            out.append(self._lookup("minus", None, None, None))
            word = word[1:]

        def say(words: str) -> None:
            for w in re.split(r"[^a-z]+", words):
                if w != "and":
                    out.append(self._lookup(w, None, -2 if w == "point" else None, None))

        plain = word.replace(",", "")
        if word.isdecimal() and suffix in _ORDINAL_ENDS:
            say(ordinal(int(word)))
        elif not out and len(word) == 4 and word.isdecimal():
            say(year(int(word)))
        elif not is_head and "." not in word:
            if plain[0] == "0" or len(plain) > 3:
                say(_digits(plain))
            elif len(plain) == 3 and not plain.endswith("00"):
                say(cardinal(int(plain[0])))
                if plain[1] == "0":
                    out.append(self._lookup("O", None, -2, None))
                    say(cardinal(int(plain[2])))
                else:
                    say(cardinal(int(plain[1:])))
            else:
                say(cardinal(int(plain)))
        elif word.count(".") > 1 or not is_head:
            for part in filter(None, plain.split(".")):
                if part[0] == "0" or (len(part) != 2 and part[1:].strip("0")):
                    say(_digits(part))
                else:
                    say(cardinal(int(part)))
        elif "." not in word:
            say((ordinal if suffix in _ORDINAL_ENDS else cardinal)(int(plain)))
        elif plain[0] == ".":
            say("point " + _digits(plain))
        else:
            say(_decimal(plain.rstrip("0").removesuffix(".")))
        ps = " ".join(p for p in out if p)
        if suffix in ("s", "'s"):
            return _ending_s(ps)
        if suffix in ("ed", "'d"):
            return _ending_ed(ps)
        return _ending_ing(ps) if suffix == "ing" else ps or None

    def say(self, token: _Token, is_head: bool, ctx: _Context) -> str | None:
        """Phonemes of one token, None when the dictionaries do not know it."""
        word = "".join(str(unicodedata.digit(c)) if c.isdecimal() else c for c in token.text)
        stress = None if word == word.lower() else 2 if word == word.upper() else 0.5
        ps = self._word(word, token.tag, stress, ctx)
        if ps is not None:
            return ps
        number = next((word.removesuffix(e) for e in _NUMBER_ENDS if word.endswith(e)), word)
        if re.fullmatch(r"-?[0-9,.]+" if is_head else r"[0-9,.]+", number) and re.search(
                "[0-9]", number):
            return self._number(word, is_head)
        return None


# ---------------------------------------------------------------- words outside the dictionary

_erf = np.vectorize(math.erf, otypes=[np.float32])


def _load_safetensors(path: Path) -> dict[str, np.ndarray]:
    data = path.read_bytes()
    size, = struct.unpack("<Q", data[:8])
    out = {}
    for name, info in json.loads(data[8:8 + size]).items():
        if name == "__metadata__":
            continue
        if info["dtype"] != "F32":
            raise ValueError(f"Unexpected tensor type {info['dtype']} in {path.name}")
        a, b = info["data_offsets"]
        out[name] = np.frombuffer(data, np.float32, (b - a) // 4, 8 + size + a).reshape(
            info["shape"])
    return out


class WordModel:
    """The bundled one-layer BART that spells a word into phonemes, greedy, in numpy."""

    _ENC, _DEC = "model.encoder.layers.0", "model.decoder.layers.0"

    def __init__(self, folder: Path) -> None:
        self._w = _load_safetensors(folder / "model.safetensors")
        cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        # both strings open with 4 placeholders (<pad> <s> </s> <unk>): the index is the id
        self._ids = {c: i for i, c in enumerate(cfg["grapheme_chars"]) if i > 3}
        self._phonemes = {i: c for i, c in enumerate(cfg["phoneme_chars"]) if i > 3}
        self._max = int(cfg["max_position_embeddings"])
        table = self._w.get("model.shared.weight")
        self._table = self._w["model.encoder.embed_tokens.weight"] if table is None else table
        self._memo: dict[str, str] = {}

    def _linear(self, name: str, x: np.ndarray) -> np.ndarray:
        return x @ self._w[name + ".weight"].T + self._w[name + ".bias"]

    def _norm(self, name: str, x: np.ndarray) -> np.ndarray:
        mean = x.mean(-1, keepdims=True)
        var = ((x - mean) ** 2).mean(-1, keepdims=True)
        return ((x - mean) / np.sqrt(var + 1e-5) * self._w[name + ".weight"]
                + self._w[name + ".bias"])

    def _attention(self, name: str, x: np.ndarray, source: np.ndarray,
                   causal: bool = False) -> np.ndarray:
        q = self._linear(name + ".q_proj", x)
        k, v = self._linear(name + ".k_proj", source), self._linear(name + ".v_proj", source)
        a = q @ k.T / math.sqrt(q.shape[-1])
        if causal:
            a = a + np.triu(np.full(a.shape, -1e30, np.float32), 1)
        a = np.exp(a - a.max(-1, keepdims=True))
        return self._linear(name + ".out_proj", a / a.sum(-1, keepdims=True) @ v)

    def _embed(self, side: str, ids: list[int]) -> np.ndarray:
        positions = self._w[f"model.{side}.embed_positions.weight"][2:2 + len(ids)]
        return self._norm(f"model.{side}.layernorm_embedding", self._table[ids] + positions)

    def _feed_forward(self, layer: str, x: np.ndarray) -> np.ndarray:
        y = self._linear(layer + ".fc1", x)
        y = y * 0.5 * (1 + _erf(y / math.sqrt(2)))  # GELU
        return self._norm(layer + ".final_layer_norm", x + self._linear(layer + ".fc2", y))

    def _piece(self, letters: str) -> str:
        enc, dec = self._ENC, self._DEC
        x = self._embed("encoder", [1, *(self._ids[c] for c in letters), 2])
        x = self._norm(enc + ".self_attn_layer_norm",
                       x + self._attention(enc + ".self_attn", x, x))
        x = self._feed_forward(enc, x)
        out = [1]
        while len(out) < self._max:
            y = self._embed("decoder", out)
            y = self._norm(dec + ".self_attn_layer_norm",
                           y + self._attention(dec + ".self_attn", y, y, causal=True))
            y = self._norm(dec + ".encoder_attn_layer_norm",
                           y + self._attention(dec + ".encoder_attn", y, x))
            y = self._feed_forward(dec, y)
            best = int((y[-1] @ self._table.T + self._w["final_logits_bias"][0]).argmax())
            out.append(best)
            if best == 2:
                break
        return "".join(self._phonemes.get(i, "") for i in out)

    def say(self, word: str) -> str:
        if word not in self._memo:
            letters = "".join(c for c in word if c in self._ids)
            step = self._max - 2
            self._memo[word] = "".join(self._piece(letters[i:i + step])
                                       for i in range(0, len(letters), step))
        return self._memo[word]


# ---------------------------------------------------------------- English, put together

# Latin letters that Unicode does not decompose into a base letter and an accent
_TRANSLITERATE = str.maketrans({"ø": "o", "Ø": "O", "ß": "ss", "æ": "ae", "Æ": "AE", "œ": "oe",
                                "Œ": "OE", "ł": "l", "Ł": "L", "đ": "d", "Đ": "D"})
_PIECES = re.compile(r"(\d+)|([A-Za-z'.-]+)")


class _English:
    """English text -> phonemes. The word model loads when a word first needs it."""

    def __init__(self, folder: Path, load_model: bool = False) -> None:
        def load(name: str) -> dict[str, Any]:
            return json.loads((folder / name).read_text(encoding="utf-8"))

        t0 = time.perf_counter()
        self._folder = folder
        self._lexicon = Lexicon(load("us_gold.json"), load("us_silver.json"))
        self._cmu: dict[str, str] = load("cmu_misaki_us.json")
        self._model: WordModel | None = None
        self._model_lock = threading.Lock()
        if load_model and (folder / "g2p_bart_en_us").is_dir():
            self._model = WordModel(folder / "g2p_bart_en_us")  # no later read from disk
        log.info("loaded the Kitten English dictionaries in %.2fs", time.perf_counter() - t0)

    # -- fallback: CMUdict, then the word model
    def _spelled(self, word: str) -> str:
        low = word.lower()
        ps = self._cmu.get(low)
        if ps is None and low.endswith("'s"):
            ps = _ending_s(self._cmu.get(low[:-2]))
        if ps is None and "-" in word:
            return " ".join(self._spelled(p) for p in word.split("-") if p)
        if ps:
            return ps
        with self._model_lock:
            if self._model is None:
                self._model = WordModel(self._folder / "g2p_bart_en_us")
            return self._model.say(word)

    def _fallback(self, text: str) -> str | None:
        plain = unicodedata.normalize("NFKD", text.translate(_TRANSLITERATE))
        plain = "".join(c for c in plain if not unicodedata.combining(c))
        out = []
        for digits, letters in _PIECES.findall(plain):
            if digits:
                out += [self._spelled(w) for w in _digits(digits).split()]
            elif letters.strip("'-."):
                out.append(self._spelled(letters.strip("'-.")))
        return " ".join(p for p in out if p) or None

    # -- tokens -> words
    @staticmethod
    def _split(tokens: list[_Token]) -> list[list[_Token]]:
        """Tokens -> words of one or more parts. Parts that no space separates are one word;
        punctuation stands alone and gets its phonemes here."""
        words: list[list[_Token]] = []
        grows = False  # the last word takes the next part
        for token in tokens:
            parts = [_Token(t, token.tag) for t in _SUBTOKEN.findall(token.text) or [token.text]]
            parts[-1].space = token.space
            for j, part in enumerate(parts):
                alone = True
                if part.tag == ":" and part.text == "-":
                    part.phonemes = "—"
                elif part.tag in _PUNCT_TAGS:
                    part.phonemes = _PUNCT_TAGS[part.tag]
                elif part.tag in (".", ",", ":"):
                    part.phonemes = part.text
                elif (0 < j < len(parts) - 1 and part.text == "2"
                      and (parts[j - 1].text[-1] + parts[j + 1].text[0]).isalpha()):
                    part.text = "to"  # B2B
                else:
                    alone = False
                if grows and not alone:
                    words[-1].append(part)
                else:
                    words.append([part])
                grows = not alone and not part.space
        return words

    def _compound(self, word: list[_Token], ctx: _Context) -> _Context:
        """A word of several parts (16GB, co-worker, iPhone): the longest dictionary matches
        from the right; a part nobody knows sends the whole word to the fallback."""
        left, right = 0, len(word)
        while left < right:
            span = word[left:right]
            ps = joined = None
            if all(t.phonemes is None for t in span):
                tag_ = max(span, key=lambda t: sum(1 if c == c.lower() else 2 for c in t.text)).tag
                joined = _Token("".join(t.text for t in span), tag_)
                ps = self._lexicon.say(joined, left == 0, ctx)
            if ps is not None and joined is not None:
                for t in span:
                    t.phonemes = ""
                word[left].phonemes = ps
                ctx = ctx.before(ps, joined)
                left, right = 0, left
                continue
            if left + 1 < right:
                left += 1
                continue
            right -= 1
            left = 0
            if word[right].phonemes is None:
                if not _JUNK.issuperset(word[right].text):
                    for t in word:
                        t.phonemes = ""
                    word[0].phonemes = self._fallback("".join(t.text for t in word))
                    return ctx
                word[right].phonemes = ""
        self._balance(word)
        return ctx

    @staticmethod
    def _balance(word: list[_Token]) -> None:
        """Spaces between the parts of a mixed word (16GB), fewer main stresses in a compound."""
        kinds = {0 if c.isalpha() else 1 if c in "0123456789" else 2
                 for t in word for c in t.text if c not in _JUNK}
        if len(kinds) > 1:
            for t in word[1:]:
                t.prespace = True
            return
        said = [(_PRIMARY in t.phonemes, sum(2 if c in _DIPHTHONGS else 1 for c in t.phonemes), i)
                for i, t in enumerate(word) if t.phonemes]
        if len(said) == 2 and len(word[said[0][2]].text) == 1:
            weaker = [said[1]]
        elif len(said) < 2 or sum(main for main, _, _ in said) <= (len(said) + 1) // 2:
            return
        else:
            weaker = sorted(said)[:len(said) // 2]
        for _, _, i in weaker:
            word[i].phonemes = _apply_stress(word[i].phonemes, -0.5)

    def __call__(self, text: str) -> str:
        words = self._split(tag(normalize(text)))
        ctx = _Context()
        for word in reversed(words):  # from the end: a word may depend on the next one
            if len(word) > 1:
                ctx = self._compound(word, ctx)
                continue
            token = word[0]
            if token.phonemes is None:
                token.phonemes = (self._lexicon.say(token, True, ctx)
                                  or self._fallback(token.text))
            ctx = ctx.before(token.phonemes, token)
        out = ""
        for word in words:
            said = ""
            for t in word:
                if t.prespace and said and t.phonemes:
                    said += " "
                said += t.phonemes or ""
            out += said + word[-1].space
        return out.replace("ɾ", "T").replace("ʔ", "t")


# ---------------------------------------------------------------- the other languages: espeak

ESPEAK_VOICES = {"es": "es", "fr": "fr-fr", "it": "it", "pt": "pt-br", "hi": "hi", "de": "de",
                 "nl": "nl", "ru": "ru", "tr": "tr", "sv": "sv", "da": "da", "fi": "fi",
                 "sw": "sw", "ko": "ko"}
# espeak ties the parts of one sound with "^"; the model has one symbol for each
_TIED = (("a^ɪ", "I"), ("a^ʊ", "W"), ("d^z", "ʣ"), ("d^ʒ", "ʤ"), ("e^ɪ", "A"), ("o^ʊ", "O"),
         ("s^s", "S"), ("t^s", "ʦ"), ("t^ʃ", "ʧ"), ("ɔ^ɪ", "Y"), ("ə^ʊ", "Q"))
_HINDI_FLAP = re.compile("[ड़ढ़]|[डढ]़")  # both encodings of rra, rha

_backends: dict[str, Any] = {}  # one per language: each loads its own copy of the library


def _espeak(text: str, lang: str) -> str:
    from kokoro_onnx.tokenizer import _espeak_lock  # espeak's state is shared with Kokoro

    with _espeak_lock:
        backend = _backends.get(lang)
        if backend is None:
            import espeakng_loader
            from phonemizer.backend import EspeakBackend
            from phonemizer.backend.espeak.wrapper import EspeakWrapper

            EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
            EspeakWrapper.set_library(espeakng_loader.get_library_path())
            quiet = logging.getLogger(__name__ + ".espeak")
            quiet.setLevel(logging.ERROR)  # it warns about every foreign word
            backend = _backends[lang] = EspeakBackend(
                language=ESPEAK_VOICES[lang], preserve_punctuation=True, with_stress=True,
                tie="^", language_switch="remove-flags", logger=quiet)
        lines = backend.phonemize([text])
    return lines[0].strip() if lines else ""


def _other_language(text: str, lang: str) -> str:
    if lang == "hi":
        text = text.replace("।", ".").replace("॥", ".")
    # parentheses travel through espeak as angle quotes
    text_in = text.replace("«", "“").replace("»", "”").replace("(", "«").replace(")", "»")
    ps = _espeak(text_in, lang)
    for tied, symbol in _TIED:
        ps = ps.replace(tied, symbol)
    ps = ps.replace("^", "").replace("-", "").replace("«", "(").replace("»", ")")
    if lang == "hi":  # espeak writes the flap as "r.", which looks like a full stop
        ps = re.sub(r"r\.(?=[^\s.,?!;:…])", "ɽ", ps.replace("r.h", "ɽʰ"))
        if _HINDI_FLAP.search(text):
            ps = ps.replace("r.", "ɽ")
    return ps


# ---------------------------------------------------------------- public

# Symbols the model has no row for, folded onto the nearest one it has. Whatever else is
# missing from vocab.json is dropped. (U+03B5 is the Greek epsilon, U+025B the IPA one.)
_FOLD = str.maketrans({"ɭ": "l", "ɫ": "l", "ɵ": "ø", "ε": "ɛ", "g": "ɡ",
                       " ": " ", " ": " "})

@lru_cache(maxsize=2)
def load_vocab(model_dir: Path) -> dict[str, int]:
    """Phoneme symbol -> token id."""
    return json.loads((model_dir / "vocab.json").read_text(encoding="utf-8"))


def to_phonemes(text: str, lang: str, model_dir: Path, english: English | None = None) -> str:
    """`text` as the model's symbols; those outside its vocabulary are removed. English needs
    `english` (the engine owns it and frees it with itself); without it the data is read once for
    this call."""
    model_dir = Path(model_dir)
    vocab = load_vocab(model_dir)
    text = re.sub(r"[\r\n\t]+", " ", text)
    if lang == "en":
        ps = (english or English(model_dir / "g2p"))(text)
    elif lang in ESPEAK_VOICES:
        ps = _other_language(text, lang)
    else:
        raise ValueError(f"Unsupported Kitten language: {lang!r}")
    return "".join(c for c in ps.strip().translate(_FOLD) if c in vocab)


English = _English  # the English data (dictionaries, word model): about 80 MB, owned by one engine
