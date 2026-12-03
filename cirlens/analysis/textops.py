"""Text tags and counterfactual edits of modification texts.

Tags turn each query into slices (color words, negation, counting, ...).
The edits test whether a model reads the text as a structured instruction or
as a bag of words:

* ``shuffle``: the words in a random order;
* ``swap``: two attribute words of the same kind trade places, as in
  "red shirt with a blue collar" -> "blue shirt with a red collar";
* ``replace``: one attribute word becomes a contrasting one ("red" -> "blue").

A model that binds attributes to their objects should rank the target lower
after ``swap`` and ``replace``. If the rank stays the same, the model ignores
which object an attribute belongs to, or ignores the attribute.
"""
from __future__ import annotations

import random
import re
import zlib
from typing import Dict, List, Optional, Tuple

COLORS = [
    "red", "blue", "green", "yellow", "black", "white", "gray", "grey", "pink", "purple",
    "orange", "brown", "beige", "navy", "teal", "maroon", "gold", "golden", "silver",
    "khaki", "tan", "cream", "turquoise", "lavender", "violet", "olive", "burgundy",
    "magenta", "cyan", "coral", "mint", "peach", "ivory", "charcoal", "mustard", "lilac",
    "aqua", "indigo", "rust", "copper", "bronze", "nude", "blush", "emerald", "fuchsia",
    "crimson", "scarlet", "plum", "wine", "multicolored", "multicolor", "colorful",
]
MATERIALS = [
    "leather", "denim", "cotton", "silk", "satin", "lace", "wool", "woolen", "knit",
    "knitted", "velvet", "linen", "suede", "chiffon", "metal", "metallic", "wooden", "wood",
    "plastic", "glass", "fur", "furry", "nylon", "polyester", "sequin", "sequins", "sequined",
    "mesh", "corduroy", "ceramic", "paper", "stone", "rubber", "canvas", "tweed", "fleece",
    "jersey", "sheer", "crochet", "straw", "marble", "brick", "concrete", "steel",
]
PATTERNS = [
    "striped", "stripes", "stripe", "floral", "flowers", "flowery", "plaid", "polka", "dots",
    "dotted", "checkered", "checked", "printed", "print", "prints", "graphic", "logo",
    "solid", "patterned", "pattern", "leopard", "zebra", "camo", "camouflage", "paisley",
    "houndstooth", "geometric", "abstract",
]
ATTRIBUTE_LEXICONS: Dict[str, List[str]] = {
    "color": COLORS,
    "material": MATERIALS,
    "pattern": PATTERNS,
}
_CANONICAL = {
    "grey": "gray", "golden": "gold", "multicolor": "multicolored", "woolen": "wool",
    "knitted": "knit", "wooden": "wood", "furry": "fur", "sequins": "sequin",
    "sequined": "sequin", "stripes": "striped", "stripe": "striped", "flowers": "floral",
    "flowery": "floral", "dots": "polka", "dotted": "polka", "checked": "checkered",
    "prints": "print", "printed": "print", "camo": "camouflage", "metallic": "metal",
}
# Contrasting replacements for the ``replace`` edit; other words map to the
# first word of their lexicon that is not already in the text.
_CONTRAST = {
    "red": "blue", "blue": "red", "black": "white", "white": "black", "green": "purple",
    "yellow": "purple", "pink": "green", "purple": "yellow", "gray": "orange",
    "orange": "gray", "brown": "pink", "navy": "orange", "beige": "black",
    "leather": "cotton", "denim": "silk", "cotton": "leather", "silk": "denim",
    "wool": "leather", "lace": "denim", "metal": "wood", "wood": "metal",
    "plastic": "metal", "glass": "wood", "striped": "floral", "floral": "striped",
    "plaid": "polka", "polka": "plaid", "solid": "striped", "print": "solid",
}

_TAG_PATTERNS = {
    "count": r"\b(one|two|three|four|five|six|seven|eight|nine|ten|single|pair|couple|several|"
             r"multiple|many|more|fewer|less|only|both|\d+)\b",
    "negation": r"\b(no|not|without|none|nothing|never|remove|removed|n't|isn't|doesn't|don't|"
                r"aren't|instead)\b",
    "spatial": r"\b(left|right|top|bottom|above|below|behind|front|beside|next to|near|under|"
               r"underneath|inside|outside|center|middle|corner|background|foreground)\b",
    "viewpoint": r"\b(angle|view|closer|close-up|closeup|zoom|zoomed|far|farther|facing|camera|"
                 r"perspective|mirror|mirrored|flip|flipped|rotate|rotated|crop|cropped)\b",
    "size": r"\b(bigger|larger|smaller|longer|shorter|wider|narrower|tighter|looser|taller|"
            r"thinner|thicker)\b",
    "add_remove": r"\b(add|adds|added|adding|remove|removes|removed|removing|replace|replaced|"
                  r"change|changed|swap|swapped)\b",
}
_TAG_RE = {k: re.compile(v, re.IGNORECASE) for k, v in _TAG_PATTERNS.items()}
_WORD_RE = {
    kind: re.compile(r"\b(" + "|".join(sorted(map(re.escape, words), key=len, reverse=True)) + r")\b",
                     re.IGNORECASE)
    for kind, words in ATTRIBUTE_LEXICONS.items()
}

TAG_DESCRIPTIONS = {
    "color": "mentions a color",
    "material": "mentions a material",
    "pattern": "mentions a pattern",
    "multi_attribute": "two or more different attribute words of one kind",
    "count": "counting or quantity words",
    "negation": "negation or removal",
    "spatial": "spatial words (left, behind, background, ...)",
    "viewpoint": "viewpoint or framing (angle, zoom, closer, ...)",
    "size": "size comparisons (bigger, longer, ...)",
    "add_remove": "explicit edit verbs (add, remove, change, ...)",
    "len:short": "5 words or fewer",
    "len:medium": "6 to 12 words",
    "len:long": "more than 12 words",
}


def canonical(word: str) -> str:
    w = word.lower()
    return _CANONICAL.get(w, w)


def attribute_mentions(text: str) -> List[Tuple[str, str, int, int]]:
    """(kind, word, start, end) for every attribute word, in text order."""
    found = []
    for kind, rx in _WORD_RE.items():
        for m in rx.finditer(text):
            found.append((kind, m.group(0), m.start(), m.end()))
    found.sort(key=lambda t: t[2])
    return found


def tags(text: str) -> List[str]:
    out = []
    mentions = attribute_mentions(text)
    kinds = {k for k, *_ in mentions}
    out += [k for k in ATTRIBUTE_LEXICONS if k in kinds]
    for kind in ATTRIBUTE_LEXICONS:
        values = {canonical(w) for k, w, *_ in mentions if k == kind}
        if len(values) >= 2:
            out.append("multi_attribute")
            break
    out += [name for name, rx in _TAG_RE.items() if rx.search(text)]
    n = len(text.split())
    out.append("len:short" if n <= 5 else "len:medium" if n <= 12 else "len:long")
    return out


def _match_case(src: str, word: str) -> str:
    if src.isupper():
        return word.upper()
    if src[:1].isupper():
        return word[:1].upper() + word[1:]
    return word


def _seed(key: str, seed: int) -> int:
    return zlib.crc32(f"{seed}:{key}".encode())


def shuffle_words(text: str, key: str = "", seed: int = 0) -> Optional[str]:
    """The words of ``text`` in a random (deterministic) order; None if too short."""
    words = text.split()
    if len(set(w.lower() for w in words)) < 3:
        return None
    rng = random.Random(_seed(key, seed))
    for _ in range(20):
        perm = words[:]
        rng.shuffle(perm)
        if perm != words:
            return " ".join(perm)
    return None


_COORDINATION = {"", "and", "or", "&", "and/or", "n"}


def swap_attributes(text: str) -> Optional[Tuple[str, Tuple[str, str]]]:
    """Swap two different attribute words of the same kind.

    Coordinated words ("black and white", "red/blue") describe the same thing,
    so swapping them changes nothing; such pairs are skipped.
    """
    mentions = attribute_mentions(text)
    for kind in ATTRIBUTE_LEXICONS:
        same_kind = [m for m in mentions if m[0] == kind]
        for i, (_, w1, s1, e1) in enumerate(same_kind):
            for _, w2, s2, e2 in same_kind[i + 1:]:
                if canonical(w1) == canonical(w2):
                    continue
                between = text[e1:s2].strip(" ,/&-").lower()
                if between in _COORDINATION:
                    continue
                new = (text[:s1] + _match_case(w1, w2.lower()) + text[e1:s2]
                       + _match_case(w2, w1.lower()) + text[e2:])
                return new, (w1, w2)
    return None


def replace_attribute(text: str) -> Optional[Tuple[str, Tuple[str, str]]]:
    """Replace the first attribute word with a contrasting word of the same kind."""
    mentions = attribute_mentions(text)
    if not mentions:
        return None
    present = {canonical(w) for _, w, *_ in mentions}
    for kind in ATTRIBUTE_LEXICONS:  # colors first, then materials, then patterns
        for k, word, start, end in mentions:
            if k != kind:
                continue
            c = canonical(word)
            repl = _CONTRAST.get(c)
            if repl is None or repl in present:
                repl = next((w for w in ATTRIBUTE_LEXICONS[kind]
                             if canonical(w) != c and canonical(w) not in present), None)
            if repl is None:
                continue
            return text[:start] + _match_case(word, repl) + text[end:], (word, repl)
    return None


def drop_each_word(text: str) -> List[Tuple[str, str]]:
    """(word, text without that word) for each word, for word attributions."""
    words = text.split()
    return [(w, " ".join(words[:i] + words[i + 1:])) for i, w in enumerate(words)]
