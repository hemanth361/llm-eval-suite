"""Tokenising helpers shared by the retriever, the stub model and the scorers."""

from __future__ import annotations

import re

STOPWORDS = frozenset(
    """a an the and or but if of to in on at by for with from as is are was were be been being do does did
    doing have has had i you your yours we our it its this that these those my me can could should would will
    shall may might must what which who whom when where why how there here than then so not no yes about into
    over after before during per up down out any all each every some such only own same just also very
    please tell much many""".split()
)

_TOKEN = re.compile(r"[a-z0-9]+(?:[.-][a-z0-9]+)*")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_NUMBER = re.compile(r"\d+(?:[.,-]\d+)*")


def normalize(text: str) -> str:
    return text.lower().replace("’", "'").replace("‘", "'")


def stem(token: str) -> str:
    """Tiny suffix stripper: enough to match 'customers'/'customer', 'credited'/'credit'."""
    if len(token) > 5 and token.endswith(("sses", "xes", "zes", "ches", "shes")):
        return token[:-2]
    for suffix in ("ing", "ed", "s"):
        if len(token) > len(suffix) + 3 and token.endswith(suffix) and not token.endswith("ss"):
            base = token[: -len(suffix)]
            if suffix != "s" and len(base) > 2 and base[-1] == base[-2] and base[-1] not in "aeiouls":
                base = base[:-1]  # topped -> top, planned -> plan
            token = base
            break
    # close / closes / closing / closed all meet at "clos"
    return token[:-1] if len(token) > 4 and token.endswith("e") else token


def content_tokens(text: str) -> list[str]:
    return [stem(t) for t in _TOKEN.findall(normalize(text)) if t not in STOPWORDS]


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE.split(text.strip()) if s.strip()]


def numbers(text: str) -> set[str]:
    return set(_NUMBER.findall(text))


def approx_tokens(text: str) -> int:
    """Rough token estimate for the offline stub (~1.3 tokens per word)."""
    return max(1, round(len(text.split()) * 1.3))
