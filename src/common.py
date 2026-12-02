"""Shared helpers for Workstreams 1-2 (data preparation and FLAN-T5 fine-tuning).

Every script imports from here so that length counting, prefixes and file
I/O behave identically in data prep, training, screening and evaluation.
"""
from __future__ import annotations

import json
import math
import random
import re
import unicodedata
from pathlib import Path

import pandas as pd

SEED = 42

# ---------------------------------------------------------------------------
# Text normalization
# ---------------------------------------------------------------------------

def normalize_whitespace(text: str) -> str:
    """Fix encoding oddities and collapse all whitespace to single spaces."""
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace(" ", " ")
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------------------
# Length: ONE definition used everywhere (training prefix, evaluation, API)
# ---------------------------------------------------------------------------

def word_count(text: str) -> int:
    """Words = whitespace-separated tokens that contain a letter or digit.

    "U.S. Unemployment Falls to 3.5%" -> 5 words. A lone dash or colon
    is not a word.
    """
    return sum(1 for tok in text.split() if re.search(r"[A-Za-z0-9]", tok))


def char_count(text: str) -> int:
    """Characters including spaces and punctuation, as a web CMS counts them."""
    return len(text)


def char_bucket(n_chars: int, step: int = 10) -> int:
    """Round a character count UP to the next multiple of `step`.

    A character target is a limit ("at most 70 characters"), so a 63-char
    headline is trained with the prefix <chars=70>.
    """
    return int(math.ceil(n_chars / step) * step)


def make_prefix(unit: str, target: int) -> str:
    if unit == "words":
        return f"<words={target}>"
    if unit == "chars":
        return f"<chars={target}>"
    raise ValueError(f"unit must be 'words' or 'chars', got {unit!r}")


def build_input(article: str, unit: str, target: int) -> str:
    """Input for the FINE-TUNED model (B1, B2). Training and inference both use this."""
    return f"{make_prefix(unit, target)} headline: {article}"


def build_prompt(article: str, unit: str, target: int) -> str:
    """Natural-language prompt for the UNTUNED model (B0) and the commercial API."""
    if unit == "words":
        rule = f"exactly {target} words"
    else:
        rule = f"at most {target} characters, including spaces"
    return (f"Write one news headline for the article below. The headline must be {rule}, "
            f"and every name and number in it must come from the article. "
            f"Return only the headline.\n\nArticle: {article}\n\nHeadline:")


def target_for(headline: str, unit: str) -> int:
    """The prefix value that a real headline satisfies."""
    return word_count(headline) if unit == "words" else char_bucket(char_count(headline))


def meets_length(headline: str, unit: str, target: int, word_tolerance: int = 0) -> bool:
    """Length compliance. Words: exact (or +/- tolerance). Chars: <= limit."""
    if unit == "words":
        return abs(word_count(headline) - target) <= word_tolerance
    return char_count(headline) <= target


# ---------------------------------------------------------------------------
# File I/O (JSON Lines everywhere: one example per line, easy to inspect)
# ---------------------------------------------------------------------------

def write_jsonl(records, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def df_to_jsonl(df: pd.DataFrame, path: str | Path) -> None:
    write_jsonl(df.to_dict(orient="records"), path)


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
