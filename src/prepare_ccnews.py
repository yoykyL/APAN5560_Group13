"""Workstream 1: clean, normalize, deduplicate, group, split and sample CC News.

Run (full):   python src/prepare_ccnews.py --out-dir data/processed
Run (test):   python src/prepare_ccnews.py --input my_small.parquet --out-dir data/test_run

Output in --out-dir:
  train_full.jsonl   all training-split pairs that survived cleaning
  train.jsonl        the sampled training set (--train-size rows)
  validation.jsonl   validation split
  test.jsonl         test split
  test_eval500.jsonl a fixed 500-article sample of test for evaluation
  prep_stats.json    row counts after every step (put these in the report)
  removed_examples.jsonl  up to 50 examples per removal reason, for spot checks
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

from common import SEED, df_to_jsonl, normalize_whitespace, word_count, write_jsonl

# ---------------------------------------------------------------------------
# Rules (edit these lists after you spot-check removed_examples.jsonl)
# ---------------------------------------------------------------------------

MIN_ARTICLE_CHARS = 300
MIN_TITLE_WORDS = 4
MAX_TITLE_WORDS = 20
MAX_ARTICLE_CHARS_KEPT = 3000  # FLAN-T5 reads ~512 tokens (~2,000 chars) anyway

BOILERPLATE = [
    r"we use cookies", r"accept (our|all) cookies", r"cookie policy",
    r"enable javascript", r"javascript is (disabled|required)",
    r"subscribe (now|today)", r"thank you for subscribing", r"could not subscribe",
    r"sign up for our newsletter", r"get daily updates directly to your inbox",
    r"already a (paid )?subscriber", r"log ?in to continue", r"forgot your password",
    r"please enable", r"your browser (does not|doesn't) support",
    r"media playback is not supported", r"share this:? (email|print|facebook)",
    r"newsletter\" newsletter", r"opt-in box", r"activation email", r"activate now",
    r"email address:\s*password:", r"only one user is able to be signed in",
]
BOILERPLATE_RE = re.compile("|".join(BOILERPLATE), re.IGNORECASE)

NON_NEWS_TITLE = [
    r"^brief[-– ]", r"market (size|report|share|analysis|research)",
    r"earnings call transcript", r"job opportunit", r"\b\d+\s?ml\b",
    r"press release", r"^dgap-", r"^\W*(sponsored|advertisement)",
]
NON_NEWS_TITLE_RE = re.compile("|".join(NON_NEWS_TITLE), re.IGNORECASE)

STOPWORDS = set("""a an the of to in on for and or but at by with from as is are was were be
been it its this that these those he she they we you i his her their our your not no
after before over under into about up down out off than then so if""".split())


# ---------------------------------------------------------------------------
# Step helpers
# ---------------------------------------------------------------------------

def normalize_title(title: str) -> str:
    """Strip site names and other decorations from a CC News title."""
    t = normalize_whitespace(title)
    # "Headline | Site Name" -> keep the longest segment (usually the headline)
    if " | " in t:
        t = max(t.split(" | "), key=lambda s: word_count(s))
    # "Headline - Site Name": drop a short trailing segment
    parts = t.rsplit(" - ", 1)
    if len(parts) == 2 and word_count(parts[1]) <= 6 and word_count(parts[0]) >= 4:
        t = parts[0]
    # "Headline - WTOC-TV: Savannah, Beaufort, SC, News ..." (site + tagline)
    t = re.sub(r"\s[-–]\s[^-–]*\b(news|tv|radio|weather)\b[^-–]*$", "", t, flags=re.I)
    t = re.sub(r"^《[^》]*》\s*", "", t)          # "《TAIPEI TIMES》 Headline"
    t = re.sub(r"\s*⋆.*$", "", t)                # "Headline ⋆ 94.3 Rev-FM"
    return t.strip(" -–|:")


def content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS and len(w) > 2}


def removal_reason(title: str, article: str) -> str | None:
    """Return why a row should be dropped, or None to keep it."""
    if not title or not article:
        return "empty"
    if len(article) < MIN_ARTICLE_CHARS:
        return "article_too_short"
    n = word_count(title)
    if n < MIN_TITLE_WORDS:
        return "title_too_short"
    if n > MAX_TITLE_WORDS:
        return "title_too_long"
    if NON_NEWS_TITLE_RE.search(title):
        return "non_news_title"
    if BOILERPLATE_RE.search(article[:200]) or len(BOILERPLATE_RE.findall(article)) >= 3:
        return "boilerplate"
    if not (content_words(title) & content_words(article)):
        return "no_title_article_overlap"   # likely a mismatched pair
    return None


def title_key(title: str) -> str:
    """Near-duplicate key: lowercase content words of the title, sorted."""
    return " ".join(sorted(content_words(title)))


def lead_key(article: str) -> str:
    """Fingerprint of the article's first 40 words (catches syndicated copies)."""
    words = re.findall(r"[a-z0-9]+", article.lower())[:40]
    return hashlib.md5(" ".join(words).encode()).hexdigest()


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def assign_groups(df: pd.DataFrame) -> pd.Series:
    """Rows sharing a title key OR a lead fingerprint end up in one group."""
    uf = UnionFind(len(df))
    for col in ("title_key", "lead_key"):
        first_seen = {}
        for i, key in enumerate(df[col].tolist()):
            if not key:
                continue
            if key in first_seen:
                uf.union(first_seen[key], i)
            else:
                first_seen[key] = i
    return pd.Series([uf.find(i) for i in range(len(df))], index=df.index)


def split_by_group(df: pd.DataFrame, val_frac=0.05, test_frac=0.05, seed=SEED):
    groups = df["group_id"].drop_duplicates().sample(frac=1.0, random_state=seed).tolist()
    n = len(groups)
    n_test, n_val = int(n * test_frac), int(n * val_frac)
    test_g = set(groups[:n_test])
    val_g = set(groups[n_test:n_test + n_val])
    split = df["group_id"].map(lambda g: "test" if g in test_g else "validation" if g in val_g else "train")
    return {s: df[split == s].reset_index(drop=True) for s in ("train", "validation", "test")}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def load_raw(input_path: str | None) -> pd.DataFrame:
    if input_path:
        p = Path(input_path)
        df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_json(p, lines=True)
    else:
        from datasets import load_dataset
        ds = load_dataset("sentence-transformers/ccnews", "pair", split="train")
        df = ds.to_pandas()
    return df[["title", "article"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", help="local .parquet/.jsonl with title,article (skip to download from Hugging Face)")
    ap.add_argument("--out-dir", default="data/processed")
    ap.add_argument("--train-size", type=int, default=150_000, help="sample 100k-200k depending on GPU time")
    ap.add_argument("--eval-size", type=int, default=500)
    ap.add_argument("--max-raw", type=int, help="use only N random raw rows (quick trial run)")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stats = {}

    df = load_raw(args.input)
    if args.max_raw:
        df = df.sample(n=min(args.max_raw, len(df)), random_state=SEED).reset_index(drop=True)
    stats["0_raw"] = len(df)

    # Step 1-3: normalize, then filter malformed / boilerplate / non-news rows
    df["title"] = df["title"].map(normalize_title)
    df["article"] = df["article"].map(normalize_whitespace)
    reasons = [removal_reason(t, a) for t, a in zip(df["title"], df["article"])]
    df["reason"] = reasons
    removed = df[df["reason"].notna()]
    stats["removed_by_reason"] = removed["reason"].value_counts().to_dict()
    samples = pd.concat(
        [g.sample(min(len(g), 50), random_state=SEED) for _, g in removed.groupby("reason")]
        or [removed])
    write_jsonl(
        [{"reason": r, "title": t, "article": a[:300]} for r, t, a in
         zip(samples["reason"], samples["title"], samples["article"])],
        out / "removed_examples.jsonl")
    df = df[df["reason"].isna()].drop(columns="reason")
    stats["1_after_filters"] = len(df)

    # Step 4a: exact duplicates
    df = df.drop_duplicates(subset=["title", "article"]).drop_duplicates(subset=["title"])
    stats["2_after_exact_dedup"] = len(df)

    # Step 4b: group closely related articles
    df = df.reset_index(drop=True)
    df["title_key"] = df["title"].map(title_key)
    df["lead_key"] = df["article"].map(lead_key)
    df["group_id"] = assign_groups(df)
    stats["3_groups"] = int(df["group_id"].nunique())

    # Step 5: split by group
    df["article"] = df["article"].str.slice(0, MAX_ARTICLE_CHARS_KEPT)
    df["id"] = [f"cc{i:07d}" for i in range(len(df))]
    keep_cols = ["id", "group_id", "title", "article"]
    splits = split_by_group(df[keep_cols])
    for name, part in splits.items():
        stats[f"4_{name}"] = len(part)

    # Leakage check: no group may appear in two splits
    g = {k: set(v["group_id"]) for k, v in splits.items()}
    assert not (g["train"] & g["test"]) and not (g["train"] & g["validation"]) and not (g["validation"] & g["test"])

    # Step 6: sample training set; fixed evaluation sample
    train = splits["train"]
    train_sample = train.sample(n=min(args.train_size, len(train)), random_state=SEED)
    test_eval = splits["test"].sample(n=min(args.eval_size, len(splits["test"])), random_state=SEED)
    stats["5_train_sampled"] = len(train_sample)
    stats["5_test_eval"] = len(test_eval)

    df_to_jsonl(train, out / "train_full.jsonl")
    df_to_jsonl(train_sample, out / "train.jsonl")
    df_to_jsonl(splits["validation"], out / "validation.jsonl")
    df_to_jsonl(splits["test"], out / "test.jsonl")
    df_to_jsonl(test_eval, out / "test_eval500.jsonl")
    (out / "prep_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
