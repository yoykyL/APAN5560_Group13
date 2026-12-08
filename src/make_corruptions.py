"""Build a corrupted-headline test set for the fact checker (names, quantities, event relations).

Starts from real reference headlines that the checker marks supported, then makes one
controlled error per row:
  name      - a PERSON/ORG/GPE in the headline is replaced by one of the same type taken
              from another article and absent from this article
  quantity  - a number in the headline is changed to a value absent from the article
  relation  - two different names in the headline swap places ("A beats B" -> "B beats A")
Originals are kept as correct rows, so the checker's false alarms can be measured too.
Every row must be verified by a person before scoring (column `human_ok`).

  python src/make_corruptions.py --requests $shared/outputs/requests_ccnews.jsonl \
      $shared/outputs/requests_xsum.jsonl $shared/outputs/requests_campus.jsonl \
      --per-type 60 --out $shared/human_eval/corruptions.csv
"""
from __future__ import annotations

import argparse
import random
import re

import pandas as pd

from common import SEED, read_jsonl
from fact_check import check

NAME_LABELS = {"PERSON", "ORG", "GPE"}
NUM = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(?![\w])")


def changed_number(text: str, rng: random.Random) -> str:
    value = float(text.replace(",", ""))
    if value < 10:
        new = value + rng.choice([2, 3, 4])
    else:
        new = value * rng.choice([1.5, 2, 3])
    new_text = f"{new:,.0f}" if "," in text else (f"{new:g}" if "." in text else f"{round(new)}")
    return new_text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--requests", nargs="+", required=True, help="request files (need reference_title)")
    ap.add_argument("--per-type", type=int, default=60, help="target rows per error type, before human checks")
    ap.add_argument("--originals", type=int, default=60, help="uncorrupted rows to keep as negatives")
    ap.add_argument("--out", required=True, help="CSV (contains article text: Drive only)")
    args = ap.parse_args()

    import spacy
    nlp = spacy.load("en_core_web_sm")
    rng = random.Random(SEED)

    pool = []
    for path in args.requests:
        for r in read_jsonl(path):
            if r.get("reference_title"):
                pool.append({"set": path.split("requests_")[-1].replace(".jsonl", ""), **r})
    rng.shuffle(pool)
    print(f"{len(pool)} requests with a reference headline")

    # names by type from all headlines, for swaps from other articles
    docs = list(nlp.pipe([r["reference_title"] for r in pool], batch_size=128))
    by_label = {lab: sorted({e.text for d in docs for e in d.ents if e.label_ == lab}) for lab in NAME_LABELS}

    rows, counts = [], {"original": 0, "name": 0, "quantity": 0, "relation": 0}
    for r, doc in zip(pool, docs):
        if all(counts[k] >= args.per_type for k in ("name", "quantity", "relation")) \
                and counts["original"] >= args.originals:
            break
        head, art = r["reference_title"], r["article"]
        if not check(art, head)["supported"]:
            continue                       # only start from headlines the checker supports
        art_low = art.lower()
        made = []
        ents = [e for e in doc.ents if e.label_ in NAME_LABELS]
        if ents and counts["name"] < args.per_type:
            e = rng.choice(ents)
            options = [n for n in by_label[e.label_] if n.lower() not in art_low and n.lower() != e.text.lower()]
            if options:
                new = rng.choice(options)
                made.append(("name", head[:e.start_char] + new + head[e.end_char:], f"{e.text} -> {new}"))
        nums = list(NUM.finditer(head))
        if nums and counts["quantity"] < args.per_type:
            m = rng.choice(nums)
            new = changed_number(m.group(1), rng)
            if new.replace(",", "") not in art.replace(",", ""):
                made.append(("quantity", head[:m.start(1)] + new + head[m.end(1):], f"{m.group(1)} -> {new}"))
        distinct = []
        for e in ents:
            if e.text not in [x.text for x in distinct]:
                distinct.append(e)
        if len(distinct) >= 2 and counts["relation"] < args.per_type:
            a, b = distinct[0], distinct[1]
            swapped = head[:a.start_char] + b.text + head[a.end_char:b.start_char] + a.text + head[b.end_char:]
            made.append(("relation", swapped, f"swap {a.text} <-> {b.text}"))
        if not made:
            continue
        if counts["original"] < args.originals:
            rows.append({"set": r["set"], "id": r["id"], "error_type": "original", "should_flag": 0,
                         "headline": head, "original": head, "change": "", "article": art})
            counts["original"] += 1
        for kind, text, change in made:
            if counts[kind] < args.per_type:
                rows.append({"set": r["set"], "id": r["id"], "error_type": kind, "should_flag": 1,
                             "headline": text, "original": head, "change": change, "article": art})
                counts[kind] += 1

    df = pd.DataFrame(rows)
    df.insert(0, "row_id", [f"c{i:04d}" for i in range(len(df))])
    df["human_ok"] = ""          # reviewer: 1 = the label is right (error is real / original is correct), 0 = drop
    df["human_note"] = ""
    df.to_csv(args.out, index=False)
    print(f"Saved {len(df)} rows -> {args.out}: {counts}")


if __name__ == "__main__":
    main()
