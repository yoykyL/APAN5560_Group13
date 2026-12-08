"""Blind human-review sheet for B0-B4 headlines.

Samples --per-set requests from each test set. For each request it shows every distinct
headline that B0-B4 returned, shuffled and labelled A, B, C..., with no system names.
Identical headlines from two systems are shown once and scored for both. B3/B4
abstentions are not shown; the key records them.

  python src/make_review_sheet.py --shared $shared --per-set 10 \
      --out-dir $shared/human_eval/review

Writes review_sheet_annotator1.csv and review_sheet_annotator2.csv (same rows; give one to
each person) and review_key.jsonl (which systems wrote each headline: do not open while rating).
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pandas as pd

from common import SEED, meets_length, read_jsonl

SETS = ["ccnews", "numhg", "xsum", "campus"]
LETTERS = "ABCDEFGH"


def system_files(shared: Path, s: str) -> dict[str, Path]:
    out = shared / "outputs"
    return {"B0": out / "headlines" / f"{s}_b0.jsonl", "B1": out / "headlines" / f"{s}_b1.jsonl",
            "B2": out / "headlines" / f"{s}_b2.jsonl", "B3": out / "reranked" / f"{s}_b3.jsonl",
            "B4": out / "regenerated" / f"{s}_b4.jsonl"}


def chosen(row: dict) -> str:
    if row.get("selection", {}).get("status") == "no_eligible_candidate":
        return ""
    return (row.get("headline") or "").strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shared", required=True, type=Path)
    ap.add_argument("--sets", nargs="+", default=SETS)
    ap.add_argument("--per-set", type=int, default=10)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--systems", nargs="+", default=["B0", "B1", "B2", "B3", "B4"],
                    help="systems to include, e.g. B0 B2 B4 for a smaller review")
    ap.add_argument("--simple", action="store_true",
                    help="only factual_error and best (no informativeness/readability ratings)")
    args = ap.parse_args()
    rng = random.Random(SEED)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    sheet, key = [], []
    for s in args.sets:
        reqs = {r["id"]: r for r in read_jsonl(args.shared / "outputs" / f"requests_{s}.jsonl")}
        outs = {name: {r["id"]: r for r in read_jsonl(p)}
                for name, p in system_files(args.shared, s).items() if name in args.systems}
        ids = [i for i in reqs if all(i in o for o in outs.values())]
        for n, rid in enumerate(rng.sample(ids, min(args.per_set, len(ids)))):
            req = reqs[rid]
            item = f"{s}-{n + 1:02d}"
            heads: dict[str, list[str]] = {}
            abstained = []
            for name, o in outs.items():
                h = chosen(o[rid])
                if h:
                    heads.setdefault(h, []).append(name)
                else:
                    abstained.append(name)
            texts = list(heads)
            rng.shuffle(texts)
            target = f"{req['target']} words exactly" if req["unit"] == "words" else f"at most {req['target']} characters"
            for letter, h in zip(LETTERS, texts):
                hid = f"{item}-{letter}"
                row = {"item": item, "headline_id": hid, "requested_length": target,
                       "headline": h, "factual_error": "", "error_note": "",
                       "informative_1to5": "", "readable_1to5": "", "best": "",
                       "article": req["article"]}
                if args.simple:
                    del row["informative_1to5"], row["readable_1to5"]
                sheet.append(row)
                key.append({"headline_id": hid, "item": item, "set": s, "request_id": rid,
                            "systems": heads[h], "meets_length": meets_length(h, req["unit"], req["target"]),
                            "abstained": abstained})
            if not texts:
                key.append({"headline_id": None, "item": item, "set": s, "request_id": rid,
                            "systems": [], "meets_length": False, "abstained": abstained})

    df = pd.DataFrame(sheet)
    for k in (1, 2):
        df.to_csv(args.out_dir / f"review_sheet_annotator{k}.csv", index=False)
    with open(args.out_dir / "review_key.jsonl", "w") as f:
        for k in key:
            f.write(json.dumps(k) + "\n")
    print(f"{df['item'].nunique()} requests, {len(df)} headlines to rate -> {args.out_dir}")


if __name__ == "__main__":
    main()
