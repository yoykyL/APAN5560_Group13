"""Score the blind B0-B4 human review: per-system factual error rate, informativeness,
readability, preference, and the primary outcome (length met and judged supported).

  python src/score_review.py --key $shared/human_eval/review/review_key.jsonl \
      --sheets $shared/human_eval/review/review_sheet_annotator1.csv \
               $shared/human_eval/review/review_sheet_annotator2.csv \
      --out results/human_review.md
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from agreement import agreement
from common import read_jsonl

SYSTEMS = ["B0", "B1", "B2", "B3", "B4"]


def fmt(x) -> str:
    return "-" if pd.isna(x) else f"{x:.2f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--key", required=True)
    ap.add_argument("--sheets", nargs="+", required=True)
    ap.add_argument("--out")
    args = ap.parse_args()

    key = read_jsonl(args.key)
    present = sorted({s for k in key for s in k["systems"] + k["abstained"]})
    systems = [s for s in SYSTEMS if s in present]
    items = sorted({k["item"] for k in key})
    sheets = [pd.read_csv(p, dtype=str, keep_default_na=False) for p in args.sheets]
    for p, s in zip(args.sheets, sheets):
        blank = (s["factual_error"].str.strip() == "").sum()
        if blank:
            raise SystemExit(f"{p}: {blank} rows have no factual_error; finish rating first")

    rows = []   # one row per (annotator, system, item)
    for a, s in enumerate(sheets, 1):
        by_id = s.set_index("headline_id")
        seen_abstained = set()
        best = {r["item"]: r["headline_id"] for _, r in s.iterrows() if r["best"].strip() not in ("", "0")}
        for k in key:
            for system in systems:
                if system in k["systems"]:
                    r = by_id.loc[k["headline_id"]]
                    err = r["factual_error"].strip() == "1"
                    rows.append({"annotator": a, "system": system, "item": k["item"], "returned": True,
                                 "error": err, "primary": (not err) and k["meets_length"],
                                 "inf": pd.to_numeric(r.get("informative_1to5", ""), errors="coerce"),
                                 "read": pd.to_numeric(r.get("readable_1to5", ""), errors="coerce"),
                                 "best": best.get(k["item"]) == k["headline_id"]})
                elif system in k["abstained"] and (system, k["item"]) not in seen_abstained:
                    seen_abstained.add((system, k["item"]))   # count an abstention once per request
                    rows.append({"annotator": a, "system": system, "item": k["item"], "returned": False,
                                 "error": False, "primary": False, "inf": None, "read": None, "best": False})
    df = pd.DataFrame(rows)

    lines = ["# Human review of B0–B4", "",
             f"{len(items)} requests, {len(sheets)} annotators, blind and shuffled. Rates are averaged over annotators.",
             "Primary outcome = requested length met and judged factually correct, over all sampled requests "
             "(an abstention counts as not met).", "",
             "| System | Returned | Factual error rate (returned) | Primary outcome | Informativeness (1–5) | Readability (1–5) | Chosen as best |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for system in systems:
        d = df[df["system"] == system]
        ret = d[d["returned"]]
        n_items = d["item"].nunique()
        lines.append(f"| {system} | {ret['item'].nunique()}/{n_items} | {100 * ret['error'].mean():.1f}% | "
                     f"{100 * d['primary'].mean():.1f}% | {fmt(ret['inf'].mean())} | {fmt(ret['read'].mean())} | "
                     f"{100 * d['best'].mean():.1f}% |")
    if len(sheets) == 2:
        lines += ["", "Agreement between annotators (per headline):", ""]
        for col in [c for c in ["factual_error", "informative_1to5", "readable_1to5"] if c in sheets[0]]:
            lines.append("- " + agreement(sheets[0], sheets[1], "headline_id", col))
    report = "\n".join(lines) + "\n"
    print(report)
    if args.out:
        Path(args.out).write_text(report)


if __name__ == "__main__":
    main()
