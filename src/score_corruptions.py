"""Score the fact checker on the human-verified corrupted-headline set.

Keeps rows with human_ok == 1, runs fact_check, and reports, per error type, recall (share
of corrupted headlines flagged) and precision (share of flags that were real errors, with
the verified originals as the negatives). "Flagged" = status is not "supported"; the
stricter view (status == "unsupported" only) is reported beside it.

  python src/score_corruptions.py --sheet $shared/human_eval/corruptions.csv \
      --out results/checker_corruptions.md
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from fact_check import check


def pct(k, n):
    return f"{100 * k / n:.1f}%" if n else "-"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sheet", required=True)
    ap.add_argument("--out")
    args = ap.parse_args()

    df = pd.read_csv(args.sheet, dtype=str, keep_default_na=False)
    unchecked = (df["human_ok"].str.strip() == "").sum()
    if unchecked:
        raise SystemExit(f"{unchecked} rows have no human_ok yet; verify every row first (1 = keep, 0 = drop)")
    df = df[df["human_ok"].str.strip() == "1"].copy()
    status = [check(a, h)["status"] for a, h in zip(df["article"], df["headline"])]
    df["status"] = status
    df["flag_any"] = df["status"] != "supported"
    df["flag_strict"] = df["status"] == "unsupported"

    neg = df[df["error_type"] == "original"]
    lines = ["# Fact checker on human-verified corrupted headlines", "",
             f"Verified rows: {len(df)} ({len(neg)} correct originals). Flagged = not supported "
             "(strict = unsupported only, excluding insufficient evidence).", "",
             "| Error type | n | Recall | Precision | Recall (strict) | Precision (strict) |",
             "|---|---:|---:|---:|---:|---:|"]
    for kind in ["name", "quantity", "relation"]:
        pos = df[df["error_type"] == kind]
        row = [kind, str(len(pos))]
        for col in ["flag_any", "flag_strict"]:
            tp, fp = int(pos[col].sum()), int(neg[col].sum())
            row += [pct(tp, len(pos)), pct(tp, tp + fp)]
        lines.append("| " + " | ".join([row[0], row[1], row[2], row[3], row[4], row[5]]) + " |")
    lines += ["", f"False alarms on correct originals: {pct(int(neg['flag_any'].sum()), len(neg))} "
              f"(strict {pct(int(neg['flag_strict'].sum()), len(neg))})."]
    report = "\n".join(lines) + "\n"
    print(report)
    if args.out:
        Path(args.out).write_text(report)


if __name__ == "__main__":
    main()
