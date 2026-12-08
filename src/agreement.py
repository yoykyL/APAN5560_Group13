"""Cohen's kappa between two labelers who rated the same rows.

  # screening review sheet (Task 6)
  python src/agreement.py --a $shared/data/screened/review_sheet.csv \
      --b $shared/data/screened/review_sheet_labeler2.csv --key review_id --cols label
  # human review (Task 5); ratings use quadratic weights
  python src/agreement.py --a .../review_sheet_annotator1.csv --b .../review_sheet_annotator2.csv \
      --key headline_id --cols factual_error informative_1to5 readable_1to5
"""
from __future__ import annotations

import argparse

import pandas as pd
from sklearn.metrics import cohen_kappa_score


def agreement(a: pd.DataFrame, b: pd.DataFrame, key: str, col: str) -> str:
    m = a[[key, col]].merge(b[[key, col]], on=key, suffixes=("_a", "_b"))
    m = m[(m[f"{col}_a"].astype(str).str.strip() != "") & (m[f"{col}_b"].astype(str).str.strip() != "")]
    if m.empty:
        return f"{col}: no rows labelled by both"
    x, y = m[f"{col}_a"].astype(str).str.strip().str.lower(), m[f"{col}_b"].astype(str).str.strip().str.lower()
    ordinal = x.str.fullmatch(r"\d+").all() and y.str.fullmatch(r"\d+").all() and len(set(x) | set(y)) > 2
    weights = "quadratic" if ordinal else None
    kappa = cohen_kappa_score(x, y, weights=weights)
    agree = (x == y).mean()
    note = " (quadratic-weighted)" if weights else ""
    return f"{col}: n={len(m)}, raw agreement {100 * agree:.1f}%, Cohen's kappa{note} {kappa:.2f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True), ap.add_argument("--b", required=True)
    ap.add_argument("--key", required=True), ap.add_argument("--cols", nargs="+", required=True)
    args = ap.parse_args()
    a = pd.read_csv(args.a, dtype=str, keep_default_na=False)
    b = pd.read_csv(args.b, dtype=str, keep_default_na=False)
    for col in args.cols:
        print(agreement(a, b, args.key, col))


if __name__ == "__main__":
    main()
