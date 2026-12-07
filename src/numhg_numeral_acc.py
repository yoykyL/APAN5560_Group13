"""NumHG numeral accuracy for B0-B4, using the rule in NumHG's numhg_eval.py (cal_num_acc).

A headline is correct when the gold number appears among the numbers in it AND it is the
only number (Huang et al., 2023). Copy = the number appears in the article; Reasoning = it
must be calculated. An abstention (empty headline) counts as wrong in "all requests" and is
left out of "returned only".

  python src/numhg_numeral_acc.py --eval $shared/data/eval/numhg_eval.jsonl \
      --system B0=$shared/outputs/headlines/numhg_b0.jsonl ... \
      --out results/numhg_numeral_accuracy.md [--export-dir $shared/human_eval/numhg_official]

--export-dir also writes the plain-text files that the official numhg_eval.py expects
(one line per request, same order), so you can cross-check one system with it.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

from common import read_jsonl

PATTERN = re.compile(r'\d{1,3}(?:,\d{3})+|\d+[\/\.]{0,1}\d+|\d+')   # copied from numhg_eval.py
GT_COLS = ["cloze_gt", "number_gt", "num_gt"]
TYPE_COLS = ["need_reasoning", "number_type", "num_type"]


def pick(row: dict, names: list[str], given: str | None):
    for name in ([given] if given else names):
        if name in row and row[name] not in (None, ""):
            return row[name]
    raise SystemExit(f"None of {names} found in eval row; pass the column name. Columns: {sorted(row)}")


def gold_number(value) -> str:
    text = str(value).strip()
    return text[:-2] if text.endswith(".0") else text   # pandas may have stored 94 as 94.0


def selected_headline(row: dict) -> str:
    if row.get("selection", {}).get("status") == "no_eligible_candidate":
        return ""
    return (row.get("headline") or "").strip()


def correct(headline: str, gold: str) -> bool:
    found = PATTERN.findall(headline)
    return gold in found and len(found) == 1


def pct(k, n):
    return f"{100 * k / n:.1f}%" if n else "-"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", required=True, help="numhg_eval.jsonl (has the gold number and type)")
    ap.add_argument("--system", action="append", required=True, help="name=path, repeatable")
    ap.add_argument("--gt-col"), ap.add_argument("--type-col")
    ap.add_argument("--out", help="Markdown table to write (numbers only, safe for GitHub)")
    ap.add_argument("--export-dir", help="also write numhg_eval.py text files here (contains headlines: Drive only)")
    args = ap.parse_args()

    gold = {}
    for r in read_jsonl(args.eval):
        reasoning = str(pick(r, TYPE_COLS, args.type_col)).strip() in ("1", "1.0", "True", "true")
        gold[r["id"]] = (gold_number(pick(r, GT_COLS, args.gt_col)), reasoning, r.get("title") or "")

    lines = ["# NumHG numeral accuracy", "",
             "Rule from NumHG `numhg_eval.py`: the gold number is the only number in the headline.", "",
             "| System | All requests | Copy | Reasoning | Returned only | Abstained |",
             "|---|---:|---:|---:|---:|---:|"]
    for spec in args.system:
        name, path = spec.split("=", 1)
        rows = read_jsonl(path)
        missing = [r["id"] for r in rows if r["id"] not in gold]
        if missing:
            raise SystemExit(f"{name}: {len(missing)} ids not in --eval (first: {missing[0]})")
        res = []
        for r in rows:
            g, reasoning, _ = gold[r["id"]]
            h = selected_headline(r)
            res.append((bool(h), reasoning, bool(h) and correct(h, g)))
        n = len(res)
        ok = sum(c for _, _, c in res)
        copy = [c for _, rsn, c in res if not rsn]
        calc = [c for _, rsn, c in res if rsn]
        returned = [c for ret, _, c in res if ret]
        lines.append(f"| {name} | {ok}/{n} ({pct(ok, n)}) | {pct(sum(copy), len(copy))} | "
                     f"{pct(sum(calc), len(calc))} | {pct(sum(returned), len(returned))} | {n - len(returned)} |")
        if args.export_dir:
            d = Path(args.export_dir) / name
            d.mkdir(parents=True, exist_ok=True)
            (d / "prediction.txt").write_text("".join(selected_headline(r).replace("\n", " ") + "\n" for r in rows))
            (d / "target.txt").write_text("".join(gold[r["id"]][2] + "\n" for r in rows))
            (d / "number_gt.txt").write_text("".join(gold[r["id"]][0] + "\n" for r in rows))
            (d / "number_type.txt").write_text("".join(("1" if gold[r["id"]][1] else "0") + "\n" for r in rows))
    report = "\n".join(lines) + "\n"
    print(report)
    if args.out:
        Path(args.out).write_text(report)
        print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
