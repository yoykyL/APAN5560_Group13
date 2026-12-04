"""Compare systems' generated headlines: length compliance + unsupported names/numbers.

Validation check (B0/B1/B2 on 200 validation requests):
  python compare_systems.py --requests ../outputs/requests_val.jsonl \
      --system b0=../outputs/val_b0_200.jsonl --system b1=../outputs/val_b1_200.jsonl \
      --system b2=../outputs/val_b2_200.jsonl \
      --runs b1=../runs/b1 b2=../runs/b2 \
      --title "Validation check: 200 CC News validation requests" \
      --out ../results/validation_comparison.txt

Step 8 test set (same idea): point --requests at e.g. ../outputs/requests_ccnews.jsonl
and the --system files at ccnews_b0.jsonl, ccnews_b1.jsonl, ...

The output holds numbers only (no headlines or article text), so it is safe for GitHub.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import read_jsonl


def pct(k: int, n: int) -> str:
    return f"{100 * k / n:.1f}%" if n else "-"


def length_stats(rows: list[dict]) -> dict:
    words = [r for r in rows if r["unit"] == "words"]
    chars = [r for r in rows if r["unit"] == "chars"]
    first = lambda r: r["candidates"][0]
    return {
        "n": len(rows), "n_words": len(words), "n_chars": len(chars),
        "words_exact": pct(sum(first(r)["words"] == r["target"] for r in words), len(words)),
        "words_pm1": pct(sum(abs(first(r)["words"] - r["target"]) <= 1 for r in words), len(words)),
        "chars_ok": pct(sum(first(r)["chars"] <= r["target"] for r in chars), len(chars)),
        "all_ok": pct(sum(first(r)["meets_length"] for r in rows), len(rows)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", required=True, help="request file the systems were run on (has the articles)")
    ap.add_argument("--system", action="append", required=True, help="name=path, repeatable")
    ap.add_argument("--runs", nargs="*", default=[], help="name=run_dir for validation-loss lines, e.g. b1=../runs/b1")
    ap.add_argument("--no-factcheck", action="store_true", help="skip the unsupported-name/number check")
    ap.add_argument("--checker", help="module with check(article, headline), e.g. fact_check; default: interim checker")
    ap.add_argument("--title", default="System comparison")
    ap.add_argument("--out", help="also save the report to this file")
    args = ap.parse_args()

    systems = [s.split("=", 1) for s in args.system]
    articles = {r["id"]: r["article"] for r in read_jsonl(args.requests)}
    data = {name: read_jsonl(path) for name, path in systems}
    names = [n for n, _ in systems]

    lines = [args.title, f"requests file: {Path(args.requests).name}", ""]

    if args.runs:
        lines.append("Final validation loss")
        for spec in args.runs:
            name, run_dir = spec.split("=", 1)
            rec = json.load(open(Path(run_dir) / "training_record.json"))
            a = rec["args"]
            lines.append(f"  {name}: {rec['final_eval']['eval_loss']:.4f}  "
                         f"(train {rec['train_size']:,} pairs, {a['epochs']} epoch(s), lr {a['lr']}, "
                         f"source len {a['max_source_len']})")
        lines.append("")

    stats = {n: length_stats(rows) for n, rows in data.items()}
    w = 10
    lines.append("Length compliance".ljust(26) + "".join(n.ljust(w) for n in names))
    for key, label in [("words_exact", "words exact"), ("words_pm1", "words within ±1"),
                       ("chars_ok", "chars at/under limit"), ("all_ok", "all (exact words)")]:
        lines.append(f"  {label}".ljust(26) + "".join(stats[n][key].ljust(w) for n in names))
    lines.append(f"  (n = {stats[names[0]]['n']}: {stats[names[0]]['n_words']} word targets, "
                 f"{stats[names[0]]['n_chars']} character targets)")
    lines.append("")

    if not args.no_factcheck:
        if args.checker:
            from screening import ModuleChecker
            checker, which = ModuleChecker(args.checker), args.checker
        else:
            from screening import InterimChecker
            checker, which = InterimChecker(), "interim checker"
        lines.append(f"Unsupported name or number ({which})")
        for n in names:
            rows = data[n]
            missing = [r["id"] for r in rows if r["id"] not in articles]
            if missing:
                raise SystemExit(f"{n}: {len(missing)} ids not in the requests file; wrong --requests?")
            res = checker.check_many([(articles[r["id"]], r["headline"]) for r in rows])
            bad = sum(not x["supported"] for x in res)
            lines.append(f"  {n}: {bad}/{len(rows)} ({pct(bad, len(rows))})")

    report = "\n".join(lines)
    print("\n" + report)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(report + "\n")
        print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
