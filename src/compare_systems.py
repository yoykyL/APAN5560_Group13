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

from common import char_count, meets_length, read_jsonl, word_count


def pct(k: int, n: int) -> str:
    return f"{100 * k / n:.1f}%" if n else "-"


def selected_candidate(row: dict) -> dict | None:
    if row.get("selection", {}).get("status") == "no_eligible_candidate" or not row["candidates"]:
        return None
    return row["candidates"][0]


def length_stats(rows: list[dict]) -> dict:
    words = [r for r in rows if r["unit"] == "words"]
    chars = [r for r in rows if r["unit"] == "chars"]
    chosen = [(r, candidate) for r in rows if (candidate := selected_candidate(r)) is not None]
    chosen_words = [(r["target"], c) for r, c in chosen if r["unit"] == "words"]
    chosen_chars = [(r["target"], c) for r, c in chosen if r["unit"] == "chars"]
    return {
        "n": len(rows), "n_words": len(words), "n_chars": len(chars),
        "words_exact": pct(sum(c["words"] == target for target, c in chosen_words), len(words)),
        "words_pm1": pct(sum(abs(c["words"] - target) <= 1 for target, c in chosen_words), len(words)),
        "chars_ok": pct(sum(c["chars"] <= target for target, c in chosen_chars), len(chars)),
        "all_ok": pct(sum(c["meets_length"] for _, c in chosen), len(rows)),
    }


def align_requests(rows, requests, system):
    if len(rows) != len(requests) or {r["id"] for r in rows} != requests.keys():
        raise SystemExit(f"{system}: expected one headline row per request")
    aligned = []
    for row in rows:
        request = requests[row["id"]]
        unit, target = request["unit"], request["target"]
        if (row["unit"], row["target"]) != (unit, target):
            raise SystemExit(f"{system}: length target differs for {row['id']!r}")
        selected = selected_candidate(row)
        if selected is None or not word_count(row["headline"]):
            aligned.append({**row, "selection": {"status": "no_eligible_candidate"}})
            continue
        title = row["headline"]
        if title != selected["headline"]:
            raise SystemExit(f"{system}: selected candidate differs from headline for {row['id']!r}")
        candidate = {**selected, "words": word_count(title), "chars": char_count(title),
                     "meets_length": meets_length(title, unit, target)}
        aligned.append({**row, "candidates": [candidate, *row["candidates"][1:]]})
    return aligned


def joint_table(title, request_file, data, articles, checker, checker_name):
    lines = [f"# {title}", "", f"Requests from `{request_file.name}`. Checker `{checker_name}`.",
             "Overall length and joint pass use all requests. Word and character rates use their respective "
             "request groups. Unverified rate uses returned headlines.", "",
             "| System | Returned | Words exact | Words ±1 | Chars within limit | Length pass | Unverified | Joint pass |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, rows in data.items():
        chosen = [row for row in rows if selected_candidate(row) is not None]
        checks = checker.check_many([(articles[row["id"]], row["headline"]) for row in chosen])
        unverified = sum(not check["supported"] for check in checks)
        joint = sum(check["supported"] and selected_candidate(row)["meets_length"]
                    for row, check in zip(chosen, checks, strict=True))
        stats = length_stats(rows)
        n, returned = len(rows), len(chosen)
        lines.append(f"| {name} | {returned}/{n} | {stats['words_exact']} | {stats['words_pm1']} | "
                     f"{stats['chars_ok']} | {stats['all_ok']} | {unverified}/{returned} ({pct(unverified, returned)}) | "
                     f"{joint}/{n} ({pct(joint, n)}) |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", required=True, help="request file the systems were run on (has the articles)")
    ap.add_argument("--system", action="append", required=True, help="name=path, repeatable")
    ap.add_argument("--runs", nargs="*", default=[], help="name=run_dir for validation-loss lines, e.g. b1=../runs/b1")
    ap.add_argument("--no-factcheck", action="store_true", help="skip the unsupported-name/number check")
    ap.add_argument("--checker", help="module with check(article, headline), e.g. fact_check; default: interim checker")
    ap.add_argument("--title", default="System comparison")
    ap.add_argument("--out", help="also save the report to this file")
    ap.add_argument("--joint", action="store_true", help="write a paired Markdown table with joint success")
    args = ap.parse_args()

    systems = [s.split("=", 1) for s in args.system]
    requests = read_jsonl(args.requests)
    articles = {r["id"]: r["article"] for r in requests}
    data = {name: read_jsonl(path) for name, path in systems}
    names = [n for n, _ in systems]

    if args.joint:
        if args.no_factcheck or not args.checker:
            ap.error("--joint requires an explicit --checker and factual checks")
        from screening import ModuleChecker

        request_path = Path(args.requests)
        by_id = {row["id"]: row for row in requests}
        if len(by_id) != len(requests) or len(data) != len(systems):
            ap.error("request IDs and system names must be unique")
        aligned = {name: align_requests(rows, by_id, name) for name, rows in data.items()}
        report = joint_table(args.title, request_path, aligned, articles,
                             ModuleChecker(args.checker), args.checker)
        print(report)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(report + "\n", encoding="utf-8")
        return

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

    selected_rows = {n: [r for r in data[n] if selected_candidate(r) is not None] for n in names}
    has_abstentions = any(len(selected_rows[n]) < len(data[n]) for n in names)
    if has_abstentions:
        lines.append("No selected headline")
        for n in names:
            missing_count = len(data[n]) - len(selected_rows[n])
            lines.append(f"  {n}: {missing_count}/{len(data[n])} ({pct(missing_count, len(data[n]))})")
        lines.append("")

    if not args.no_factcheck:
        if args.checker:
            from screening import ModuleChecker
            checker, which = ModuleChecker(args.checker), args.checker
        else:
            from screening import InterimChecker
            checker, which = InterimChecker(), "interim checker"
        label = "Headlines with unverified claims or insufficient evidence" if args.checker else "Unsupported name or number"
        if has_abstentions:
            label += " among selected headlines"
        lines.append(f"{label} ({which})")
        for n in names:
            missing = [r["id"] for r in data[n] if r["id"] not in articles]
            if missing:
                raise SystemExit(f"{n}: {len(missing)} ids not in the requests file; wrong --requests?")
            rows = selected_rows[n]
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
