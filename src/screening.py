"""Workstream 2 (data side): fact screening of training pairs + manual review.

Commands
  screen         remove training pairs whose headline has unsupported names/numbers
  review-sample  draw a blind sample of removed + retained pairs for manual review
  review-score   compute filtering error rates from the filled-in review sheet

  python src/screening.py screen --input data/processed/train.jsonl --out-dir data/screened
  python src/screening.py review-sample --screen-dir data/screened --n 100
  python src/screening.py review-score  --screen-dir data/screened

The checker here is an INTERIM version so you are not blocked on Member B.
When B's fact_check.py exists, run with --checker fact_check (it must expose
`check(article: str, headline: str) -> dict` with keys "supported" (bool) and
"unsupported" (list[str])) and re-screen, so B2 uses the final checker.
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import re
from pathlib import Path

import pandas as pd

from common import SEED, read_jsonl, write_jsonl

# ---------------------------------------------------------------------------
# Interim checker: names and numbers
# ---------------------------------------------------------------------------
NAME_LABELS = {"PERSON", "ORG", "GPE", "LOC", "NORP", "FAC", "EVENT", "PRODUCT"}
TITLES = r"^(mr|mrs|ms|dr|prof|president|gov|sen|rep|gen|coach|dean|chancellor)\.?\s+"

WORD_NUMS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
    "eighty": 80, "ninety": 90, "hundred": 100, "dozen": 12, "half": 0.5,
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
    "double": 2, "triple": 3, "twice": 2,
}
SCALES = {"k": 1e3, "thousand": 1e3, "m": 1e6, "mn": 1e6, "million": 1e6, "mln": 1e6,
          "b": 1e9, "bn": 1e9, "billion": 1e9, "trillion": 1e12, "tn": 1e12}
APPROX_WORDS = r"(nearly|almost|about|around|roughly|approximately|more than|over|under|less than|close to|some|at least|up to)\s+$"

NUM_RE = re.compile(
    r"(?P<pre>\$|£|€)?(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"\s?(?P<scale>k|m|mn|mln|b|bn|tn|thousand|million|billion|trillion)?\b(?P<pct>\s?%|\s?percent)?",
    re.IGNORECASE)
WORD_NUM_RE = re.compile(r"\b(" + "|".join(WORD_NUMS) + r")\b(?:\s+(thousand|million|billion))?", re.IGNORECASE)


def extract_numbers(text: str) -> list[tuple[str, float, bool]]:
    """Return (surface form, value, is_approximate) for each numerical expression."""
    found = []
    for m in NUM_RE.finditer(text):
        raw = m.group("num").replace(",", "")
        try:
            val = float(raw)
        except ValueError:
            continue
        if m.group("scale"):
            val *= SCALES[m.group("scale").lower()]
        approx = bool(re.search(APPROX_WORDS, text[:m.start()], re.IGNORECASE))
        found.append((m.group(0).strip(), val, approx))
    for m in WORD_NUM_RE.finditer(text):
        val = float(WORD_NUMS[m.group(1).lower()])
        if m.group(2):
            val *= SCALES[m.group(2).lower()]
        approx = bool(re.search(APPROX_WORDS, text[:m.start()], re.IGNORECASE))
        found.append((m.group(0), val, approx))
    return found


def number_supported(value: float, approx: bool, article_values: list[float]) -> bool:
    for av in article_values:
        if av == value:
            return True
        if av and abs(av - value) / abs(av) <= (0.10 if approx else 0.01):
            return True
        # "3.5%" in article vs "0.035" style or percent-point forms are left to B's checker
    return False


def acronym(phrase: str) -> str:
    return "".join(w[0] for w in re.findall(r"[A-Za-z]+", phrase) if w[0].isupper())


class InterimChecker:
    def __init__(self, spacy_model: str = "en_core_web_sm"):
        import spacy
        self.nlp = spacy.load(spacy_model, disable=["lemmatizer"])

    def _name_supported(self, ent_text: str, label: str, article_lower: str, article_acronyms: set) -> bool:
        name = re.sub(TITLES, "", ent_text.strip(), flags=re.IGNORECASE)
        name = re.sub(r"'s$", "", name)
        if name.lower() in article_lower:
            return True
        tokens = name.split()
        if label == "PERSON" and tokens and re.search(r"\b" + re.escape(tokens[-1].lower()) + r"\b", article_lower):
            return True                      # surname only: "Smith" for "Jane Smith"
        if name.isupper() and 2 <= len(name) <= 6 and name in article_acronyms:
            return True                      # "MIT" for "Massachusetts Institute of Technology"
        if label == "NORP" and name.lower().rstrip("s")[:5] in article_lower:
            return True                      # "Chinese" vs "China" (rough)
        return False

    def check_many(self, pairs: list[tuple[str, str]], batch_size: int = 256) -> list[dict]:
        headlines = [h for _, h in pairs]
        results = []
        for (article, headline), doc in zip(pairs, self.nlp.pipe(headlines, batch_size=batch_size)):
            article_lower = article.lower()
            caps = re.findall(r"(?:[A-Z][a-z]+\s(?:of\s|the\s|for\s|and\s)*){1,6}[A-Z][a-z]+", article)
            article_acronyms = {acronym(c) for c in caps}
            article_values = [v for _, v, _ in extract_numbers(article)]
            unsupported = []
            for ent in doc.ents:
                if ent.label_ in NAME_LABELS and not self._name_supported(ent.text, ent.label_, article_lower, article_acronyms):
                    unsupported.append(f"name:{ent.text}")
            for surface, value, approx in extract_numbers(headline):
                if not number_supported(value, approx, article_values):
                    unsupported.append(f"number:{surface}")
            results.append({"supported": not unsupported, "unsupported": unsupported})
        return results


class ModuleChecker:
    """Wraps Member B's checker module (fact_check.check)."""
    def __init__(self, module_name: str):
        self.mod = importlib.import_module(module_name)

    def check_many(self, pairs, batch_size=None):
        out = []
        for article, headline in pairs:
            r = self.mod.check(article, headline)
            out.append({"supported": bool(r["supported"]), "unsupported": list(r.get("unsupported", []))})
        return out


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def cmd_screen(args):
    rows = read_jsonl(args.input)
    checker = ModuleChecker(args.checker) if args.checker else InterimChecker(args.spacy_model)
    results = checker.check_many([(r["article"], r["title"]) for r in rows])
    kept, removed = [], []
    for r, res in zip(rows, results):
        r = {**r, "unsupported": res["unsupported"]}
        (kept if res["supported"] else removed).append(r)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    write_jsonl([{k: v for k, v in r.items() if k != "unsupported"} for r in kept], out / "train_screened.jsonl")
    write_jsonl(kept, out / "retained_with_flags.jsonl")
    write_jsonl(removed, out / "removed.jsonl")
    kinds = pd.Series([u.split(":")[0] for r in removed for u in r["unsupported"]]).value_counts().to_dict()
    stats = {"input": len(rows), "retained": len(kept), "removed": len(removed),
             "removed_pct": round(100 * len(removed) / max(len(rows), 1), 2),
             "unsupported_items_by_type": kinds,
             "checker": args.checker or f"interim ({args.spacy_model})"}
    (out / "screening_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


def cmd_review_sample(args):
    d = Path(args.screen_dir)
    removed = pd.DataFrame(read_jsonl(d / "removed.jsonl"))
    retained = pd.DataFrame(read_jsonl(d / "retained_with_flags.jsonl"))
    rs = removed.sample(n=min(args.n, len(removed)), random_state=SEED).assign(decision="removed")
    ks = retained.sample(n=min(args.n, len(retained)), random_state=SEED).assign(decision="retained")
    both = pd.concat([rs, ks]).sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    both["review_id"] = [f"r{i:03d}" for i in range(len(both))]
    # Blind sheet: the reviewer does NOT see whether the pair was removed
    sheet = pd.DataFrame({
        "review_id": both["review_id"],
        "headline": both["title"],
        "article": both["article"].str.slice(0, 1500),
        "label": "",   # fill: supported / unsupported
        "unsupported_item": "",  # if unsupported: which name or number
        "notes": "",
    })
    sheet.to_csv(d / "review_sheet.csv", index=False)
    both[["review_id", "id", "decision", "unsupported"]].to_json(d / "review_key.jsonl", orient="records", lines=True)
    print(f"Wrote {len(sheet)} rows to {d/'review_sheet.csv'} (blind). Key kept in review_key.jsonl.")


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (round(centre - half, 3), round(centre + half, 3))


def cmd_review_score(args):
    d = Path(args.screen_dir)
    sheet = pd.read_csv(args.sheet or d / "review_sheet.csv")
    key = pd.read_json(d / "review_key.jsonl", lines=True)
    m = key.merge(sheet[["review_id", "label"]], on="review_id")
    m["label"] = m["label"].astype(str).str.strip().str.lower()
    m = m[m["label"].isin(["supported", "unsupported"])]
    rem, ret = m[m["decision"] == "removed"], m[m["decision"] == "retained"]
    fr = int((rem["label"] == "supported").sum())     # wrongly removed
    fk = int((ret["label"] == "unsupported").sum())   # wrongly kept
    report = {
        "labeled_removed": len(rem), "labeled_retained": len(ret),
        "wrongly_removed_rate": round(fr / max(len(rem), 1), 3), "wrongly_removed_95ci": wilson(fr, len(rem)),
        "wrongly_retained_rate": round(fk / max(len(ret), 1), 3), "wrongly_retained_95ci": wilson(fk, len(ret)),
    }
    (d / "review_results.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("screen")
    p.add_argument("--input", required=True); p.add_argument("--out-dir", default="data/screened")
    p.add_argument("--checker", help="module name of B's checker, e.g. fact_check")
    p.add_argument("--spacy-model", default="en_core_web_sm")
    p = sub.add_parser("review-sample"); p.add_argument("--screen-dir", default="data/screened"); p.add_argument("--n", type=int, default=100)
    p = sub.add_parser("review-score"); p.add_argument("--screen-dir", default="data/screened"); p.add_argument("--sheet")
    args = ap.parse_args()
    {"screen": cmd_screen, "review-sample": cmd_review_sample, "review-score": cmd_review_score}[args.cmd](args)


if __name__ == "__main__":
    main()
