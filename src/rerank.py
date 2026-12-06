"""B3 selection over fact-checked B2 candidates."""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from common import char_count, meets_length, read_jsonl, word_count, write_jsonl
from evidence_retrieval import EvidenceIndex, terms

SELECTED = "selected"
ABSTAINED = "no_eligible_candidate"


def readability_issues(headline: str) -> list[str]:
    words = re.findall(r"\w+", headline.casefold())
    trigrams = list(zip(words, words[1:], words[2:]))
    issues = []
    if any(a == b for a, b in zip(words, words[1:])) or len(set(trigrams)) != len(trigrams):
        issues.append("repeated_words_or_phrase")
    if re.search(r"[\x00-\x1f\x7f]", headline):
        issues.append("control_character_or_line_break")
    if headline.rstrip().endswith((",", ":", ";", "/", "|")):
        issues.append("trailing_separator")
    return issues


def flags(candidate: dict, unit: str, target: int) -> list[str]:
    headline = candidate["headline"]
    check = candidate["fact_check"]
    if not isinstance(check["supported"], bool) or check["status"] not in {
        "supported", "unsupported", "insufficient_evidence",
    } or check["supported"] != (check["status"] == "supported"):
        raise ValueError("candidate has an inconsistent fact-check result")
    failures = []
    if not word_count(headline):
        failures.append("empty_headline")
    if not meets_length(headline, unit, target):
        failures.append("length")
    if not check["supported"]:
        failures.append("fact_check")
    return failures


def evidence_terms(article, check: dict) -> set[str]:
    offsets = {(item["start"], item["end"], item["text"])
               for claim in check["claims"] if claim["status"] == "supported"
               for item in claim["evidence"]}
    relevant = set()
    for start, end, text in offsets:
        if not (0 <= start < end <= len(article.text) and article.text[start:end] == text):
            raise ValueError("supporting evidence offsets do not match the request article")
        span = article.char_span(start, end, alignment_mode="contract")
        if span is not None:
            relevant.update(terms(span))
    return relevant


def candidate_order(candidate: dict) -> tuple:
    quality = candidate["rerank"]
    failures = quality["blocked_by"]
    return (len(failures), "fact_check" in failures,
            len(quality["readability_issues"]), -quality["article_term_coverage"],
            -quality["supporting_evidence_term_coverage"], quality["source_rank"])


class Reranker:
    def __init__(self, spacy_model: str = "en_core_web_sm"):
        import spacy

        self.nlp = spacy.load(spacy_model, disable=["ner"])

    def rerank(self, article: str, row: dict) -> dict:
        unit, target = row["unit"], row["target"]
        if unit not in {"words", "chars"} or type(target) is not int or target <= 0:
            raise ValueError("expected a positive word or character target")
        candidates = row["candidates"]
        article_doc = self.nlp(article)
        weights = EvidenceIndex(article_doc).weights

        ranked = []
        for i, (candidate, headline_doc) in enumerate(
            zip(candidates, self.nlp.pipe(c["headline"] for c in candidates), strict=True), start=1
        ):
            headline = candidate["headline"]
            blocked = flags(candidate, unit, target)
            headline_terms = sorted(terms(headline_doc))
            supporting_terms = evidence_terms(article_doc, candidate["fact_check"])
            total_weight = sum(weights.get(term, 1.0) for term in headline_terms) or 1.0
            article_coverage = sum(weights.get(term, 0.0) for term in headline_terms) / total_weight
            evidence_coverage = sum(weights[term] for term in headline_terms
                                    if term in supporting_terms) / total_weight
            ranked.append({**candidate, "words": word_count(headline), "chars": char_count(headline),
                           "meets_length": "length" not in blocked and "empty_headline" not in blocked,
                           "rerank": {"source_rank": i, "blocked_by": blocked,
                                      "readability_issues": readability_issues(headline),
                                      "article_term_coverage": round(article_coverage, 6),
                                      "supporting_evidence_term_coverage": round(evidence_coverage, 6)}})
        ranked.sort(key=candidate_order)
        selected = ranked[0] if ranked and not ranked[0]["rerank"]["blocked_by"] else None
        return {**row, "system": "b3", "candidates": ranked,
                "headline": selected["headline"] if selected else "",
                "selection": {"status": SELECTED if selected else ABSTAINED,
                              "source_rank": selected["rerank"]["source_rank"] if selected else None}}


def run(requests, rows, reranker: Reranker) -> tuple[list[dict], dict]:
    by_id = {request["id"]: request for request in requests}
    if len(by_id) != len(requests) or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("request and headline IDs must be unique")

    results = []
    counts = Counter()
    for row in rows:
        request = by_id.get(row["id"])
        if request is None or (request["unit"], request["target"]) != (row["unit"], row["target"]):
            raise ValueError(f"missing request or mismatched length target for {row['id']!r}")
        try:
            result = reranker.rerank(request["article"], row)
        except (KeyError, ValueError) as error:
            raise ValueError(f"invalid candidate data for {row['id']!r}: {error}") from error
        results.append(result)
        candidates = row["candidates"]
        if candidates:
            first = candidates[0]
            blocked = flags(first, row["unit"], row["target"])
            counts["b2_first_length_compliant"] += not ({"length", "empty_headline"} & set(blocked))
            counts["b2_first_fact_supported"] += first["fact_check"]["supported"]
            counts["b2_first_passes_both"] += not blocked
        selection = result["selection"]
        counts["b3_passes_both"] += selection["status"] == SELECTED
        counts["b3_abstained"] += selection["status"] == ABSTAINED

    metrics = dict.fromkeys(("b2_first_length_compliant", "b2_first_fact_supported", "b2_first_passes_both",
                             "b3_passes_both", "b3_abstained"), 0)
    metrics.update(counts)
    return results, {"requests": len(rows), **metrics,
                     "gained_passes": counts["b3_passes_both"] - counts["b2_first_passes_both"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", required=True, type=Path)
    parser.add_argument("--headlines", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    inputs = {args.requests.resolve(), args.headlines.resolve()}
    destinations = [args.out] + ([args.report] if args.report else [])
    paths = {path.resolve() for path in destinations}
    if paths & inputs or len(paths) != len(destinations):
        parser.error("input, output and report paths must be separate")

    try:
        ranked, metrics = run(read_jsonl(args.requests), read_jsonl(args.headlines), Reranker())
    except ValueError as error:
        parser.error(str(error))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as staging:
        temporary = Path(staging) / "ranked.jsonl"
        write_jsonl(ranked, temporary)
        temporary.replace(args.out)

    report = json.dumps(metrics, indent=2) + "\n"
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
