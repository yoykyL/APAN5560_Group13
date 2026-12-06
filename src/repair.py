"""B4 bounded, article-grounded repair for requests where B3 abstained."""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass
from itertools import islice
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

from common import char_count, meets_length, read_jsonl, word_count, write_jsonl
from evidence_retrieval import Evidence, terms
from fact_check import (FactChecker, SUBJECT, canonical, quantities, same_measure, same_scope,
                        temporal)
from rerank import ABSTAINED, SELECTED, flags, readability_issues

MAX_ATTEMPTS = 2
DISCOURSE_PREFIX = re.compile(r"^(?:however|meanwhile|in addition|in fact),\s+", re.I)
QUOTED_TEXT = re.compile(r'"[^"]*"|“[^”]*”|(?<![\w])(?:\x27|‘).*?(?:\x27|’)(?![\w])')
PAGE_CHROME = re.compile(r"^(?:image carousel|media playback|advertisement|read more|subscribe here)\b", re.I)


@dataclass(frozen=True)
class Proposal:
    headline: str
    method: str
    seed_source_rank: int
    passage: Evidence | None = None

    def metadata(self) -> dict:
        return {"method": self.method, "seed_source_rank": self.seed_source_rank,
                "source_evidence": self.passage.as_dict() if self.passage else None}


def clean_surface(text: str) -> str:
    text = DISCOURSE_PREFIX.sub("", " ".join(text.split())).strip()
    # Keep final periods when they are part of an abbreviation or ellipsis.
    if re.search(r"\w{2,}\.$", text) and not re.search(r"\b(?:Inc|Corp|Ltd|Co|Jr|Sr|St)\.$", text):
        text = text[:-1]
    return text


def length_variants(span, unit: str, target: int):
    """Remove presentation punctuation and optional grammatical articles."""
    base = clean_surface(span.text)
    if word_count(base) and meets_length(base, unit, target):
        yield base
        return

    quotes = list(QUOTED_TEXT.finditer(span.text))
    removable = [
        token for token in span
        if token.lower_ in {"the", "a", "an"} and token.dep_ == "det" and not token.ent_type_
        and token.head.pos_ == "NOUN" and token.head.dep_ in {"nsubj", "nsubjpass", "dobj", "obj"}
        and not any(quote.start() <= token.idx - span.start_char < quote.end() for quote in quotes)
    ]
    # Bound the editor's search independently of the verification budget.
    for count in range(1, min(3, len(removable)) + 1):
        for tokens in combinations(removable[:6], count):
            text = span.text
            for token in reversed(tokens):
                start = token.idx - span.start_char
                text = text[:start] + text[start + len(token.text_with_ws):]
            text = clean_surface(text)
            if text and span.text[:1].isupper():
                text = text[0].upper() + text[1:]
            if word_count(text) and meets_length(text, unit, target):
                yield text


def article_sentence(span) -> bool:
    """Require a self-contained, attributed if applicable, source sentence."""
    root = span.root
    subjects = [token for token in root.children if token.dep_ in SUBJECT]
    return (root.pos_ in {"VERB", "AUX"} and bool(subjects)
            and all(token.pos_ != "PRON" and not any(
                child.pos_ == "PRON" or child.lower_ in {"this", "that", "these", "those"}
                for child in token.children if child.dep_ in {"det", "poss"}
            ) for token in subjects)
            and not QUOTED_TEXT.search(span.text)
            and not PAGE_CHROME.match(span.text.lstrip())
            and not span.text.rstrip().endswith("?")
            and not span.text.lstrip().startswith(("(", "[", "—", "-")))


def checked_passage(article: str, item: dict) -> Evidence:
    start, end, text = item["start"], item["end"], item["text"]
    if not (0 <= start < end <= len(article) and article[start:end] == text):
        raise ValueError("repair evidence offsets do not match the request article")
    return Evidence(text, start, end)


def source_passages(source, checked: dict):
    spans = [*checked["evidence"], *(item for claim in checked["claims"] for item in claim["evidence"])]
    article = source.index.sentences[0].doc if source.index.sentences else None
    if article is None:
        return
    seen = set()
    for item in spans:
        evidence = checked_passage(article.text, item)
        span = article.char_span(evidence.start, evidence.end, alignment_mode="contract")
        if span is not None and span.sent.start not in seen:
            seen.add(span.sent.start)
            yield span.sent


def passage_for(span) -> Evidence:
    return Evidence(span.text, span.start_char, span.end_char)


def quantity_correction(draft, source, checked: dict):
    unresolved = [claim for claim in checked["claims"] if claim["status"] != "supported"]
    if len(unresolved) != 1 or unresolved[0]["reason"] != "quantity_value_conflict":
        return None
    names = source.headline_names(draft)
    conflicts = [quantity for quantity in quantities(draft, names, temporal(draft))
                 if quantity.text == unresolved[0]["text"] and quantity.relation == "eq"
                 and quantity.scope.actor is not None]
    if len(conflicts) != 1:
        return None
    number = conflicts[0]
    if number.unit == "count" and not number.item:
        return None
    if any(quote.start() < number.end and number.start < quote.end()
           for quote in QUOTED_TEXT.finditer(draft.text)):
        return None
    replacements = [item for item in source.quantities
                    if same_scope(number.scope, item.scope, source.name_values)
                    and same_measure(number, item) and number.scope.mode == item.scope.mode]
    if (not replacements or any(item.relation != "eq" for item in replacements)
            or len({item.value for item in replacements}) != 1):
        return None
    replacement = replacements[0]
    if replacement.value == number.value:
        return None
    sentence_id = source.index.token_sentences[replacement.token]
    passage = passage_for(source.index.sentences[sentence_id])
    return draft.text[:number.start] + replacement.text + draft.text[number.end:], passage


def evidence_proposals(source, seeds, unit: str, target: int) -> list[Proposal]:
    ranked = []
    for seed, draft in seeds:
        draft_terms = terms(draft)
        protected_names = {" " + canonical(claim["text"]) + " "
                           for claim in seed["fact_check"]["claims"]
                           if claim["kind"] == "name" and claim["status"] == "supported"}
        rank = seed["rerank"]["source_rank"]
        for sentence in source_passages(source, seed["fact_check"]):
            if not article_sentence(sentence):
                continue
            overlap = len(draft_terms & terms(sentence))
            if overlap < 2 or overlap * 3 < len(draft_terms):
                continue
            for title in length_variants(sentence, unit, target):
                title_key = " " + canonical(title) + " "
                if not all(name in title_key for name in protected_names):
                    continue
                quality = (len(readability_issues(title)), -overlap / len(draft_terms), rank, sentence.start)
                ranked.append((quality, Proposal(title, "evidence_rewrite", rank, passage_for(sentence))))
    return [proposal for _, proposal in sorted(ranked, key=lambda item: item[0])]


class Repairer:
    def __init__(self, checker: FactChecker | None = None):
        self.checker = checker or FactChecker()

    def proposals(self, source, row):
        unit, target = row["unit"], row["target"]
        seeds = list(zip(row["candidates"], self.checker.nlp.pipe(
            candidate["headline"] for candidate in row["candidates"]), strict=True))
        local = []
        for seed, draft in seeds:
            rank = seed["rerank"]["source_rank"]
            correction = quantity_correction(draft, source, seed["fact_check"])
            if correction:
                text, passage = correction
                corrected = self.checker.nlp(text)
                local.extend(Proposal(title, "quantity_correction", rank, passage)
                             for title in length_variants(corrected[:], unit, target))
            if seed["fact_check"]["supported"]:
                local.extend(Proposal(title, "length_edit", rank)
                             for title in length_variants(draft[:], unit, target))

        seen = {candidate["headline"] for candidate in row["candidates"]}
        # Reserve the second slot for a source rewrite when a local edit is available.
        local = [proposal for proposal in local if proposal.headline not in seen]
        if local:
            first = local[0]
            yield first
            seen.add(first.headline)
        for proposal in evidence_proposals(source, seeds, unit, target) + local:
            if proposal.headline not in seen:
                yield proposal
                seen.add(proposal.headline)

    def repair(self, article: str, row: dict) -> dict:
        unit, target = row["unit"], row["target"]
        if unit not in {"chars", "words"} or type(target) is not int or target <= 0:
            raise ValueError("expected a positive word or character target")
        status = row["selection"]["status"]
        result = {**row, "system": "b4", "repair": {"status": "unchanged", "attempts": []}}
        if status == SELECTED:
            if (not row["candidates"] or row["candidates"][0]["headline"] != row["headline"]
                    or flags(row["candidates"][0], unit, target)):
                raise ValueError("B3 selected headline is missing or ineligible")
            for claim in row["candidates"][0]["fact_check"]["claims"]:
                for item in claim["evidence"]:
                    checked_passage(article, item)
            return result
        if (status != ABSTAINED or row["headline"]
                or any(not flags(candidate, unit, target) for candidate in row["candidates"])):
            raise ValueError("expected a B3 abstention with no eligible candidate")

        result["repair"]["status"] = "no_valid_repair"
        if not row["candidates"]:
            return result
        source = self.checker.prepare_article(article)
        for attempt, proposal in enumerate(islice(self.proposals(source, row), MAX_ATTEMPTS), start=1):
            checked, = self.checker.check_prepared(source, [proposal.headline])
            candidate = {"headline": proposal.headline, "fact_check": checked,
                         "words": word_count(proposal.headline), "chars": char_count(proposal.headline),
                         "meets_length": meets_length(proposal.headline, unit, target),
                         "repair": proposal.metadata()}
            blocked = flags(candidate, unit, target)
            if readability_issues(candidate["headline"]):
                blocked.append("readability")
            result["repair"]["attempts"].append({**candidate, "blocked_by": blocked})
            if not blocked:
                result.update(headline=proposal.headline, candidates=[candidate, *row["candidates"]],
                              selection={"status": SELECTED, "source_rank": None, "repair_attempt": attempt})
                result["repair"]["status"] = "repaired"
                break
        return result


def run(requests, rows, repairer: Repairer) -> tuple[list[dict], dict]:
    by_id = {item["id"]: item for item in requests}
    if len(by_id) != len(requests) or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("request and B3 IDs must be unique")
    counts = Counter()
    methods = Counter()
    repaired = []
    for row in rows:
        request = by_id.get(row["id"])
        if request is None or (request["unit"], request["target"]) != (row["unit"], row["target"]):
            raise ValueError(f"missing request or mismatched length target for {row['id']!r}")
        try:
            result = repairer.repair(request["article"], row)
        except (KeyError, ValueError) as error:
            raise ValueError(f"invalid B3 input for {row['id']!r}: {error}") from error
        repaired.append(result)
        status = result["repair"]["status"]
        counts[status] += 1
        counts["attempts"] += len(result["repair"]["attempts"])
        if status == "repaired":
            methods[result["candidates"][0]["repair"]["method"]] += 1
    return repaired, {
        "requests": len(rows), "b3_passes_both": counts["unchanged"],
        "b3_abstained": counts["repaired"] + counts["no_valid_repair"],
        "b4_passes_both": counts["unchanged"] + counts["repaired"], "b4_abstained": counts["no_valid_repair"],
        "gained_passes": counts["repaired"], "repair_attempts": counts["attempts"],
        "successful_repairs_by_method": dict(methods),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", required=True, type=Path)
    parser.add_argument("--headlines", required=True, type=Path, help="ranked B3 JSONL")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    destinations = {path.resolve() for path in (args.out, args.report) if path is not None}
    if (destinations & {args.requests.resolve(), args.headlines.resolve()}
            or (args.report and len(destinations) != 2)):
        parser.error("input, output and report paths must be separate")
    try:
        rows, metrics = run(read_jsonl(args.requests), read_jsonl(args.headlines), Repairer())
    except ValueError as error:
        parser.error(str(error))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as staging:
        temporary = Path(staging) / "repaired.jsonl"
        write_jsonl(rows, temporary)
        temporary.replace(args.out)
    report = json.dumps(metrics, indent=2) + "\n"
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
