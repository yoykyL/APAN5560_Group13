"""Article-grounded checks for names, quantities, dates, and selected event conflicts."""
from __future__ import annotations

import argparse
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, replace
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

from common import read_jsonl, write_jsonl
from evidence_retrieval import EvidenceIndex, terms
from screening import NAME_LABELS, SCALES, TITLES, WORD_NUMS

SUPPORTED = "supported"
UNSUPPORTED = "unsupported"
INSUFFICIENT = "insufficient_evidence"

NUMBER_WORDS = {word: int(value) for word, value in WORD_NUMS.items()
                if word not in {"half", "double", "triple", "twice", "dozen",
                                "first", "second", "third", "fourth", "fifth"}}
NUMBER_WORDS["zero"] = 0
SCALE_WORDS = {word: int(value) for word, value in SCALES.items() if len(word) > 3}
ONES = "|".join(word for word, value in NUMBER_WORDS.items() if 1 <= value <= 9)
TEENS = "|".join(word for word, value in NUMBER_WORDS.items() if value < 20)
TENS = "|".join(word for word, value in NUMBER_WORDS.items() if 20 <= value < 100)
BELOW_HUNDRED = rf"(?:(?:{TENS})(?:[- ](?:{ONES}))?|{TEENS})"
CHUNK = rf"(?:(?:{ONES})\s+hundred(?:\s+(?:and\s+)?{BELOW_HUNDRED})?|{BELOW_HUNDRED})"
SCALE = r"(?:thousand|million|billion|trillion)"
QUALIFIER = (r"at least|at most|more than|less than|no more than|no fewer than|up to|"
             r"over|under|about|around|roughly|approximately|nearly|almost")
NUMBER = re.compile(
    rf"(?<![\w.,])(?:(?P<qualifier>{QUALIFIER})\s+)?"
    r"(?P<currency>US\$|CA\$|C\$|A\$|\$|£|€|(?:USD|CAD|AUD|GBP|EUR)\s+)?\s*"
    r"(?P<digits>[+−-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|[+−-]?\.\d+)"
    r"(?:\s*(?P<scale>thousand|million|billion|trillion|mln|mn|bn|tn|[kmb])(?!\w))?"
    r"(?!\w|[.,]\d)",
    re.IGNORECASE,
)
SPELLED = re.compile(
    rf"\b(?:(?P<qualifier>{QUALIFIER})\s+)?"
    rf"(?P<words>{CHUNK}(?:\s+{SCALE}(?:\s+(?:and\s+)?{CHUNK})?)*)\b",
    re.IGNORECASE,
)
UNITS = {
    "%": "percent", "percent": "percent", "per cent": "percent",
    "percentage point": "percentage_point", "percentage points": "percentage_point",
    "percent point": "percentage_point", "percent points": "percentage_point",
    "dollar": "USD", "dollars": "USD", "usd": "USD", "us dollars": "USD",
    "cad": "CAD", "canadian dollars": "CAD", "aud": "AUD", "australian dollars": "AUD",
    "pound sterling": "GBP", "pounds sterling": "GBP", "gbp": "GBP",
    "euro": "EUR", "euros": "EUR", "eur": "EUR",
    "kg": "kg", "kilogram": "kg", "kilograms": "kg",
    "g": "g", "gram": "g", "grams": "g",
    "km": "km", "kilometer": "km", "kilometers": "km",
    "kilometre": "km", "kilometres": "km",
    "mile": "mi", "miles": "mi", "mi": "mi", "mph": "mph", "km/h": "km/h",
    "hour": "hour", "hours": "hour", "hr": "hour", "minute": "minute", "minutes": "minute",
    "second": "second", "seconds": "second", "day": "day", "days": "day",
    "week": "week", "weeks": "week", "month": "month", "months": "month",
    "year": "year", "years": "year",
}
UNIT = re.compile(r"\s*(" + "|".join(map(re.escape, sorted(UNITS, key=lambda s: (-len(s), s))))
                  + r")(?!\w)", re.IGNORECASE)
CURRENCIES = {"$": "USD", "US$": "USD", "CA$": "CAD", "C$": "CAD",
              "A$": "AUD", "£": "GBP", "€": "EUR"}
RATE = re.compile(r"\s+(?:(?:per|each)\s+([a-z]+)|(?:a|an)\s+"
                  r"(day|night|week|month|year|hour|mile|person))\b", re.I)
DATE_WORD = re.compile(
    r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?|"
    r"Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|today|yesterday|tomorrow)\b",
    re.I,
)
SUBJECT = {"nsubj", "nsubjpass", "csubj", "csubjpass"}
PROSPECTIVE = {"plan", "intend", "expect", "propose", "aim", "hope", "schedule"}
MODALS = {"will", "would", "may", "might", "could", "should"}
ACTION_VARIANTS = {"enrol": "enroll", "organise": "organize"}


def canonical(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).replace("’", "'").casefold()
    text = re.sub(TITLES, "", text)
    text = re.sub(r"'s\s*$", "", text)
    return " ".join(re.findall(r"[^\W_]+", text))


@dataclass(frozen=True)
class Name:
    text: str
    label: str

    @property
    def key(self) -> str:
        return canonical(self.text).removeprefix("the ")


@dataclass(frozen=True)
class Scope:
    action: str
    actor: Name | None
    mode: str
    arguments: tuple[Name, ...]


@dataclass(frozen=True)
class Quantity:
    text: str
    value: Decimal
    unit: str
    relation: str
    rate: str
    item: str
    role: str
    scope: Scope
    token: int
    start: int
    end: int


def names_in(doc, persons=()) -> list[tuple[Name, object]]:
    names = [(Name(span.text, span.label_), span) for span in doc.ents
             if span.label_ in NAME_LABELS and canonical(span.text)]
    surnames = {name.key.split()[-1] for name in persons if name.label == "PERSON"}
    for token in doc:
        if (token.pos_ == "PROPN" and canonical(token.text) in surnames
                and not any(span.start <= token.i < span.end for _, span in names)):
            names.append((Name(token.text, "PERSON"), doc[token.i:token.i + 1]))
    return sorted(names, key=lambda item: item[1].start)


def temporal(doc):
    return [span for span in doc.ents if span.label_ == "TIME" or
            (span.label_ == "DATE" and
             (DATE_WORD.search(span.text)
              or re.fullmatch(r"(?:1[6-9]|20|21)\d\d|\d{1,4}[-/]\d{1,2}[-/]\d{1,4}", span.text)))]


def verb_scope(token):
    return next((t for t in (token, *token.ancestors)
                 if t.pos_ == "VERB" or t.dep_ == "ROOT"), token)


def containing_name(token, names):
    return next((name for name, span in names if span.start <= token.i < span.end), None)


def scope_for(verb, names) -> Scope:
    subject = next((token for token in verb.children if token.dep_ in SUBJECT), None)
    if subject is None and verb.dep_ in {"xcomp", "conj"}:
        subject = next((t for t in verb.head.children if t.dep_ in SUBJECT), None)
    actor = containing_name(subject, names) if subject is not None else None
    if actor is None and subject is not None and subject.pos_ in {"NOUN", "PROPN"}:
        heads = {token.i for token in subject.children if token.dep_ in {"compound", "poss"}}
        actor = next((name for name, span in names if span.root.i in heads),
                     Name(subject.lemma_, "COMMON"))
    if actor is None and verb.dep_ == "ROOT":
        # Telegraphic headlines sometimes parse a leading actor as a compound.
        actor = next((name for name, span in names
                      if span.end == verb.i and span.root.head == verb and span.root.dep_ == "compound"), None)
    if any(t.dep_ == "neg" for t in verb.children):
        mode = "negated"
    elif (any(t.dep_ in {"aux", "auxpass"} and t.lemma_.casefold() in MODALS for t in verb.children)
          or verb.lemma_.casefold() in PROSPECTIVE
          or (verb.dep_ == "xcomp" and verb.head.lemma_.casefold() in PROSPECTIVE)):
        mode = "prospective"
    else:
        mode = "asserted"
    arguments = tuple(name for name, span in names
                      if name != actor and verb_scope(span.root) == verb)
    action = verb.lemma_.casefold()
    return Scope(ACTION_VARIANTS.get(action, action), actor, mode, arguments)


def spelled_value(text: str) -> Decimal:
    total = chunk = 0
    for word in re.findall(r"[a-z]+", text.casefold()):
        if word in SCALE_WORDS:
            total += (chunk or 1) * SCALE_WORDS[word]
            chunk = 0
        elif word == "hundred":
            chunk = (chunk or 1) * 100
        elif word != "and":
            chunk += int(NUMBER_WORDS[word])
    return Decimal(total + chunk)


def relation(qualifier: str | None) -> str:
    if not qualifier:
        return "eq"
    return {
        "at least": "ge", "no fewer than": "ge", "more than": "gt", "over": "gt",
        "at most": "le", "no more than": "le", "up to": "le", "less than": "lt",
        "under": "lt", "nearly": "near_below", "almost": "near_below",
    }.get(qualifier.casefold(), "approx")


def quantities(doc, names, dates) -> list[Quantity]:
    excluded = [(span.start_char, span.end_char) for _, span in names]
    excluded.extend((span.start_char, span.end_char) for span in dates)
    matches = [(match, True) for match in NUMBER.finditer(doc.text)]
    matches.extend((match, False) for match in SPELLED.finditer(doc.text))
    found = []
    occupied = []
    for match, digits in sorted(matches, key=lambda item: (item[0].start(), -item[0].end())):
        start, end = match.span()
        if any(lo < end and start < hi for lo, hi in excluded + occupied):
            continue
        existing = doc.char_span(start, end, alignment_mode="expand")
        if existing is None:
            continue
        surface = doc.text
        suffix = UNIT.match(surface, end)
        currency = match.group("currency") if digits else None
        if suffix:
            unit = UNITS[suffix[1].casefold()]
            end = suffix.end()
        else:
            unit = "count"
        if currency:
            prefix_unit = CURRENCIES.get(currency.strip().upper(), currency.strip().upper())
            unit = prefix_unit if unit in {"count", prefix_unit} else "ambiguous_currency"
        rate = RATE.match(surface, end)
        if rate:
            end = rate.end()
        value = (Decimal(match["digits"].replace(",", "").replace("−", "-")) *
                 Decimal(int(SCALES[match["scale"].lower()]) if match["scale"] else 1)
                 if digits else spelled_value(match["words"]))
        measure = next((t.head.lemma_.casefold() for t in existing
                        if t.dep_ == "nummod" and t.head.pos_ in {"NOUN", "PROPN"}
                        and not existing.start <= t.head.i < existing.end), "")
        scope = scope_for(verb_scope(existing.root), names)
        qualifier = relation(match["qualifier"])
        prefix = surface[max(0, start - 24):start]
        role = re.search(r"\b(by|to|from)\s*$", prefix, re.I)
        basis = (rate[1] or rate[2]).casefold() if rate else ""
        text = surface[start:end]
        text_start = start + len(text) - len(text.lstrip())
        found.append(Quantity(text.strip(), value, unit, qualifier,
                              basis, measure, role[1].casefold() if role else "", scope, existing.root.i,
                              text_start, text_start + len(text.strip())))
        occupied.append((start, end))
    for i, ((lo, end), (start, _)) in enumerate(zip(occupied, occupied[1:])):
        gap = doc.text[end:start].strip().casefold()
        # A signed second number can consume the hyphen in a compact range.
        second = found[i + 1]
        compact_dash = not gap and second.text.startswith("-") and end == start
        between = re.search(r"\bbetween\s*$", doc.text[max(0, lo - 16):lo], re.I)
        if gap in {"–", "—", "-", "to"} or compact_dash or (gap == "and" and between):
            found[i] = replace(found[i], relation="range")
            found[i + 1] = replace(second, relation="range")
    return found


def matching_name(query: Name, candidate: Name) -> bool:
    if query.key == candidate.key:
        return True
    if query.label == candidate.label == "PERSON":
        words = query.key.split()
        return len(words) == 1 and candidate.key.split()[-1:] == words
    initials = "".join(word[0] for word in candidate.text.split()
                       if word[0].isupper() and word.casefold() not in {"the", "of", "and", "for"})
    return (query.label in {"ORG", "GPE"} and candidate.label in {"ORG", "GPE"}
            and query.text.isupper() and 2 <= len(query.text) <= 8 and query.text == initials)


def actor_matches(query: Name, candidate: Name | None, names: list[Name]) -> bool:
    if candidate is None:
        return False
    if len(query.key.split()) == 1:
        expansions = {n.key for n in names if len(n.key.split()) > 1 and matching_name(query, n)}
        if len(expansions) > 1 and (query.label == "PERSON" or candidate.key != query.key):
            return False
    return matching_name(query, candidate)


def same_scope(query: Scope, candidate: Scope, names: list[Name]) -> bool:
    return (query.action == candidate.action and
            (query.actor is None or actor_matches(query.actor, candidate.actor, names))
            and all(any(actor_matches(name, arg, names) for arg in candidate.arguments)
                    for name in query.arguments))


def count_item(item: str) -> str:
    return "person" if item in {"people", "person", "persons"} else item


def same_measure(query: Quantity, candidate: Quantity) -> bool:
    return (query.unit == candidate.unit != "ambiguous_currency" and query.rate == candidate.rate
            and query.role == candidate.role
            and (query.unit != "count" or not query.item
                 or count_item(query.item) == count_item(candidate.item)))


def value_supports(query: Quantity, candidate: Quantity) -> bool:
    a, b = query.value, candidate.value
    h, s = query.relation, candidate.relation
    if h == "range" or s == "range":
        return False
    if h in {"approx", "near_below"}:
        if s not in {"eq", "approx", "near_below"}:
            return False
        if s != "eq":
            return h == s and a == b
        return abs(a - b) <= abs(a) * Decimal("0.05") and (h == "approx" or b < a)
    if h == "eq":
        return s == "eq" and a == b
    if h in {"ge", "gt"}:
        return s in {"eq", "ge", "gt"} and (b > a or (b == a and (h == "ge" or s == "gt")))
    return s in {"eq", "le", "lt"} and (b < a or (b == a and (h == "le" or s == "lt")))


class Article:
    def __init__(self, doc):
        from spacy.matcher import PhraseMatcher

        self.index = EvidenceIndex(doc)
        self.names = names_in(doc)
        self.name_values = [name for name, _ in self.names]
        self.name_matcher = PhraseMatcher(doc.vocab, attr="LOWER")
        patterns = defaultdict(list)
        for name, span in self.names:
            patterns[name.label].append(span.as_doc())
        for label, spans in patterns.items():
            self.name_matcher.add(label, spans)
        self.dates = temporal(doc)
        self.quantities = quantities(doc, self.names, self.dates)
        self.events = [(scope_for(token, self.names), token)
                       for token in doc if token.pos_ == "VERB"]

    def sentence_ids(self, token_ids):
        return {self.index.token_sentences[i] for i in token_ids}

    def headline_names(self, headline):
        names = names_in(headline, self.name_values)
        matches = sorted(self.name_matcher(headline), key=lambda match: (match[1] - match[2], match[1]))
        for label, start, end in matches:
            span = headline[start:end]
            if (any(token.pos_ == "PROPN" for token in span)
                    and not any(known.start < end and start < known.end for _, known in names)):
                names.append((Name(span.text, headline.vocab.strings[label]), span))
        return sorted(names, key=lambda item: item[1].start)

    def name_evidence(self, name):
        hits = self.sentence_ids(span.root.i for candidate, span in self.names
                                 if actor_matches(name, candidate, self.name_values))
        if hits or (name.label == "PERSON" and len(name.key.split()) == 1):
            return hits
        # Recover exact spellings missed by the source-side NER model.
        if name.text.isupper() and name.text.isalpha():
            return {i for i, s in enumerate(self.index.sentences)
                    if any(token.text == name.text for token in s)}
        phrase = " " + name.key + " "
        return {i for i, s in enumerate(self.index.sentences)
                if phrase in " " + canonical(s.text) + " "}


def verdict(kind, text, status, reason, source, query, hits=None):
    return {
        "kind": kind, "text": text, "status": status, "reason": reason,
        "evidence": [item.as_dict() for item in source.index.rank(query, hits or None)],
    }


def quantity_verdict(quantity, source, query):
    contextual = [item for item in source.quantities
                  if same_scope(quantity.scope, item.scope, source.name_values)]
    compatible = [item for item in contextual if same_measure(quantity, item)]
    supported = [item for item in compatible
                 if quantity.scope.mode == item.scope.mode and value_supports(quantity, item)]
    if supported:
        status, reason, selected = SUPPORTED, "matching_quantity_in_context", supported
    elif compatible:
        exact_conflicts = all(item.relation == quantity.relation == "eq"
                              and item.value != quantity.value for item in compatible)
        status = UNSUPPORTED if exact_conflicts else INSUFFICIENT
        reason, selected = ("quantity_value_conflict" if exact_conflicts
                            else "quantity_or_qualifier_unverified"), compatible
    elif contextual:
        status, reason, selected = INSUFFICIENT, "quantity_unit_or_item_unverified", contextual
    else:
        status, reason, selected = INSUFFICIENT, "quantity_context_unverified", []
    return verdict("number", quantity.text, status, reason, source, query,
                   source.sentence_ids(item.token for item in selected))


def event_focus(verb):
    return {word.lemma_.casefold() for child in verb.children
            if child.dep_ not in SUBJECT and child.dep_ not in {"conj", "advcl", "relcl"}
            for word in child.subtree if word.pos_ in {"NOUN", "PROPN"}
            and word.ent_type_ not in {"DATE", "TIME"}}


def event_verdicts(headline, names, source, query):
    for token in headline:
        if token.pos_ != "VERB" and not (token.dep_ == "ROOT" and any(t.dep_ in SUBJECT for t in token.children)):
            continue
        scope = scope_for(token, names)
        focus = event_focus(token)
        candidates = [(event, match) for event, match in source.events
                      if same_scope(scope, event, source.name_values)
                      and (focus & event_focus(match) if focus else scope.actor is not None)]
        if candidates and all(event.mode != scope.mode for event, _ in candidates):
            yield verdict("event", token.text, UNSUPPORTED, "event_modality_or_negation_conflict",
                          source, query, source.sentence_ids(match.i for _, match in candidates))


class FactChecker:
    def __init__(self, spacy_model: str = "en_core_web_sm"):
        import spacy

        self.nlp = spacy.load(spacy_model)

    def prepare_article(self, article: str) -> Article:
        return Article(self.nlp(article))

    def check_prepared(self, source: Article, headlines, *, batch_size: int = 32) -> list[dict]:
        return [self._check(source, headline) for headline in self.nlp.pipe(headlines, batch_size=batch_size)]

    def check_candidates(self, article: str, headlines, *, batch_size: int = 32) -> list[dict]:
        return self.check_prepared(self.prepare_article(article), headlines, batch_size=batch_size)

    def _check(self, source, headline):
        query = terms(headline)
        names = source.headline_names(headline)
        dates = temporal(headline)
        claims = []
        for name, _ in names:
            hits = source.name_evidence(name)
            claims.append(verdict("name", name.text, SUPPORTED if hits else INSUFFICIENT,
                                  "name_found" if hits else "name_unverified", source, query, hits))
        for date in dates:
            key = canonical(date.text)
            predicate = verb_scope(date.root)
            scope = scope_for(predicate, names)
            hits = source.sentence_ids(item.root.i for item in source.dates
                                       if " " + key + " " in " " + canonical(item.text) + " "
                                       and (predicate == date.root or same_scope(
                                           scope, scope_for(verb_scope(item.root), source.names),
                                           source.name_values)))
            claims.append(verdict("date", date.text, SUPPORTED if hits else INSUFFICIENT,
                                  "date_found" if hits else "date_unverified", source, query, hits))
        claims.extend(quantity_verdict(number, source, query)
                      for number in quantities(headline, names, dates))
        claims.extend(event_verdicts(headline, names, source, query))
        unverified = [claim for claim in claims if claim["status"] != SUPPORTED]
        if any(claim["status"] == UNSUPPORTED for claim in claims):
            status = UNSUPPORTED
        elif not claims or unverified:
            status = INSUFFICIENT
        else:
            status = SUPPORTED
        return {"supported": status == SUPPORTED, "status": status,
                "unsupported": [f"{claim['kind']}:{claim['text']}" for claim in unverified],
                "claims": claims, "evidence": [item.as_dict() for item in source.index.rank(query)]}


@lru_cache(maxsize=1)
def default_checker() -> FactChecker:
    return FactChecker()


def check(article: str, headline: str) -> dict:
    """Compatibility entry point for compare_systems.py and screening.py."""
    return default_checker().check_candidates(article, [headline])[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", required=True)
    parser.add_argument("--headlines", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    output = Path(args.out)
    if output.resolve() in {Path(args.requests).resolve(), Path(args.headlines).resolve()}:
        parser.error("--out must be separate from the input files")

    requests = read_jsonl(args.requests)
    by_id = {item["id"]: item for item in requests}
    headlines = read_jsonl(args.headlines)
    if len(by_id) != len(requests) or len({row["id"] for row in headlines}) != len(headlines):
        parser.error("request and headline IDs must be unique")
    for row in headlines:
        request = by_id.get(row["id"])
        if not request or (row["unit"], row["target"]) != (request["unit"], request["target"]):
            parser.error(f"missing request or mismatched length target for {row['id']!r}")

    def checked_rows():
        for row in headlines:
            candidates = row["candidates"]
            results = default_checker().check_candidates(
                by_id[row["id"]]["article"], [candidate["headline"] for candidate in candidates])
            yield {**row, "candidates": [
                {**candidate, "fact_check": result} for candidate, result in zip(candidates, results, strict=True)
            ]}

    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as temporary:
        staging = Path(temporary.name)
    try:
        write_jsonl(checked_rows(), staging)
        staging.replace(output)
    finally:
        staging.unlink(missing_ok=True)
    print(f"Checked {len(headlines)} requests -> {args.out}")


if __name__ == "__main__":
    main()
