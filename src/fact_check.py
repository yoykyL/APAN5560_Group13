"""Article-grounded checks for names, quantities, dates, and selected event conflicts."""
from __future__ import annotations

import argparse
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import date as calendar_date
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
ORDINAL_WORDS = dict(zip(
    "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth "
    "thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth "
    "twentieth thirtieth fortieth fiftieth sixtieth seventieth eightieth ninetieth".split(),
    (*range(1, 20), *range(20, 100, 10)), strict=True))
ORDINAL = re.compile(
    r"\b(?:(?P<digits>\d+)(?:st|nd|rd|th)|"
    rf"(?:(?P<tens>{TENS})[- ])?(?P<word>{'|'.join(ORDINAL_WORDS)}))\b", re.I)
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
MONTH = (r"Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
         r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?")
MONTHS = {name: i for i, name in enumerate(
    "jan feb mar apr may jun jul aug sep oct nov dec".split(), 1)}
WEEKDAYS = "monday tuesday wednesday thursday friday saturday sunday".split()
DATE_WORD = re.compile(rf"\b(?:{MONTH}|{'|'.join(WEEKDAYS)}|today|yesterday|tomorrow)\b", re.I)
YEAR = r"(?:1[6-9]|20|21)\d{2}"
DAY = r"\d{1,2}(?:st|nd|rd|th)?"
NAMED_DATE = re.compile(
    rf"\b(?:(?P<month>{MONTH})\.?\s+(?:(?P<day>{DAY})(?:,?\s+(?P<year>{YEAR}))?|"
    rf"(?P<month_year>{YEAR}))|(?P<leading_day>{DAY})\s+(?P<following_month>{MONTH})\.?"
    rf"(?:,?\s+(?P<following_year>{YEAR}))?)\b(?![,.]\d)", re.I)
NUMERIC_DATE = re.compile(
    rf"\b(?:(?P<iso_year>{YEAR})(?P<sep>[-/])(?P<iso_month>\d{{1,2}})(?P=sep)(?P<iso_day>\d{{1,2}})"
    rf"|(?P<us_month>\d{{1,2}})/(?P<us_day>\d{{1,2}})/(?P<us_year>{YEAR}))\b")
SUBJECT = {"nsubj", "nsubjpass", "csubj", "csubjpass"}
PROSPECTIVE = {"plan", "intend", "expect", "propose", "aim", "hope", "schedule"}
MODALS = {"will", "would", "may", "might", "could", "should"}
ACTION_VARIANTS = {"enrol": "enroll", "organise": "organize"}
PARADE_ACTORS = {"parade", "procession"}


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
    names = []
    for entity in doc.ents:
        if entity.label_ in NAME_LABELS:
            span = trim_name(entity)
            if len(span) and canonical(span.text):
                names.append((Name(span.text, entity.label_), span))
    surnames = {name.key.split()[-1] for name in persons if name.label == "PERSON"}
    for token in doc:
        if (token.pos_ == "PROPN" and canonical(token.text) in surnames
                and not any(span.start <= token.i < span.end for _, span in names)):
            names.append((Name(token.text, "PERSON"), doc[token.i:token.i + 1]))
    return sorted(names, key=lambda item: item[1].start)


def trim_name(span):
    for token in span:
        if token.pos_ == "VERB" and any(t.dep_ in SUBJECT and t.i < token.i for t in token.children):
            return span[:token.i - span.start]
    if len(span) > 1 and (span[-1].lower_ == "to" or (
        span[-1].pos_ == "AUX" and span[-1].dep_ in {"aux", "auxpass"} and span[-1].head.i >= span.end
    )):
        return span[:-1]
    return span


def temporal(doc):
    # Recognize complete calendar dates even when headline casing confuses NER.
    dates = [doc.char_span(*match.span(), alignment_mode="expand")
             for pattern in (NAMED_DATE, NUMERIC_DATE) for match in pattern.finditer(doc.text)
             if date_key(match[0])[0] == "calendar"]
    dates = [span for span in dates if span is not None]
    for entity in doc.ents:
        if entity.label_ == "TIME" or (entity.label_ == "DATE" and
                (DATE_WORD.search(entity.text) or re.fullmatch(YEAR, entity.text))):
            if not any(span.start < entity.end and entity.start < span.end for span in dates):
                dates.append(entity)
    return sorted(dates, key=lambda span: span.start)


def date_key(text):
    key = canonical(text)
    month = day = year = None
    if match := NAMED_DATE.fullmatch(text):
        month = MONTHS[(match["month"] or match["following_month"])[:3].lower()]
        raw_day = match["day"] or match["leading_day"]
        day = int(re.sub(r"\D", "", raw_day)) if raw_day else None
        raw_year = match["year"] or match["month_year"] or match["following_year"]
        year = int(raw_year) if raw_year else None
    elif match := NUMERIC_DATE.fullmatch(text):
        month = int(match["iso_month"] or match["us_month"])
        day = int(match["iso_day"] or match["us_day"])
        year = int(match["iso_year"] or match["us_year"])
    elif re.fullmatch(MONTH, key, re.I):
        month = MONTHS[key[:3]]
    elif re.fullmatch(YEAR, key):
        year = int(key)
    elif key in WEEKDAYS:
        return "weekday", key
    else:
        return "literal", key
    try:
        calendar_date(year or 2000, month if month is not None else 1, day if day is not None else 1)
    except ValueError:
        return "literal", key
    return "calendar", (year, month, day)


def date_comparison(wanted, found):
    kind, query = wanted
    other_kind, evidence = found
    if kind != other_kind:
        return INSUFFICIENT
    if kind != "calendar":
        return SUPPORTED if query == evidence else UNSUPPORTED if kind == "weekday" else INSUFFICIENT
    if any(a is not None and b is not None and a != b for a, b in zip(query, evidence)):
        return UNSUPPORTED
    return SUPPORTED if all(a is None or a == b for a, b in zip(query, evidence)) else INSUFFICIENT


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
    elif (any(t.dep_ in {"aux", "auxpass"} and (
            t.lemma_.casefold() in MODALS or t.lower_ == "to" and verb.dep_ == "ROOT"
          ) for t in verb.children)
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
    matches = [(match, "digits") for match in NUMBER.finditer(doc.text)]
    matches.extend((match, "words") for match in SPELLED.finditer(doc.text))
    matches.extend((match, "ordinal") for match in ORDINAL.finditer(doc.text))
    found = []
    occupied = []
    for match, kind in sorted(matches, key=lambda item: (item[0].start(), -item[0].end())):
        start, end = match.span()
        if any(lo < end and start < hi for lo, hi in excluded + occupied):
            continue
        existing = doc.char_span(start, end, alignment_mode="expand")
        if existing is None:
            continue
        surface = doc.text
        suffix = UNIT.match(surface, end) if kind != "ordinal" else None
        currency = match["currency"] if kind == "digits" else None
        if kind == "ordinal":
            unit = kind
        elif suffix:
            unit = UNITS[suffix[1].casefold()]
            end = suffix.end()
        else:
            unit = "count"
        if currency:
            prefix_unit = CURRENCIES.get(currency.strip().upper(), currency.strip().upper())
            unit = prefix_unit if unit in {"count", prefix_unit} else "ambiguous_currency"
        rate = RATE.match(surface, end) if kind != "ordinal" else None
        if rate:
            end = rate.end()
        if kind == "ordinal":
            value = Decimal(match["digits"] or (
                NUMBER_WORDS.get((match["tens"] or "").lower(), 0) + ORDINAL_WORDS[match["word"].lower()]))
        elif kind == "digits":
            scale = int(SCALES[match["scale"].lower()]) if match["scale"] else 1
            value = Decimal(match["digits"].replace(",", "").replace("−", "-")) * scale
        else:
            value = spelled_value(match["words"])
        measure = next((t.head.lemma_.casefold() for t in existing
                        if (t.dep_ == "nummod" or kind == "ordinal" and t.dep_ in {"amod", "compound"})
                        and t.head.pos_ in {"NOUN", "PROPN"}
                        and not existing.start <= t.head.i < existing.end), "")
        scope = scope_for(verb_scope(existing.root), names)
        qualifier = relation(match["qualifier"]) if kind != "ordinal" else "eq"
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
            and (query.unit not in {"count", "ordinal"} or not query.item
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


def values_conflict(first: Quantity, second: Quantity) -> bool:
    # Compare two intervals. Equality supplies both endpoints, and strict
    # bounds exclude the endpoint even when the other interval includes it.
    for lower, upper in ((first, second), (second, first)):
        if lower.relation in {"eq", "ge", "gt"} and upper.relation in {"eq", "le", "lt"}:
            if lower.value > upper.value or (
                lower.value == upper.value and (lower.relation == "gt" or upper.relation == "lt")
            ):
                return True
    return False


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

    def parse_headline(self, headline, nlp):
        words = [token for token in headline if token.is_alpha]
        if not words or sum(token.is_title for token in words) <= len(words) / 2:
            return headline
        protected = {i for _, start, end in self.name_matcher(headline) for i in range(start, end)}
        protected.update(i for span in temporal(headline) for i in range(span.start, span.end))
        pieces = []
        for token in headline:
            # Keep character offsets and preserve source entity spellings.
            text = token.lower_ if token.i not in protected and token.is_title and token.is_ascii else token.text
            pieces.append(text + token.whitespace_)
        return nlp("".join(pieces))

    def headline_names(self, headline, parsed=None):
        if parsed is None:
            parsed = headline
        names = []
        for name, original in names_in(headline, self.name_values):
            span = parsed.char_span(original.start_char, original.end_char)
            if span is not None:
                span = trim_name(span)
                if len(span) and not (
                    ORDINAL.fullmatch(span[0].text) and span[0].dep_ in {"amod", "nummod"}
                    and not any(token.pos_ == "PROPN" for token in span)
                ):
                    text = headline.text[span.start_char:span.end_char]
                    names.append((Name(text, name.label), span))
        matches = sorted(self.name_matcher(parsed), key=lambda match: (match[1] - match[2], match[1]))
        for label, start, end in matches:
            span = parsed[start:end]
            if (any(token.pos_ == "PROPN" for token in span)
                    and not any(known.start < end and start < known.end for _, known in names)):
                text = headline.text[span.start_char:span.end_char]
                names.append((Name(text, headline.vocab.strings[label]), span))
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
    if not contextual and quantity.unit == "ordinal" and quantity.scope.actor:
        actor = quantity.scope.actor
        # A named parade can be referred to as "the procession" in the same
        # article. Only resolve this when there is one named parade in the source.
        if (actor.key.split()[-1:] == ["parade"] and
            {name.key for name in source.name_values if name.key.split()[-1:] == ["parade"]
             and name.label != "COMMON"} == {actor.key}):
            contextual = [item for item in source.quantities
                          if item.scope.actor and item.scope.actor.label == "COMMON"
                          and item.scope.actor.key in PARADE_ACTORS
                          and same_scope(replace(quantity.scope, actor=None), item.scope, source.name_values)]
    compatible = [item for item in contextual if same_measure(quantity, item)]
    same_mode = [item for item in compatible if quantity.scope.mode == item.scope.mode]
    supported = [item for item in same_mode if value_supports(quantity, item)]
    if supported:
        status, reason, selected = SUPPORTED, "matching_quantity_in_context", supported
    elif compatible:
        conflict = bool(same_mode) and all(values_conflict(quantity, item) for item in same_mode)
        status = UNSUPPORTED if conflict else INSUFFICIENT
        reason = "quantity_value_conflict" if conflict else "quantity_or_qualifier_unverified"
        selected = same_mode or compatible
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


def date_role(span):
    preceding = span.doc[span.start - 1].lower_ if span.start else ""
    return preceding if preceding in {"by", "from", "to", "until", "before", "after", "since"} else ""


def date_predicate(span):
    predicate = verb_scope(span.root)
    if span.start:
        preceding = span.doc[span.start - 1]
        if preceding.pos_ == "ADP" and preceding.head.i < span.start:
            predicate = verb_scope(preceding)
    # "To kick off the evening on Nov. 17, Columbia lit the trees" puts
    # the date on the introductory phrase that dates the main action.
    if (predicate.dep_ == "advcl" and predicate.i < predicate.head.i
            and predicate.lemma_.casefold() == "kick"
            and any(t.dep_ == "prt" and t.lower_ == "off" for t in predicate.children)
            and any(t.dep_ == "dobj" and t.lemma_.casefold() in {"day", "evening", "night", "morning"}
                    for t in predicate.children)):
        predicate = predicate.head
    return predicate if not span.start <= predicate.i < span.end else None


def date_verdict(span, text, names, source, query):
    wanted = date_key(text)
    predicate = date_predicate(span)
    scope = scope_for(predicate, names) if predicate is not None else None
    focus = event_focus(predicate) if predicate is not None else set()
    contextual = []
    for item in source.dates:
        if date_role(span) != date_role(item):
            continue
        verb = date_predicate(item)
        event = scope_for(verb, source.names) if verb is not None else None
        if (scope is None or (event is not None and same_scope(scope, event, source.name_values)
                and scope.mode == event.mode and (not focus or bool(focus & event_focus(verb))))):
            contextual.append((date_comparison(wanted, date_key(item.text)), item))
    selected = [item for result, item in contextual if result == SUPPORTED]
    if selected:
        status, reason = SUPPORTED, "date_found"
    elif (scope is not None and contextual
          and all(result == UNSUPPORTED for result, _ in contextual)):
        status, reason = UNSUPPORTED, "date_value_conflict"
        selected = [item for _, item in contextual]
    else:
        status, reason = INSUFFICIENT, "date_unverified"
        selected = [item for _, item in contextual]
    return verdict("date", text, status, reason, source, query,
                   source.sentence_ids(item.root.i for item in selected))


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
        parsed = source.parse_headline(headline, self.nlp)
        names = source.headline_names(headline, parsed)
        dates = temporal(parsed)
        claims = []
        for name, _ in names:
            hits = source.name_evidence(name)
            claims.append(verdict("name", name.text, SUPPORTED if hits else INSUFFICIENT,
                                  "name_found" if hits else "name_unverified", source, query, hits))
        claims.extend(date_verdict(span, headline.text[span.start_char:span.end_char], names, source, query)
                      for span in dates)
        claims.extend(quantity_verdict(replace(number, text=headline.text[number.start:number.end]),
                                       source, query)
                      for number in quantities(parsed, names, dates))
        claims.extend(event_verdicts(parsed, names, source, query))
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
