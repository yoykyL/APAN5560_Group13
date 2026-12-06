"""Rank source sentences and preserve offsets into the supplied article."""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass


def terms(doc) -> set[str]:
    return {token.lemma_.casefold() for token in doc
            if (token.is_alpha and not token.is_stop) or token.like_num}


@dataclass(frozen=True)
class Evidence:
    text: str
    start: int
    end: int

    def as_dict(self) -> dict:
        return {"text": self.text, "start": self.start, "end": self.end}


class EvidenceIndex:
    """Index sentences in one spaCy document for repeated headline checks."""

    def __init__(self, article):
        self.sentences = tuple(span for span in article.sents if span.text.strip())
        self.token_sentences = {
            token.i: i for i, sentence in enumerate(self.sentences) for token in sentence
        }
        self.sentence_terms = tuple(terms(sentence) for sentence in self.sentences)
        frequency = Counter(word for sentence in self.sentence_terms for word in sentence)
        self.weights = {word: 1 + math.log((1 + len(self.sentences)) / (1 + count))
                        for word, count in frequency.items()}

    def rank(self, query: set[str], candidates=None, limit: int = 3) -> list[Evidence]:
        """Rank by IDF-weighted term overlap with a sentence-length penalty.

        Explicit candidates have already matched a claim. Keep them eligible
        even if the supporting wording shares no lexical terms with the query.
        """
        indices = range(len(self.sentences)) if candidates is None else set(candidates)
        scored = []
        for i in indices:
            words = self.sentence_terms[i]
            score = sum(self.weights[word] for word in sorted(query & words))
            if score or candidates is not None:
                scored.append((score / math.sqrt(max(1, len(words))), i))
        evidence = []
        for _, i in sorted(scored, key=lambda item: (-item[0], item[1]))[:limit]:
            sentence = self.sentences[i]
            text = sentence.text.strip()
            start = sentence.start_char + len(sentence.text) - len(sentence.text.lstrip())
            evidence.append(Evidence(text, start, start + len(text)))
        return evidence
