"""Serve article-grounded checking and B2–B4 generation over HTTP."""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Request
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StringConstraints, model_validator

from common import char_count, meets_length, word_count
from fact_check import FactChecker
from regenerate_b4 import B2Decoder, run as regenerate
from rerank import ABSTAINED, Reranker

Unit = Literal["words", "chars"]
FactStatus = Literal["supported", "unsupported", "insufficient_evidence"]
Failure = Literal["empty_headline", "length", "fact_check"]


def nonblank(value: str) -> str:
    if not value.strip():
        raise ValueError("text must contain a non-whitespace character")
    return value


ArticleText = Annotated[str, StringConstraints(min_length=1, max_length=30_000), AfterValidator(nonblank)]
HeadlineText = Annotated[str, StringConstraints(min_length=1, max_length=500), AfterValidator(nonblank)]


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LengthConstraint(Input):
    unit: Unit
    target: int = Field(strict=True, ge=1, le=200, description="Exact word count (up to 32) or maximum characters.")

    @model_validator(mode="after")
    def validate_word_limit(self):
        if self.unit == "words" and self.target > 32:
            raise ValueError("word targets must be at most 32")
        return self


class CheckRequest(Input):
    article: ArticleText
    headline: HeadlineText
    length: LengthConstraint | None = None


class GenerateRequest(LengthConstraint):
    article: ArticleText
    k: int = Field(default=3, strict=True, ge=1, le=5)
    repair: bool = Field(default=True, strict=True)


class EvidenceSpan(BaseModel):
    text: str
    start: int
    end: int


class Claim(BaseModel):
    kind: str
    text: str
    status: FactStatus
    reason: str
    evidence: list[EvidenceSpan]


class FactResult(BaseModel):
    status: FactStatus
    supported: bool
    unsupported: list[str]
    claims: list[Claim]
    evidence: list[EvidenceSpan]


class CheckResponse(FactResult):
    headline: str
    words: int
    chars: int
    meets_length: bool | None


class Candidate(BaseModel):
    headline: str
    words: int
    chars: int
    meets_length: bool
    fact_check: FactResult
    blocked_by: list[Failure]
    source: Literal["b3", "b4"]
    regeneration_attempt: int | None = None


class RepairAttempt(BaseModel):
    attempt: int
    prefix_target: int
    beams: int
    banned_claims: list[str]
    generated: int
    novel: int
    length_compliant: int
    fact_supported: int


class GenerateResponse(BaseModel):
    status: Literal["complete", "partial", "no_eligible_candidate"]
    headline: str | None
    unit: Unit
    target: int
    requested: int
    candidates: list[Candidate]
    best_unqualified: Candidate | None
    unmet_constraints: list[Literal["candidate_count", "empty_headline", "length", "fact_check"]]
    repair_attempts: list[RepairAttempt]


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    generation_ready: bool
    device: str | None


def candidate_response(row: dict) -> Candidate:
    attempt = row.get("regeneration_attempt")
    return Candidate(**row, blocked_by=row["rerank"]["blocked_by"],
                     source="b4" if attempt is not None else "b3")


class HeadlineService:
    def __init__(self, model_dir: str | None):
        self.checker = FactChecker()
        self.decoder = None
        self.reranker = None
        self.lock = Lock()
        if model_dir:
            checkpoint = Path(model_dir).expanduser()
            if not (checkpoint / "model.safetensors").is_file():
                raise RuntimeError(f"HEADLINE_MODEL_DIR must point to the B2 final checkpoint: {checkpoint}")
            self.decoder = B2Decoder(checkpoint, batch_size=1)
            self.reranker = Reranker()

    def check(self, body: CheckRequest) -> CheckResponse:
        with self.lock:
            outcome, = self.checker.check_candidates(body.article, [body.headline])
        length = body.length
        length_ok = (meets_length(body.headline, length.unit, length.target) if length else None)
        return CheckResponse(**outcome, headline=body.headline, words=word_count(body.headline),
                             chars=char_count(body.headline), meets_length=length_ok)

    def generate(self, body: GenerateRequest) -> GenerateResponse:
        decoder, reranker = self.decoder, self.reranker
        if decoder is None or reranker is None:
            raise HTTPException(status_code=503, detail="Generation requires HEADLINE_MODEL_DIR.")
        request = {"id": "request", "article": body.article, "unit": body.unit, "target": body.target}
        attempts = []
        with self.lock:
            decoded = decoder.batches([(request, body.target)], 5, ())
            titles = list(dict.fromkeys(title for batch in decoded for _, options in batch
                                        for title in options if title.strip()))
            checks = self.checker.check_candidates(body.article, titles) if titles else []
            row = reranker.rerank(body.article, {
                "id": request["id"], "unit": body.unit, "target": body.target,
                "candidates": [{"headline": title, "fact_check": check}
                               for title, check in zip(titles, checks, strict=True)],
            })
            if body.repair and row["selection"]["status"] == ABSTAINED:
                (row,), _ = regenerate([request], [row], decoder, self.checker, reranker,
                                        retain_alternatives=True)
                attempts = row["regeneration"]["attempts"]

        ranked = row["candidates"]
        qualifying = [candidate_response(item) for item in ranked if not item["rerank"]["blocked_by"]][:body.k]
        if len(qualifying) == body.k:
            status, unmet = "complete", []
        elif qualifying:
            status, unmet = "partial", ["candidate_count"]
        else:
            failed = ranked[0]["rerank"]["blocked_by"] if ranked else ["empty_headline"]
            status, unmet = ABSTAINED, ["candidate_count", *failed]
        return GenerateResponse(status=status, headline=qualifying[0].headline if qualifying else None,
                                unit=body.unit, target=body.target, requested=body.k,
                                candidates=qualifying,
                                best_unqualified=candidate_response(ranked[0]) if ranked and not qualifying else None,
                                unmet_constraints=unmet, repair_attempts=attempts)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.headline_service = HeadlineService(os.environ.get("HEADLINE_MODEL_DIR"))
    yield


app = FastAPI(title="Headline Generation & Fact-Check API", version="1.0.0", lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    decoder = request.app.state.headline_service.decoder
    return HealthResponse(generation_ready=decoder is not None, device=decoder.device if decoder else None)


@app.post("/check", response_model=CheckResponse)
def check_endpoint(body: CheckRequest, request: Request) -> CheckResponse:
    return request.app.state.headline_service.check(body)


@app.post("/generate", response_model=GenerateResponse, responses={503: {"description": "B2 checkpoint not configured"}})
def generate_endpoint(body: GenerateRequest, request: Request) -> GenerateResponse:
    return request.app.state.headline_service.generate(body)
