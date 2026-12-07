"""Repair B3 abstentions with bounded, length-conditioned B2 decoding."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

from common import build_input, meets_length, read_jsonl, word_count, write_jsonl
from fact_check import default_checker
from generate import clean_headline
from rerank import ABSTAINED, SELECTED, Reranker, flags

SETS = ("campus", "ccnews", "xsum", "numhg")
MAX_SOURCE_LEN = 256


class B2Decoder:
    def __init__(self, path: Path, batch_size: int, *, bfloat16: bool = False):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.torch = torch
        self.batch_size = batch_size
        self.device = ("cuda" if torch.cuda.is_available()
                       else "mps" if torch.backends.mps.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        options = {"torch_dtype": torch.bfloat16} if bfloat16 else {}
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            path, local_files_only=True, **options
        ).to(self.device).eval()
        print(f"Decoding on {self.device}", flush=True)

    def batches(self, jobs, beams, banned):
        bad_ids = [self.tokenizer(text, add_special_tokens=False).input_ids for text in banned]
        special = set(self.tokenizer.all_special_ids)
        bad_ids = [ids for ids in bad_ids if ids and not special.intersection(ids)]
        jobs = iter(jobs)
        while batch := list(islice(jobs, self.batch_size)):
            prompts = [build_input(request["article"], request["unit"], prefix) for request, prefix in batch]
            encoded = self.tokenizer(prompts, max_length=MAX_SOURCE_LEN, truncation=True,
                                     padding=True, return_tensors="pt").to(self.device)
            with self.torch.inference_mode():
                generated = self.model.generate(**encoded, num_beams=beams, num_return_sequences=beams,
                                                max_new_tokens=32, early_stopping=True,
                                                bad_words_ids=bad_ids or None)
            decoded = self.tokenizer.batch_decode(generated, skip_special_tokens=True)
            yield zip((request["id"] for request, _ in batch),
                      ([clean_headline(t) for t in decoded[i:i + beams]]
                       for i in range(0, len(decoded), beams)), strict=True)


def conflicting_terms(row):
    """Ban exact claim text when the checker explicitly reports a conflict."""
    for candidate in row["candidates"]:
        terms = tuple(dict.fromkeys(
            claim["text"] for claim in candidate["fact_check"]["claims"]
            if claim["kind"] in {"name", "number", "date"} and claim["status"] == "unsupported"
            and claim["text"].strip()
        ))
        if terms:
            return terms[:2]
    return ()


def decoding_plan(request, row, attempt):
    target = request["target"]
    if attempt == 1:
        return target, 10, ()
    banned = conflicting_terms(row)
    if request["unit"] == "chars" and target > 10:
        return target - 10, 10, banned
    return target, 16, banned


def choose_titles(request, row, titles, seen, checker, reranker):
    novel = list(dict.fromkeys(title for title in titles if title.strip() and title not in seen))
    seen.update(novel)
    fitting = [title for title in novel if word_count(title) and
               meets_length(title, request["unit"], request["target"])]
    if not fitting:
        return [], {"novel": len(novel), "length_compliant": 0, "fact_supported": 0}
    checks = checker.check_candidates(request["article"], fitting)
    supported = [{"headline": title, "fact_check": check}
                 for title, check in zip(fitting, checks, strict=True) if check["supported"]]
    ranked = reranker.rerank(request["article"], {**row, "candidates": supported}) if supported else None
    candidates = ranked["candidates"] if ranked else []
    return candidates, {"novel": len(novel), "length_compliant": len(fitting), "fact_supported": len(supported)}


def run(requests, rows, decoder, checker, reranker, label="", *, retain_alternatives=False):
    by_id = {r["id"]: r for r in requests}
    b3 = {row["id"]: row for row in rows}
    if len(by_id) != len(requests) or len(b3) != len(rows) or b3.keys() != by_id.keys():
        raise ValueError("B3 and requests must have the same unique IDs")
    out = {}
    pending = set()
    recovered = Counter()
    for row in rows:
        key = row["id"]
        request = by_id[key]
        if (row["unit"], row["target"]) != (request["unit"], request["target"]):
            raise ValueError(f"B3 length constraint differs for {key!r}")
        status = row["selection"]["status"]
        if status == SELECTED:
            if not row["candidates"] or row["headline"] != row["candidates"][0]["headline"] or flags(
                row["candidates"][0], request["unit"], request["target"]
            ):
                raise ValueError(f"invalid B3 selection for {key!r}")
        elif status == ABSTAINED and not row["headline"]:
            pending.add(key)
        else:
            raise ValueError(f"invalid B3 status for {key!r}")
        out[key] = {**row, "system": "b4",
                    "regeneration": {"status": "unchanged" if status == SELECTED else "no_valid_repair",
                                     "attempts": []}}

    original_abstained = len(pending)
    seen = {key: {c["headline"] for c in b3[key]["candidates"]} for key in pending}
    for attempt in (1, 2):
        groups = defaultdict(list)
        for key in by_id:
            if key in pending:
                prefix, beams, banned = decoding_plan(by_id[key], b3[key], attempt)
                groups[beams, banned].append((by_id[key], prefix))
        completed = 0
        attempt_count = len(pending)
        for (beams, banned), jobs in groups.items():
            prefixes = {request["id"]: prefix for request, prefix in jobs}
            for batch in decoder.batches(jobs, beams, banned):
                for key, titles in batch:
                    row = out[key]
                    candidates, counts = choose_titles(by_id[key], row, titles, seen[key], checker, reranker)
                    audit = {"attempt": attempt, "prefix_target": prefixes[key], "beams": beams,
                             "banned_claims": list(banned), "generated": len(titles), **counts}
                    row["regeneration"]["attempts"].append(audit)
                    if candidates:
                        recovered_candidates = candidates if retain_alternatives else candidates[:1]
                        for candidate in recovered_candidates:
                            candidate["regeneration_attempt"] = attempt
                        row.update(headline=recovered_candidates[0]["headline"],
                                   candidates=[*recovered_candidates, *b3[key]["candidates"]],
                                   selection={"status": SELECTED, "source_rank": None, "repair_attempt": attempt})
                        row["regeneration"]["status"] = "repaired"
                        pending.remove(key)
                        recovered[str(attempt)] += 1
                    completed += 1
                if label and (completed % (decoder.batch_size * 10) == 0 or completed == attempt_count):
                    print(f"{label} attempt {attempt}: {completed}/{attempt_count}, recovered {recovered[str(attempt)]}", flush=True)
        if completed != attempt_count:
            raise ValueError("decoder did not return exactly one result per request in this round")

    return list(out.values()), {
        "requests": len(rows), "b3_passes_both": len(rows) - original_abstained,
        "b3_abstained": original_abstained, "b4_passes_both": len(rows) - len(pending),
        "b4_abstained": len(pending), "gained_passes": original_abstained - len(pending),
        "recovered_by_attempt": {str(i): recovered[str(i)] for i in (1, 2)},
        "decoder_attempts": sum(len(row["regeneration"]["attempts"]) for row in out.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, required=True, help="directory containing requests and reranked B3")
    parser.add_argument("--model", type=Path, required=True, help="local B2 final checkpoint")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--sets", nargs="+", choices=SETS, default=SETS)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--bfloat16", action="store_true", help="load the model in bfloat16 for batch inference")
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    decoder = B2Decoder(args.model, args.batch_size, bfloat16=args.bfloat16)
    checker, reranker = default_checker(), Reranker()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name in args.sets:
        rows, metrics = run(read_jsonl(args.outputs / f"requests_{name}.jsonl"),
                            read_jsonl(args.outputs / "reranked" / f"{name}_b3.jsonl"),
                            decoder, checker, reranker, name)
        with TemporaryDirectory(dir=args.out_dir) as scratch:
            directory = Path(scratch)
            headlines, report = directory / f"{name}_b4.jsonl", directory / f"{name}_b4_metrics.json"
            write_jsonl(rows, headlines)
            report.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
            headlines.replace(args.out_dir / headlines.name)
            report.replace(args.out_dir / report.name)
        print(name, metrics, flush=True)


if __name__ == "__main__":
    main()
