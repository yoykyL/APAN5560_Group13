"""Workstream 2: generate headlines for B0, B1, B2 and the commercial API.

Step 1 - make ONE request file per test set so every system gets the same targets:
  python src/generate.py make-requests --input data/processed/test_eval500.jsonl \
      --out outputs/requests_ccnews.jsonl

Step 2 - run each system on the same requests:
  python src/generate.py run --system b0 --model google/flan-t5-base \
      --requests outputs/requests_ccnews.jsonl --out outputs/ccnews_b0.jsonl
  python src/generate.py run --system finetuned --model runs/b1/final \
      --requests outputs/requests_ccnews.jsonl --out outputs/ccnews_b1.jsonl
  python src/generate.py run --system finetuned --model runs/b2/final \
      --requests outputs/requests_ccnews.jsonl --out outputs/ccnews_b2.jsonl
  python src/generate.py run --system api --model <api-model-name> \
      --requests outputs/requests_ccnews.jsonl --out outputs/ccnews_api.jsonl

Step 3 - quick length-compliance summary of any output file(s):
  python src/generate.py summarize outputs/ccnews_*.jsonl

--num-candidates N returns N headlines per request (needed later for B3/B4 reranking).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

from common import (SEED, build_input, build_prompt, char_count, meets_length, read_jsonl,
                    word_count, write_jsonl)

WORD_TARGETS = [6, 8, 10, 12]
CHAR_TARGETS = [50, 60, 70, 80]


def make_requests(args):
    rows = read_jsonl(args.input)
    rng = random.Random(SEED)
    reqs = []
    for r in rows:
        unit = "words" if rng.random() < 0.5 else "chars"
        target = rng.choice(WORD_TARGETS if unit == "words" else CHAR_TARGETS)
        reqs.append({"id": r["id"], "article": r["article"], "reference_title": r.get("title"),
                     "unit": unit, "target": target})
    write_jsonl(reqs, args.out)
    print(f"{len(reqs)} requests -> {args.out}")


def clean_headline(text: str) -> str:
    text = text.strip().split("\n")[0].strip()
    if text.lower().startswith("headline:"):
        text = text[9:].strip()
    return text.strip(' "“”*')


def run_local(args, reqs):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Generating on {device}")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model).to(device).eval()
    n = args.num_candidates
    outputs = []
    for i in range(0, len(reqs), args.batch_size):
        batch = reqs[i:i + args.batch_size]
        if args.system == "b0":
            texts = [build_prompt(r["article"], r["unit"], r["target"]) for r in batch]
        else:
            texts = [build_input(r["article"], r["unit"], r["target"]) for r in batch]
        enc = tok(texts, max_length=args.max_source_len, truncation=True, padding=True, return_tensors="pt").to(device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=32, num_beams=max(4, n),
                                 num_return_sequences=n, early_stopping=True)
        decoded = tok.batch_decode(gen, skip_special_tokens=True)
        for j, r in enumerate(batch):
            outputs.append([clean_headline(t) for t in decoded[j * n:(j + 1) * n]])
        print(f"{min(i + args.batch_size, len(reqs))}/{len(reqs)}", end="\r")
    return outputs


def run_api(args, reqs):
    from openai import OpenAI
    client = OpenAI(base_url=args.base_url) if args.base_url else OpenAI()  # reads OPENAI_API_KEY
    outputs = []
    for k, r in enumerate(reqs):
        cands = []
        for _ in range(args.num_candidates):
            for attempt in range(5):
                try:
                    resp = client.chat.completions.create(
                        model=args.model,
                        messages=[{"role": "user", "content": build_prompt(r["article"], r["unit"], r["target"])}])
                    cands.append(clean_headline(resp.choices[0].message.content or ""))
                    break
                except Exception as e:  # rate limits, timeouts
                    wait = 2 ** attempt
                    print(f"\nAPI error ({e.__class__.__name__}); retrying in {wait}s")
                    time.sleep(wait)
            else:
                cands.append("")
        outputs.append(cands)
        print(f"{k + 1}/{len(reqs)}", end="\r")
    return outputs


def run(args):
    reqs = read_jsonl(args.requests)
    if args.limit:
        reqs = reqs[:args.limit]
    outputs = run_api(args, reqs) if args.system == "api" else run_local(args, reqs)
    records = []
    for r, cands in zip(reqs, outputs):
        records.append({
            "id": r["id"], "system": args.label or args.system, "unit": r["unit"], "target": r["target"],
            "candidates": [{"headline": h, "words": word_count(h), "chars": char_count(h),
                            "meets_length": meets_length(h, r["unit"], r["target"])} for h in cands],
            "headline": cands[0] if cands else "",
            "reference_title": r.get("reference_title"),
        })
    write_jsonl(records, args.out)
    print(f"\nSaved {len(records)} -> {args.out}")
    summarize_files([args.out])


def summarize_files(paths):
    print(f"{'file':40s} {'n':>5s} {'words ok':>9s} {'chars ok':>9s} {'all ok':>7s}")
    for p in paths:
        recs = read_jsonl(p)
        def rate(rs):
            return f"{100 * sum(x['candidates'][0]['meets_length'] for x in rs) / len(rs):.1f}%" if rs else "-"
        w = [x for x in recs if x["unit"] == "words"]
        c = [x for x in recs if x["unit"] == "chars"]
        print(f"{Path(p).name:40s} {len(recs):5d} {rate(w):>9s} {rate(c):>9s} {rate(recs):>7s}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("make-requests"); p.add_argument("--input", required=True); p.add_argument("--out", required=True)
    p = sub.add_parser("run")
    p.add_argument("--system", choices=["b0", "finetuned", "api"], required=True)
    p.add_argument("--model", required=True, help="HF model id, local checkpoint dir, or API model name")
    p.add_argument("--requests", required=True); p.add_argument("--out", required=True)
    p.add_argument("--label", help="name stored in the output, e.g. b1 or b2")
    p.add_argument("--num-candidates", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-source-len", type=int, default=512,
                   help="article tokens the model reads; use the same value as in training (e.g. 256)")
    p.add_argument("--limit", type=int, help="only the first N requests (for a quick test)")
    p.add_argument("--base-url", help="OpenAI-compatible endpoint for a non-OpenAI provider")
    p = sub.add_parser("summarize"); p.add_argument("files", nargs="+")
    args = ap.parse_args()
    if args.cmd == "make-requests":
        make_requests(args)
    elif args.cmd == "run":
        run(args)
    else:
        summarize_files(args.files)


if __name__ == "__main__":
    main()
