# Headline Generation & Fact-Check Assistant

APAN 5560 Group 13. An English headline assistant for news and campus articles. Give it an article and a length (an exact word count or a character limit); it returns headlines that meet the length, with every name, number and date checked against the article and linked to the sentence that supports it. When no headline qualifies, it abstains and says why instead of guessing.

The system is a fine-tuned FLAN-T5-base model plus a rule-based fact checker, served by a FastAPI service in Docker with a small Gradio demo page.

This repository holds **code and small, numbers-only result files**. Datasets, generated headlines and trained models are in a shared Google Drive folder https://drive.google.com/drive/folders/1LHHrIHqp8TZJL4x3lyFKtIlbgx7Xz8a0?usp=sharing (see [Data and models](#data-and-models)).

## How it works

| System | What it adds |
| --- | --- |
| **B0** | Untuned FLAN-T5-base, prompted for a headline of the requested length |
| **B1** | FLAN-T5-base fully fine-tuned on 60,000 cleaned CC News pairs, each input prefixed with its length (`<words=8> headline: …` or `<chars=70> headline: …`) |
| **B2** | Same as B1, trained on fact-screened pairs |
| **B3** | B2 writes 5 candidates; each is checked for length and facts; the best qualifying one is returned, otherwise B3 abstains |
| **B4** | Retries B3's abstentions: up to two rounds of regeneration with B2 (10 beams, then a shorter prefix or 16 beams, with conflicting claims banned), each candidate checked again |

The API runs B4: a returned headline always meets the length and passes the checker.

## Results

Joint pass = the requested length is met and the checker supports every claim. An abstention counts as a failure. Updated checker; full tables in [`results/b0_b4_*.md`](results).

| Test set (requests) | B0 | B1 | B2 | B3 | B4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| CC News (500) | 13.2% | 26.8% | 26.4% | 54.0% | 79.4% |
| NumHG (1,000) | 8.8% | 22.0% | 22.6% | 47.3% | 71.0% |
| XSum (500) | 10.0% | 28.8% | 30.4% | 52.6% | 72.6% |
| Campus (68) | 8.8% | 30.9% | 33.8% | 55.9% | 80.9% |

Independent checks, because B3 and B4 are selected by the same checker that scores them:

- **Checker on corrupted headlines** ([`checker_corruptions.md`](results/checker_corruptions.md)): wrong names caught 100%, wrong numbers 87%, swapped relations 0%; 2 of 20 correct headlines flagged.
- **NumHG numeral accuracy** ([`numhg_numeral_accuracy.md`](results/numhg_numeral_accuracy.md)): B2 30.3%, B4 12.4%. The checker favours headlines without a number (51% of B2 headlines contain one, 28% of B4's).
- **Human review** of B0/B2/B4 on 20 articles ([`human_review.md`](results/human_review.md)): B4 has the best primary outcome (45%), but 7 of its 16 headlines still had errors the checker cannot see (wrong event, dropped condition, overgeneralization).

## Quick start: run the service

```sh
git clone https://github.com/yoykyL/APAN5560_Group13 && cd APAN5560_Group13
shared=../dataset/headline-shared            # your local copy of the Drive folder
docker build -t apan5560-headline-api:local .
model_dir="$(cd $shared/models/b2/final && pwd)"
docker run --rm --name apan5560-headline-api -p 127.0.0.1:8000:8000 \
  --mount "type=bind,source=$model_dir,target=/models/b2,readonly" \
  -e HEADLINE_MODEL_DIR=/models/b2 apan5560-headline-api:local
```

Wait until `curl http://127.0.0.1:8000/health` shows `"generation_ready": true`, then open `http://127.0.0.1:8000/docs`. Without `HEADLINE_MODEL_DIR` the service still runs `/check`, and `/generate` returns HTTP 503. If a container with that name already exists, remove it with `docker rm -f apan5560-headline-api`.

```sh
curl --json '{"article":"City College awarded 12 scholarships to graduating students last spring.","headline":"City College awards 15 scholarships"}' \
  http://127.0.0.1:8000/check          # unsupported: quantity_value_conflict

curl --json '{"article":"City College awarded 12 scholarships to graduating students last spring. The awards support students attending graduate school.","unit":"chars","target":60,"k":2}' \
  http://127.0.0.1:8000/generate
```

| Endpoint | Input | Output |
| --- | --- | --- |
| `POST /generate` | `article` (≤ 30,000 chars), `unit` (`words` or `chars`), `target` (1–32 words or 1–200 chars), `k` (1–5), `repair` (default true) | `status` (`complete`, `partial`, `no_eligible_candidate`), ranked headlines with length, claims and evidence offsets, `unmet_constraints`, the closest unqualified draft on abstention |
| `POST /check` | `article`, `headline`, optional `length` | Verdict, each claim with its reason and evidence, length |
| `GET /health` | | `generation_ready`, device |

The image runs on CPU; keep one worker when serving the local model. To run without Docker: `pip install -r requirements-api.txt`, `python -m spacy download en_core_web_sm`, then `HEADLINE_MODEL_DIR=$shared/models/b2/final python -m uvicorn api:app --app-dir src --host 127.0.0.1 --port 8000`.

### Demo page

With the API running, in a second terminal:

```sh
pip install -r requirements-demo.txt
python src/demo_app.py                    # opens http://127.0.0.1:7860
```

The **Generate** tab shows each headline with its length, a ✅/❌/⚠️ verdict per claim with the supporting sentence, and whether it came from B3 or a B4 round; an abstention shows the closest draft and what blocked it. The **Check a headline** tab checks any headline you type. Set `API_URL` if the API runs elsewhere.

## The fact checker

`fact_check.check(article, headline)` uses spaCy to extract names, numbers and quantities, and dates, then checks each against the article:

- **Names:** found in full or as an accepted variant (surname, title stripped, acronym). Title-case headlines are reparsed so a verb is not read as part of a name.
- **Numbers:** normalized for format, scale and unit (`3K` = 3,000, `$2.5M` = 2,500,000), compared in the same local context; ordinals (`33rd`) separately from counts; disjoint bounds flagged.
- **Dates:** compared in the context of the event they describe; abbreviated months, ISO and US slash dates.

Each claim is `supported`, `unsupported` (the article says something different) or `insufficient_evidence` (the article neither confirms nor contradicts it), with a reason code and evidence sentences as zero-based character offsets into the original article. A headline is supported only when all its claims are; one with no extracted claims gets `insufficient_evidence`. The checker does not judge who did what to whom.

## Reproduce the pipeline

Install everything with `pip install -r requirements.txt` and `python -m spacy download en_core_web_sm`. Run from the repository folder with `shared` set as above. Generation and training use CUDA or Apple MPS when available.

| Step | Script | Output |
| --- | --- | --- |
| 1. Clean and split CC News | `src/prepare_ccnews.py` | `data/processed/` splits, `results/prep_stats.json` |
| 2. Build evaluation sets | `src/prepare_eval_sets.py` (`numhg`, `xsum`, `campus`), `src/collect_campus.py --from-html-dir` | `data/eval/*.jsonl` |
| 3. Fact-screen training data and review it | `src/screening.py screen`, `review-sample`, `review-score` | `data/screened/`, `results/screening_stats.json`, `review_results.json` |
| 4. Fine-tune B1 and B2 | `src/train.py` | `models/b1/final`, `models/b2/final`, training records |
| 5. Requests and B0–B2 headlines | `src/generate.py make-requests`, `run --system b0\|finetuned` (`--num-candidates 5` for B2's candidates) | `outputs/requests_<set>.jsonl`, `outputs/headlines/` |
| 6. B3: check and rerank | `src/fact_check.py`, `src/rerank.py` | `outputs/fact_checked/`, `outputs/reranked/` |
| 7. B4: regenerate | `src/regenerate_b4.py` | `outputs/regenerated/` |
| 8. Compare B0–B4 | `src/compare_systems.py --joint --checker fact_check` | `results/b0_b4_<set>.md` |

Final B1/B2 settings: FLAN-T5-base, 60,000 pairs, 1 epoch, learning rate 1e-4, batch 4 × 4 gradient accumulation, input 256 tokens, seed 42 (Apple M2, about 3.6 s per step).

```sh
python src/train.py --train-file $shared/data/processed/train.jsonl \
  --val-file $shared/data/processed/validation.jsonl --output-dir runs/b1 \
  --epochs 1 --lr 1e-4 --batch-size 4 --grad-accum 4 --max-source-len 256 \
  --max-train-samples 60000 --max-val-samples 500 --eval-steps 500
```

For B2, use `--train-file $shared/data/screened/train_screened.jsonl` and `--output-dir runs/b2`. Generate with the same input length: `python src/generate.py run --system finetuned --model runs/b2/final --max-source-len 256 …`.

Steps 6–8 for one set:

```sh
s=campus
python src/fact_check.py --requests $shared/outputs/requests_$s.jsonl \
  --headlines $shared/outputs/${s}_b2_n5.jsonl --out $shared/outputs/fact_checked/${s}_b2_n5.jsonl
python src/rerank.py --requests $shared/outputs/requests_$s.jsonl \
  --headlines $shared/outputs/fact_checked/${s}_b2_n5.jsonl \
  --out $shared/outputs/reranked/${s}_b3.jsonl --report $shared/outputs/reranked/${s}_b3_metrics.json
python src/regenerate_b4.py --outputs $shared/outputs --model $shared/models/b2/final \
  --out-dir $shared/outputs/regenerated --sets $s --batch-size 4 --bfloat16
python src/compare_systems.py --joint --checker fact_check --requests $shared/outputs/requests_$s.jsonl \
  --system B0=$shared/outputs/headlines/${s}_b0.jsonl --system B1=$shared/outputs/headlines/${s}_b1.jsonl \
  --system B2=$shared/outputs/headlines/${s}_b2.jsonl --system B3=$shared/outputs/reranked/${s}_b3.jsonl \
  --system B4=$shared/outputs/regenerated/${s}_b4.jsonl --title "$s B0–B4" --out results/b0_b4_$s.md
```

In B3/B4 files, an abstention has an empty `headline` and `selection.status` = `no_eligible_candidate`. `src/repair.py` is an earlier rule-based B4 (quantity correction, length trimming, evidence rewrite); it recovered far fewer requests and is kept for reference.

### Evaluation scripts

| Script | Purpose |
| --- | --- |
| `numhg_numeral_acc.py` | NumHG numeral accuracy (the gold number is the only number), with Copy/Reasoning split; can export files for the official `numhg_eval.py` |
| `make_corruptions.py`, `score_corruptions.py` | Corrupt real headlines (wrong name, number, swapped relation), verify by hand (`human_ok`), score checker precision and recall |
| `make_review_sheet.py`, `score_review.py` | Blind human-review sheet across systems (`--systems B0 B2 B4 --simple` for the quick version) and its scoring |
| `agreement.py` | Cohen's kappa between two labelers |

### Tests

```sh
PYTHONPATH=src python -m unittest discover -s tests
```

## Data and models

Kept out of GitHub because the articles belong to their publishers (CC News sources, BBC/XSum, NumHG/Newser, Columbia News) and are used for course research only, and because the files are large (each model is about 1 GB). They are in the shared Google Drive folder **`headline-shared`** (ask a team member for access):

```
headline-shared/
├── data/
│   ├── processed/   CC News splits (train, validation, test, test_eval500)
│   ├── eval/        numhg_eval.jsonl, xsum_articles.jsonl, campus.jsonl
│   ├── campus/      campus_articles.csv and saved article pages
│   └── screened/    screened training data and review sheets
├── outputs/
│   ├── requests_<set>.jsonl, <set>_b2_n5.jsonl
│   ├── headlines/     B0, B1, B2
│   ├── fact_checked/  B2 candidates with checks
│   ├── reranked/      B3
│   └── regenerated/   B4
├── human_eval/      corrupted-headline sheet, human-review sheets and key
├── demo/            saved API test responses and README
└── models/
    ├── b1/final/    fine-tuned on cleaned data
    └── b2/final/    fine-tuned on fact-screened data (used by the API)
```

Download it next to this repository as `../dataset/headline-shared`, or point `shared` at wherever you keep it.

| Source | Use |
| --- | --- |
| [CC News title–article pairs](https://huggingface.co/datasets/sentence-transformers/ccnews) | Training (614,664 raw pairs; 60,000 used per model) and the 500-request test set |
| [NumHG](https://github.com/ArrowHuang/NumHG) | 1,000 number-focused test articles (fold-1 test split) |
| [XSum](https://huggingface.co/datasets/EdinburghNLP/xsum) | 500 BBC articles (summaries not used) |
| Columbia News | 68 campus articles, saved by hand from a browser |

## Repository structure

```
APAN5560_Group13/
├── Dockerfile              CPU API image
├── requirements.txt        full pipeline
├── requirements-api.txt    service only (used by the Docker image)
├── requirements-demo.txt   demo page
├── src/
│   ├── common.py           length counting, length prefixes, prompts
│   ├── prepare_ccnews.py   clean, deduplicate, group, split CC News
│   ├── prepare_eval_sets.py, collect_campus.py   evaluation sets
│   ├── screening.py        fact screening of training data and its review
│   ├── train.py            length-conditioned FLAN-T5 fine-tuning (B1, B2)
│   ├── generate.py         requests and B0–B2 headlines
│   ├── fact_check.py, evidence_retrieval.py   checker and evidence sentences
│   ├── rerank.py           B3
│   ├── regenerate_b4.py    B4 (model-based); repair.py = earlier rule-based B4
│   ├── compare_systems.py  B0–B4 comparison tables
│   ├── numhg_numeral_acc.py, make_corruptions.py, score_corruptions.py,
│   │   make_review_sheet.py, score_review.py, agreement.py   evaluation
│   ├── api.py              FastAPI service
│   └── demo_app.py         Gradio demo page
├── tests/                  checker, rerank, repair, B4 and API tests
└── results/                numbers-only results (no article text)
```

`results/` also keeps earlier files for the record: `test_*_comparison.txt` (B0–B2 before B3/B4), `b0_b4_numhg_checker_fix.md` (the first NumHG rerun after the checker fix), and the `b3_`/`b4_` summary JSON files from the earlier checker.

## Team

| Member | Work |
| --- | --- |
| Kunyue Liu | Data collection and cleaning, fact screening and review, B1/B2 fine-tuning, B0–B2 generation, Docker testing and checker bug reports, NumHG numeral accuracy, corrupted-headline test, human review, demo page |
| Jiayu Shi | Fact checker and evidence retrieval, B3 reranking, B4 regeneration and rule-based repair, original B0–B4 evaluation, checker fixes, FastAPI service and Docker image |
