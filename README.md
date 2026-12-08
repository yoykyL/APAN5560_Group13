# Headline Generation & Fact-Check Assistant

APAN 5560 Group 13. An English headline assistant that writes headlines of a requested length for news and campus articles, then checks every name and number in each headline against the article.

This repository holds **code and small result files only**. All datasets, generated outputs, and trained models are stored separately in a shared Google Drive folder https://drive.google.com/drive/folders/1LHHrIHqp8TZJL4x3lyFKtIlbgx7Xz8a0?usp=drive_link
(see [Data and models](#data-and-models-google-drive)).

## Repository structure

```
APAN5560_Group13/
├── README.md
├── requirements.txt
├── requirements-api.txt  inference-only service dependencies
├── Dockerfile            CPU API image
├── .gitignore              keeps data, outputs, models, and secrets out of Git
├── src/
│   ├── common.py           shared length counting, length prefixes, prompts
│   ├── prepare_ccnews.py   clean, deduplicate, group, and split CC News
│   ├── prepare_eval_sets.py  NumHG, XSum, and campus evaluation sets
│   ├── collect_campus.py   build the campus sheet from saved article pages
│   ├── screening.py        fact screening of training data + manual review
│   ├── fact_check.py       headline claim checks and a batch annotation command
│   ├── evidence_retrieval.py  rank article sentences with original offsets
│   ├── rerank.py           choose an eligible checked headline and report coverage
│   ├── repair.py           repair B3 abstentions and recheck each proposed edit
│   ├── regenerate_b4.py    regenerate abstentions with the local B2 checkpoint
│   ├── api.py              FastAPI routes and model lifecycle
│   ├── train.py            length-conditioned FLAN-T5 fine-tuning (B1, B2)
│   └── generate.py         run B0, B1, B2, and the commercial API
├── tests/                  fact-checking, reranking, and repair regression tests
└── results/                small metric files (no article text)
```

## Fact-checking and evidence retrieval

The checker uses the existing spaCy English model. It evaluates detected names, dates, quantities and selected conflicts involving negation or planned events. It reparses title-case headlines when capitalization can obscure a verb next to a name. Quantities are compared in their local predicate and participant context, with normalized units and qualifiers. Ordinals such as `33rd` are checked separately from counts. Disjoint numerical bounds are flagged as conflicts. The rules use USD for an unqualified dollar sign and compare values within the same currency or unit.

Calendar dates are compared in the context of the event they describe. The checker handles abbreviated month names, ISO dates and US-style slash dates with four-digit years. A source with a full date can support a headline that omits the year. A headline date that contradicts the date of the matching event is flagged as unsupported.

`check(article, headline)` returns the legacy `supported` and `unsupported` fields along with `status`, `claims`, and ranked source `evidence`. The statuses are `supported`, `unsupported`, and `insufficient_evidence`. Each claim carries a reason and evidence sentences. A supported claim links to matching evidence. Other claims link to conflicting or related context where available. Evidence offsets are zero-based Python string indices with an exclusive end and refer to the exact article passed in.

A supported headline has support for the claims extracted by this checker. Full semantic entailment, implicit facts, and unrecognized mentions require further evaluation. Headlines with zero extracted claims receive `insufficient_evidence`.

From the repository directory, annotate the saved B2 candidates for the campus set.

```sh
shared=../dataset/headline-shared
python src/fact_check.py \
  --requests "$shared/outputs/requests_campus.jsonl" \
  --headlines "$shared/outputs/campus_b2_n5.jsonl" \
  --out "$shared/outputs/fact_checked/campus_b2_n5.jsonl"
```

The output retains candidate order and adds a `fact_check` record to each candidate. Keep it with the private outputs because the evidence contains excerpts from source articles. For the existing system comparison, pass `--checker fact_check` to `src/compare_systems.py`. Its headline count includes insufficient evidence. Run the regression checks with `PYTHONPATH=src python -m unittest discover -s tests`.

## B3 reranking

B3 requires a nonempty headline, the requested length and a supported verdict from the checker. Among eligible candidates, it prefers fewer surface readability issues, then greater weighted headline-term coverage in the article, then coverage in supporting evidence. The original B2 rank breaks ties.

```sh
shared=../dataset/headline-shared
python src/rerank.py \
  --requests "$shared/outputs/requests_campus.jsonl" \
  --headlines "$shared/outputs/fact_checked/campus_b2_n5.jsonl" \
  --out "$shared/outputs/reranked/campus_b3.jsonl" \
  --report "$shared/outputs/reranked/campus_b3_metrics.json"
```

When B3 selects a headline, the top-level `headline` and first candidate identify it, and `selection.source_rank` records its original rank. When B3 abstains, `selection.status` is `no_eligible_candidate` and the headline is empty. Every candidate retains its check and evidence, plus its original rank and any blocking constraints for later repair.

The paired report compares the original first candidate against B3 over all supplied requests. Joint success uses the same checker for both systems. Human review can measure factual accuracy and headline quality.

## B4 repair

B4 carries forward B3 selections and repairs requests where B3 abstained. It tries a unique quantity correction in the same article context, a limited length edit to a supported draft, or a relevant complete sentence from retrieved evidence. Evidence rewrites retain supported names from the draft. Each request gets up to two new checks. The first edit that meets the length target, receives a supported verdict, and passes the surface readability checks becomes the selected headline.

```sh
shared=../dataset/headline-shared
python src/repair.py \
  --requests "$shared/outputs/requests_campus.jsonl" \
  --headlines "$shared/outputs/reranked/campus_b3.jsonl" \
  --out "$shared/outputs/repaired/campus_b4.jsonl" \
  --report "$shared/outputs/repaired/campus_b4_metrics.json"
```

The edited headline, its provenance, and its new check are recorded in `repair.attempts`. When B4 selects a repair, it places the repaired candidate first and keeps the original B3 candidates in order after it. Otherwise an abstention still has an empty headline. The paired report counts joint success across every request, recovery among B3 abstentions, and remaining abstentions. The program uses local deterministic edits and the existing checker. Human review can measure semantic accuracy and whether the edits read naturally as headlines.

### Model-based B4

Model-based B4 uses the B2 training prompt and a 256-token encoder limit. The first round decodes up to ten candidates at the original target. The second uses a shorter character prefix or sixteen beams at the original word target. It can ban up to two explicit conflicting name, quantity or date strings. Every new eligible headline passes the original length constraint and the same fact checker. B3 selections carry forward, and the batch writes each dataset separately.

```sh
shared=../dataset/headline-shared
python src/regenerate_b4.py --outputs "$shared/outputs" \
  --model "$shared/models/b2/final" --out-dir "$shared/outputs/regenerated"
```

Run the same evaluation over stored B0, B1, B2, B3 and regenerated B4 outputs.

```sh
set_name=campus
python src/compare_systems.py --joint --checker fact_check \
  --requests "$shared/outputs/requests_${set_name}.jsonl" \
  --system "B0=$shared/outputs/headlines/${set_name}_b0.jsonl" \
  --system "B1=$shared/outputs/headlines/${set_name}_b1.jsonl" \
  --system "B2=$shared/outputs/headlines/${set_name}_b2.jsonl" \
  --system "B3=$shared/outputs/reranked/${set_name}_b3.jsonl" \
  --system "B4=$shared/outputs/regenerated/${set_name}_b4.jsonl" \
  --title "Campus B0–B4 comparison" --out "results/b0_b4_${set_name}.md"
```

The [NumHG rerun](results/b0_b4_numhg_checker_fix.md) uses the updated checker on the same 1,000 requests. Join the per-request B3 and B4 JSONL files to `requests_numhg.jsonl` by `id` for numerical evaluation. An abstention has an empty `headline` and `selection.status` set to `no_eligible_candidate`.

## FastAPI and Docker

Use the repository directory for these commands. The service loads the spaCy checker at startup. Set `HEADLINE_MODEL_DIR` to the B2 `final/` directory to load generation once per worker. Keep one worker when serving the local model.

```sh
python -m pip install -r requirements-api.txt
python -m spacy download en_core_web_sm
HEADLINE_MODEL_DIR="../dataset/headline-shared/models/b2/final" \
  python -m uvicorn api:app --app-dir src --host 127.0.0.1 --port 8000
```

The Docker image runs CPU inference. Mount the model directory read-only.

```sh
docker build -t apan5560-headline-api:local .
model_dir="$(cd ../dataset/headline-shared/models/b2/final && pwd)"
docker run --rm --name apan5560-headline-api \
  -p 127.0.0.1:8000:8000 \
  --mount "type=bind,source=$model_dir,target=/models/b2,readonly" \
  -e HEADLINE_MODEL_DIR=/models/b2 apan5560-headline-api:local
```

Open `http://127.0.0.1:8000/docs` for the interactive API. `GET /health` reports `generation_ready` and the model device. Leave `HEADLINE_MODEL_DIR` unset to serve checking alone, in which case generation returns HTTP 503.

```sh
curl --json '{"article":"City College awarded 12 scholarships.","headline":"City College awards 12 scholarships","length":{"unit":"words","target":5}}' \
  http://127.0.0.1:8000/check

curl --json '{"article":"City College awarded 12 scholarships to graduating students last spring. The awards support students attending graduate school.","unit":"chars","target":60,"k":2}' \
  http://127.0.0.1:8000/generate
```

`POST /check` accepts an article and headline with an optional length constraint. `POST /generate` accepts an article, an exact word target or character limit, and `k` from 1 to 5. It checks and reranks five B2 candidates. When B3 abstains, it tries up to two B4 regeneration rounds unless `repair` is false. A partial response lists the returned qualifying candidates and any unmet constraints. An abstention returns a null headline and an explicitly separate unqualified preview when available. Each check uses offsets into the original request article.

Articles can contain up to 30,000 characters and check headlines up to 500 characters. Word targets are 1–32 and character limits are 1–200.

## Data and models (Google Drive)

Datasets, outputs, and models are **not** in this repository, for two reasons:

1. **Copyright:** the articles belong to their publishers (CC News sources, BBC/XSum, NumHG/Newser, Columbia News). We use them for course research only and do not redistribute them publicly.
2. **Size:** the processed data and each trained model are hundreds of MB to over 1 GB; GitHub rejects files over 100 MB.

They live in the shared Google Drive folder **`headline-shared`** (access: ask a team member). Layout:

```
headline-shared/
├── data/
│   ├── processed/     cleaned CC News splits: train.jsonl, train_full.jsonl,
│   │                  validation.jsonl, test.jsonl, test_eval500.jsonl, prep_stats.json
│   ├── eval/          numhg_eval.jsonl, xsum_articles.jsonl, campus.jsonl
│   ├── campus/        campus_articles.csv and saved article pages
│   └── screened/      train_screened.jsonl, removed.jsonl, review sheets
├── outputs/           request files and generated headlines per system
├── models/
|   ├── b1/            fine-tuned model (cleaned data) + training_record.json
|   └── b2/            fine-tuned model (fact-screened data) + training_record.json
├── demo/
|   ├── demo test/     demo test screenshots
|   └── requests/      request files for generating and checking functions
|   └── generating and checking results
```
