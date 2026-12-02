# Headline Generation & Fact-Check Assistant

APAN 5560 Group 13. An English headline assistant that writes headlines of a requested length for news and campus articles, then checks every name and number in each headline against the article.

This repository holds **code and small result files only**. All datasets, generated outputs, and trained models are stored separately in a shared Google Drive folder (see [Data and models](#data-and-models-google-drive)).

## Repository structure

```
APAN5560_Group13/
├── README.md
├── requirements.txt
├── .gitignore              keeps data, outputs, models, and secrets out of Git
├── src/
│   ├── common.py           shared length counting, length prefixes, prompts
│   ├── prepare_ccnews.py   clean, deduplicate, group, and split CC News
│   ├── prepare_eval_sets.py  NumHG, XSum, and campus evaluation sets
│   ├── collect_campus.py   build the campus sheet from saved article pages
│   ├── screening.py        fact screening of training data + manual review
│   ├── train.py            length-conditioned FLAN-T5 fine-tuning (B1, B2)
│   └── generate.py         run B0, B1, B2, and the commercial API
└── results/                small metric files (no article text)
```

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
└── models/
    ├── b1/            fine-tuned model (cleaned data) + training_record.json
    └── b2/            fine-tuned model (fact-screened data) + training_record.json
```
