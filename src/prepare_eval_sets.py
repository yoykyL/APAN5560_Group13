"""Workstream 1: prepare the evaluation-only sources (NumHG, XSum, campus set).

None of these files is ever used for training.

  python src/prepare_eval_sets.py numhg  --numhg-dir NumHG/Dataset --out-dir data/eval
  python src/prepare_eval_sets.py xsum   --out-dir data/eval
  python src/prepare_eval_sets.py campus-template --out-dir data/campus
  python src/prepare_eval_sets.py campus --campus-csv data/campus/campus_articles.csv --out-dir data/eval
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from common import SEED, df_to_jsonl, normalize_whitespace, word_count

ARTICLE_COLS = ["news", "article", "body", "text", "content", "document", "news_body"]
HEADLINE_COLS = ["headline", "title", "summary", "target", "tgt"]


def _read_any(path: Path) -> pd.DataFrame:
    if path.suffix == ".csv":
        return pd.read_csv(path)
    if path.suffix == ".jsonl":
        return pd.read_json(path, lines=True)
    if path.suffix == ".json":
        try:
            return pd.read_json(path)
        except ValueError:
            return pd.read_json(path, lines=True)
    raise ValueError(f"unsupported file type: {path}")


def _pick(cols, candidates, override):
    if override:
        return override
    lower = {c.lower(): c for c in cols}
    for c in candidates:
        if c in lower:
            return lower[c]
    return None


# ---------------------------------------------------------------------------
# NumHG
# ---------------------------------------------------------------------------

def prepare_numhg(args):
    import hashlib
    root = Path(args.numhg_dir)
    files = sorted(p for p in root.rglob("*") if p.suffix in {".json", ".jsonl", ".csv"}
                   and ".git" not in p.parts)
    if not files:
        raise SystemExit(f"No .json/.jsonl/.csv files under {args.numhg_dir}")

    # NumHG ships 5-fold cross-validation splits (fold-1 ... fold-5): use one fold.
    fold_dirs = sorted({p.parent.name for p in files if re.fullmatch(r"fold-\d+", p.parent.name)})
    if fold_dirs:
        fold = f"fold-{args.fold}"
        if fold not in fold_dirs:
            raise SystemExit(f"--fold {args.fold} not found; available: {fold_dirs}")
        files = [p for p in files if p.parent.name == fold]
        print(f"Cross-validation folds found ({', '.join(fold_dirs)}); using {fold} only")

    # The same file can appear in several sub-folders. Keep one copy per file name.
    by_name: dict[str, list[Path]] = {}
    for f in files:
        by_name.setdefault(f.name, []).append(f)
    print("Found NumHG files:")
    chosen = []
    for name, paths in sorted(by_name.items()):
        hashes = {hashlib.md5(p.read_bytes()).hexdigest() for p in paths}
        for p in paths:
            print(f"  {p.relative_to(root)}")
        if len(paths) > 1:
            note = "identical copies" if len(hashes) == 1 else "copies DIFFER - check which one is right"
            print(f"    -> {len(paths)} copies of {name} ({note}); using {paths[0].relative_to(root)}")
        chosen.append(paths[0])

    frames = []
    for f in chosen:
        df = _read_any(f)
        print(f"  using {f.name}: {len(df)} rows, columns = {list(df.columns)}")
        df["source_file"] = f.name
        frames.append(df)

    # Reserve evaluation examples from the test split only (never train/val).
    test_like = [f for f in frames if "test" in f["source_file"].iloc[0].lower()]
    pool = pd.concat(test_like if test_like else frames, ignore_index=True)

    a_col = _pick(pool.columns, ARTICLE_COLS, args.article_col)
    h_col = _pick(pool.columns, HEADLINE_COLS, args.headline_col)
    if not a_col or not h_col:
        raise SystemExit("Could not guess the article/headline columns. Re-run with "
                         "--article-col and --headline-col using the column names printed above.")
    print(f"Using article column '{a_col}' and headline column '{h_col}'"
          f" from {'test/dev files' if test_like else 'all files (sampled)'}")

    out = pd.DataFrame({
        "id": [f"numhg{i:05d}" for i in range(len(pool))],
        "article": pool[a_col].map(normalize_whitespace),
        "title": pool[h_col].map(normalize_whitespace),
    })
    # Keep any numeral annotation columns for numhg_eval.py
    for extra in pool.columns:
        if extra not in (a_col, h_col, "source_file"):
            out[extra] = pool[extra].values
    out = out[(out["article"].str.len() > 0) & (out["title"].str.len() > 0)]
    before = len(out)
    out = out.drop_duplicates(subset=["article", "title"])
    if len(out) < before:
        print(f"Removed {before - len(out)} duplicate rows")
    pool_size = len(out)
    out = out.sample(n=min(args.n, len(out)), random_state=SEED)
    out["id"] = [f"numhg{i:05d}" for i in range(len(out))]

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    df_to_jsonl(out, Path(args.out_dir) / "numhg_eval.jsonl")
    print(f"Reserved {len(out)} of {pool_size} {'test' if test_like else ''} examples "
          f"-> numhg_eval.jsonl (fixed seed; never train on these)")


# ---------------------------------------------------------------------------
# XSum (articles only; summaries are NOT gold headlines or factuality labels)
# ---------------------------------------------------------------------------

def prepare_xsum(args):
    from datasets import load_dataset
    ds = load_dataset("EdinburghNLP/xsum", split="test").to_pandas()
    ds["article"] = ds["document"].map(normalize_whitespace)
    ds = ds[ds["article"].str.len() >= 300]
    sample = ds.sample(n=min(args.n, len(ds)), random_state=SEED)
    out = pd.DataFrame({"id": "xsum" + sample["id"].astype(str), "article": sample["article"].str.slice(0, 3000)})
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    df_to_jsonl(out, Path(args.out_dir) / "xsum_articles.jsonl")
    print(f"Saved {len(out)} XSum articles (no summaries) -> xsum_articles.jsonl")


# ---------------------------------------------------------------------------
# Campus set
# ---------------------------------------------------------------------------

CAMPUS_COLS = ["id", "publication", "url", "date_published", "title", "article", "notes"]


def campus_template(args):
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    path = Path(args.out_dir) / "campus_articles.csv"
    if path.exists():
        raise SystemExit(f"{path} already exists; not overwriting.")
    pd.DataFrame(columns=CAMPUS_COLS).to_csv(path, index=False)
    print(f"Created {path}. Fill one row per article (keep this file out of git).")


def prepare_campus(args):
    df = pd.read_csv(args.campus_csv)
    missing = [c for c in ("title", "article") if c not in df.columns]
    if missing:
        raise SystemExit(f"campus CSV missing columns: {missing}")
    df["title"] = df["title"].map(normalize_whitespace)
    df["article"] = df["article"].map(normalize_whitespace)
    problems = df[(df["article"].str.len() < 300) | (df["title"].map(word_count) < 3)]
    if len(problems):
        print(f"WARNING: {len(problems)} rows look too short; check rows {problems.index.tolist()[:20]}")
    if "id" not in df or df["id"].isna().any():
        df["id"] = [f"campus{i:03d}" for i in range(len(df))]
    dupes = df[df.duplicated("title", keep=False)]
    if len(dupes):
        print(f"WARNING: duplicate titles: {dupes['title'].tolist()}")
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    df_to_jsonl(df[[c for c in CAMPUS_COLS if c in df.columns]], Path(args.out_dir) / "campus.jsonl")
    print(f"Saved {len(df)} campus articles -> campus.jsonl (target: 50-100)")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("numhg"); p.add_argument("--numhg-dir", required=True)
    p.add_argument("--article-col"); p.add_argument("--headline-col")
    p.add_argument("--n", type=int, default=1000); p.add_argument("--out-dir", default="data/eval")
    p.add_argument("--fold", type=int, default=1, help="which cross-validation fold to use (NumHG has fold-1..fold-5)")
    p = sub.add_parser("xsum"); p.add_argument("--n", type=int, default=500); p.add_argument("--out-dir", default="data/eval")
    p = sub.add_parser("campus-template"); p.add_argument("--out-dir", default="data/campus")
    p = sub.add_parser("campus"); p.add_argument("--campus-csv", required=True); p.add_argument("--out-dir", default="data/eval")
    args = ap.parse_args()
    {"numhg": prepare_numhg, "xsum": prepare_xsum,
     "campus-template": campus_template, "campus": prepare_campus}[args.cmd](args)


if __name__ == "__main__":
    main()
