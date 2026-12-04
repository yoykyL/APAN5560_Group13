"""Workstream 2: length-conditioned fine-tuning of FLAN-T5 (B1 and B2).

B1 (cleaned data):
  python src/train.py --train-file data/processed/train.jsonl \
      --val-file data/processed/validation.jsonl --output-dir runs/b1
B2 (fact-screened data, SAME settings, only the training file changes):
  python src/train.py --train-file data/screened/train_screened.jsonl \
      --val-file data/processed/validation.jsonl --output-dir runs/b2

Quick timing test before a long run:  add  --max-train-samples 2000 --max-steps 100
Resume after an interrupted run:       add  --resume

Each training example gets a length prefix computed from its REAL headline:
half the examples use <words=N>, half use <chars=N> (rounded up to the next 10),
so one model learns both units.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import torch
from datasets import Dataset
from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq,
                          EarlyStoppingCallback, Seq2SeqTrainer, Seq2SeqTrainingArguments)

from common import SEED, build_input, read_jsonl, set_seed, target_for


def add_prefixes(rows: list[dict], chars_fraction: float, seed: int) -> list[dict]:
    rng = random.Random(seed)
    out = []
    for r in rows:
        unit = "chars" if rng.random() < chars_fraction else "words"
        target = target_for(r["title"], unit)
        out.append({"source": build_input(r["article"], unit, target), "target": r["title"],
                    "unit": unit, "length_target": target})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-file", required=True)
    ap.add_argument("--val-file", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--model", default="google/flan-t5-base")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=1, help="raise if you lower --batch-size for memory")
    ap.add_argument("--max-source-len", type=int, default=512)
    ap.add_argument("--max-target-len", type=int, default=32)
    ap.add_argument("--chars-fraction", type=float, default=0.5)
    ap.add_argument("--max-train-samples", type=int)
    ap.add_argument("--max-val-samples", type=int, default=2000)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--eval-steps", type=int, default=1000)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    set_seed(args.seed)
    train_rows = read_jsonl(args.train_file)
    val_rows = read_jsonl(args.val_file)
    if args.max_train_samples:
        train_rows = random.Random(args.seed).sample(train_rows, min(args.max_train_samples, len(train_rows)))
    val_rows = random.Random(args.seed).sample(val_rows, min(args.max_val_samples, len(val_rows)))

    train_ds = Dataset.from_list(add_prefixes(train_rows, args.chars_fraction, args.seed))
    val_ds = Dataset.from_list(add_prefixes(val_rows, args.chars_fraction, args.seed + 1))
    print(f"train={len(train_ds)}  val={len(val_ds)}")
    print("Example input :", train_ds[0]["source"][:160], "...")
    print("Example target:", train_ds[0]["target"])

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model)

    def tokenize(batch):
        enc = tokenizer(batch["source"], max_length=args.max_source_len, truncation=True)
        enc["labels"] = tokenizer(text_target=batch["target"], max_length=args.max_target_len,
                                  truncation=True)["input_ids"]
        return enc

    cols = train_ds.column_names
    train_tok = train_ds.map(tokenize, batched=True, remove_columns=cols)
    val_tok = val_ds.map(tokenize, batched=True, remove_columns=cols)

    # T5 is unstable in fp16 (NaN losses). Use bf16 where the GPU supports it
    # (A100/L4/H100); otherwise fp32 (older GPUs such as the T4, and Apple Silicon).
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none (CPU)'}  bf16={use_bf16}")

    # 3% warmup, computed explicitly (works across transformers 4.x and 5.x)
    steps_per_epoch = math.ceil(len(train_tok) / (args.batch_size * args.grad_accum))
    total_steps = args.max_steps if args.max_steps > 0 else math.ceil(steps_per_epoch * args.epochs)
    print(f"steps/epoch={steps_per_epoch}  total steps={total_steps}")

    targs = Seq2SeqTrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="linear",
        warmup_steps=max(1, int(0.03 * total_steps)),
        weight_decay=0.01,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        gradient_accumulation_steps=args.grad_accum,
        bf16=use_bf16,
        fp16=False,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.eval_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=50,
        report_to="none",
        seed=args.seed,
        dataloader_num_workers=2,
    )
    trainer = Seq2SeqTrainer(
        model=model,
        args=targs,
        train_dataset=train_tok,
        eval_dataset=val_tok,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
        processing_class=tokenizer,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )
    trainer.train(resume_from_checkpoint=args.resume or None)

    final_dir = Path(args.output_dir) / "final"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    metrics = trainer.evaluate()
    record = {"args": vars(args), "final_eval": metrics, "train_size": len(train_ds),
              "log_history": trainer.state.log_history}
    (Path(args.output_dir) / "training_record.json").write_text(json.dumps(record, indent=2, default=str))
    print("Saved model to", final_dir)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
