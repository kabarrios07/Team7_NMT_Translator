#!/usr/bin/env python
"""
Train the Bikol NMT LoRA model using the same configuration and preprocessing
as inflation_Barrios_Tianzon.ipynb.

Usage:
    python train.py --data "Barrios_Kenneth_Tianzon_Noemy_Topic_Inflation - Sheet1.csv.xlsx"

Recommended: run in Google Colab with a GPU (T4 or better).
"""

import argparse
import os
import random
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.model_selection import train_test_split
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

# Match the executed notebook's training configuration.
SEED = 42
MODEL_NAME = "facebook/nllb-200-distilled-600M"
MAX_SOURCE_LENGTH = 128
MAX_TARGET_LENGTH = 128
NUM_EPOCHS = 15
TRAIN_BATCH_SIZE = 4
EVAL_BATCH_SIZE = 4
LEARNING_RATE = 3e-4
LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05

REQUIRED_COLUMNS = ["English", "Bato", "Caramoran"]
LANG_CODE = {
    "English": "eng_Latn",
    "Bato": "bcl_Latn",
    "Caramoran": "bcl_Latn",
}
DIRECTIONS = [
    ("English", "Bato"),
    ("Bato", "English"),
    ("English", "Caramoran"),
    ("Caramoran", "English"),
    ("Bato", "Caramoran"),
    ("Caramoran", "Bato"),
]


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def clean_sentence(value):
    if pd.isna(value):
        return np.nan
    text = unicodedata.normalize("NFC", str(value))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[\t\r\n]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text if text else np.nan


def load_and_clean_data(data_path: Path) -> pd.DataFrame:
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    if data_path.suffix.lower() in {".xlsx", ".xls"}:
        raw_df = pd.read_excel(data_path)
    elif data_path.suffix.lower() == ".csv":
        raw_df = pd.read_csv(data_path)
    else:
        raise ValueError("Dataset must be .xlsx, .xls, or .csv")

    missing = [column for column in REQUIRED_COLUMNS if column not in raw_df.columns]
    if missing:
        raise ValueError(
            f"Dataset is missing required columns: {missing}. "
            f"Expected columns: {REQUIRED_COLUMNS}"
        )

    df = raw_df[REQUIRED_COLUMNS].copy()
    for column in REQUIRED_COLUMNS:
        df[column] = df[column].apply(clean_sentence)

    original_count = len(df)
    df = df.dropna(subset=REQUIRED_COLUMNS)
    after_missing = len(df)
    df = df.drop_duplicates(subset=REQUIRED_COLUMNS).reset_index(drop=True)

    print(f"Original rows: {original_count}")
    print(f"Rows removed for missing/blank values: {original_count - after_missing}")
    print(f"Duplicate rows removed: {after_missing - len(df)}")
    print(f"Cleaned aligned rows: {len(df)}")

    if df.empty:
        raise ValueError("No usable aligned rows remain after cleaning.")
    return df


def expand_directions(frame: pd.DataFrame) -> pd.DataFrame:
    records = []
    for _, row in frame.iterrows():
        for source_language, target_language in DIRECTIONS:
            records.append(
                {
                    "source_text": (
                        f"Translate from {source_language} to {target_language}: "
                        f"{row[source_language]}"
                    ),
                    "target_text": row[target_language],
                    "source_language": source_language,
                    "target_language": target_language,
                    "source_code": LANG_CODE[source_language],
                    "target_code": LANG_CODE[target_language],
                }
            )
    return pd.DataFrame(records)


def ensure_bikol_token(tokenizer, model, new_token="bcl_Latn", init_from="tgl_Latn"):
    """Add the notebook's Bikol token if absent and initialise it from Tagalog."""
    if tokenizer.convert_tokens_to_ids(new_token) != tokenizer.unk_token_id:
        print(f"{new_token} already exists in tokenizer.")
        return

    tokenizer.add_tokens([new_token], special_tokens=True)
    model.resize_token_embeddings(len(tokenizer))
    new_id = tokenizer.convert_tokens_to_ids(new_token)
    source_id = tokenizer.convert_tokens_to_ids(init_from)

    with torch.no_grad():
        input_embeddings = model.get_input_embeddings().weight
        input_embeddings[new_id] = input_embeddings[source_id].clone()

        output_embeddings = model.get_output_embeddings()
        if (
            output_embeddings is not None
            and output_embeddings.weight.data_ptr() != input_embeddings.data_ptr()
        ):
            output_embeddings.weight[new_id] = output_embeddings.weight[source_id].clone()

    print(f"Added {new_token} (id {new_id}), initialized from {init_from}.")


def main():
    parser = argparse.ArgumentParser(description="Train the Bikol NMT LoRA model.")
    parser.add_argument(
        "--data",
        default="Barrios_Kenneth_Tianzon_Noemy_Topic_Inflation - Sheet1.csv.xlsx",
        help="Path to the Excel or CSV parallel corpus.",
    )
    parser.add_argument(
        "--output-dir",
        default="artifacts",
        help="Directory where checkpoints, adapter, and split CSV files are saved.",
    )
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=TRAIN_BATCH_SIZE)
    parser.add_argument("--eval-batch-size", type=int, default=EVAL_BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    args = parser.parse_args()

    set_seed()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("WARNING: No GPU detected. Training this model on CPU will be very slow.")

    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    # Load, clean, and split the original aligned rows before expanding directions.
    df = load_and_clean_data(Path(args.data))
    train_rows, temp_rows = train_test_split(
        df, test_size=0.30, random_state=SEED
    )
    val_rows, test_rows = train_test_split(
        temp_rows, test_size=0.50, random_state=SEED
    )

    df.to_csv(output_root / "cleaned_parallel_corpus.csv", index=False)
    train_rows.to_csv(output_root / "train_original_rows.csv", index=False)
    val_rows.to_csv(output_root / "validation_original_rows.csv", index=False)
    test_rows.to_csv(output_root / "test_original_rows.csv", index=False)

    print(
        f"Original-row split — train: {len(train_rows)}, "
        f"validation: {len(val_rows)}, test: {len(test_rows)}"
    )

    train_df = expand_directions(train_rows)
    val_df = expand_directions(val_rows)
    print(
        f"Expanded examples — train: {len(train_df)}, "
        f"validation: {len(val_df)}"
    )

    print(f"Loading base model: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    base_model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
    ensure_bikol_token(tokenizer, base_model)

    def tokenize_example(example):
        tokenizer.src_lang = example["source_code"]
        tokenizer.tgt_lang = example["target_code"]
        return tokenizer(
            example["source_text"],
            text_target=example["target_text"],
            max_length=MAX_SOURCE_LENGTH,
            truncation=True,
        )

    def make_hf_dataset(frame):
        dataset = Dataset.from_pandas(frame.reset_index(drop=True))
        return dataset.map(tokenize_example, remove_columns=dataset.column_names)

    train_tokenized = make_hf_dataset(train_df)
    val_tokenized = make_hf_dataset(val_df)

    lora_config = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=["q_proj", "v_proj"],
        bias="none",
    )
    model = get_peft_model(base_model, lora_config)
    model.print_trainable_parameters()

    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)
    total_steps = (len(train_tokenized) // args.batch_size) * args.epochs
    warmup_steps = int(total_steps * 0.05)

    training_kwargs = dict(
        output_dir=str(output_root / "nllb_bikol_lora"),
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        weight_decay=0.01,
        num_train_epochs=args.epochs,
        predict_with_generate=False,
        logging_steps=50,
        warmup_steps=warmup_steps,
        lr_scheduler_type="linear",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=torch.cuda.is_available(),
        report_to="none",
        seed=SEED,
        eval_strategy="epoch",
        save_strategy="epoch",
    )

    # Support both current and older Transformers argument names.
    import inspect
    supported = inspect.signature(Seq2SeqTrainingArguments.__init__).parameters
    if "eval_strategy" not in supported and "evaluation_strategy" in supported:
        training_kwargs["evaluation_strategy"] = training_kwargs.pop("eval_strategy")

    training_args = Seq2SeqTrainingArguments(**training_kwargs)
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_tokenized,
        eval_dataset=val_tokenized,
        data_collator=data_collator,
        processing_class=tokenizer,
    )

    print("Starting LoRA fine-tuning...")
    train_result = trainer.train()

    adapter_path = output_root / "final_lora_adapter"
    trainer.save_model(str(adapter_path))
    tokenizer.save_pretrained(str(adapter_path))

    # Save logs and final train/evaluation summary for later reporting.
    pd.DataFrame(trainer.state.log_history).to_csv(
        output_root / "training_log_history.csv", index=False
    )
    summary = {
        "model_name": MODEL_NAME,
        "device": device,
        "epochs_requested": args.epochs,
        "train_examples": len(train_tokenized),
        "validation_examples": len(val_tokenized),
        "train_loss": getattr(train_result, "training_loss", None),
        "train_runtime_seconds": train_result.metrics.get("train_runtime"),
        "train_samples_per_second": train_result.metrics.get("train_samples_per_second"),
        "train_steps_per_second": train_result.metrics.get("train_steps_per_second"),
        "adapter_path": str(adapter_path),
    }
    import json
    (output_root / "training_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\nTraining completed.")
    print(f"LoRA adapter saved to: {adapter_path}")
    print(f"Training summary saved to: {output_root / 'training_summary.json'}")


if __name__ == "__main__":
    main()
