"""
Team 8 — Bato and Caramoran Bikol NMT
Standalone dataset preparation and exploratory analysis script.

Run:
    pip install pandas openpyxl scikit-learn matplotlib
    python scripts/run_analysis.py

This script produces real dataset-analysis outputs in artifacts/.
It does not pretend to train/evaluate the NLLB model; run the notebook on a
GPU runtime for model training, BLEU/chrF/TER, and inference latency results.
"""
from pathlib import Path
import re
import unicodedata
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "bikol_parallel_corpus.xlsx"
OUT = ROOT / "artifacts"
OUT.mkdir(exist_ok=True)
SEED = 42
COLUMNS = ["English", "Bato", "Caramoran"]

def clean_sentence(value):
    if pd.isna(value):
        return None
    value = unicodedata.normalize("NFC", str(value))
    value = re.sub(r"<[^>]+>", " ", value)
    value = re.sub(r"[\t\r\n]+", " ", value)
    value = re.sub(r"\s+", " ", value).strip()
    return value or None

def token_stats(series):
    tokens = [w.lower() for sentence in series for w in re.findall(r"\b\w+\b", sentence)]
    return {"total_tokens": len(tokens), "unique_types": len(set(tokens)),
            "type_token_ratio": len(set(tokens)) / len(tokens) if tokens else 0}

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    raw = pd.read_excel(DATA_PATH)
    missing = [c for c in COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = raw[COLUMNS].copy()
    for col in COLUMNS:
        df[col] = df[col].map(clean_sentence)

    original_n = len(df)
    missing_rows = int(df.isna().any(axis=1).sum())
    df = df.dropna(subset=COLUMNS)
    after_missing = len(df)
    duplicate_rows = int(df.duplicated(subset=COLUMNS).sum())
    df = df.drop_duplicates(subset=COLUMNS).reset_index(drop=True)

    quality = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing_n": df.isna().sum(),
        "missing_pct": (df.isna().mean() * 100).round(2),
        "unique_n": df.nunique()
    })
    quality.to_csv(OUT / "data_quality_report.csv")

    lengths = pd.DataFrame({
        col: df[col].str.split().str.len().describe()
        for col in COLUMNS
    }).T
    lengths.to_csv(OUT / "sentence_length_summary.csv")

    vocab = pd.DataFrame({col: token_stats(df[col]) for col in COLUMNS}).T
    vocab.to_csv(OUT / "vocabulary_statistics.csv")

    train, temp = train_test_split(df, test_size=0.30, random_state=SEED)
    val, test = train_test_split(temp, test_size=0.50, random_state=SEED)
    df.to_csv(OUT / "cleaned_parallel_corpus.csv", index=False)
    train.to_csv(OUT / "train_original_rows.csv", index=False)
    val.to_csv(OUT / "validation_original_rows.csv", index=False)
    test.to_csv(OUT / "test_original_rows.csv", index=False)

    directions = [
        ("English", "Bato"), ("Bato", "English"),
        ("English", "Caramoran"), ("Caramoran", "English"),
        ("Bato", "Caramoran"), ("Caramoran", "Bato")
    ]
    direction_counts = pd.DataFrame([
        {"direction": f"{s} -> {t}", "train_pairs": len(train),
         "validation_pairs": len(val), "test_pairs": len(test)}
        for s, t in directions
    ])
    direction_counts.to_csv(OUT / "translation_direction_counts.csv", index=False)

    # Visual EDA outputs
    plt.figure(figsize=(9, 5))
    for col in COLUMNS:
        plt.hist(df[col].str.split().str.len(), bins=25, alpha=0.45, label=col)
    plt.title("Sentence Length Distribution by Language")
    plt.xlabel("Words per sentence")
    plt.ylabel("Frequency")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "sentence_length_distribution.png", dpi=160)
    plt.close()

    summary = [
        "TEAM 8 — DATASET ANALYSIS RESULTS",
        f"Original rows: {original_n}",
        f"Rows with missing/blank values removed: {missing_rows}",
        f"Duplicate rows removed: {duplicate_rows}",
        f"Cleaned aligned rows: {len(df)}",
        f"Train rows: {len(train)} ({len(train)/len(df):.1%})",
        f"Validation rows: {len(val)} ({len(val)/len(df):.1%})",
        f"Test rows: {len(test)} ({len(test)/len(df):.1%})",
        "",
        "Dataset columns: English, Bato, Caramoran",
        "Six supervised translation directions are represented in the training notebook.",
        "",
        "IMPORTANT: BLEU/chrF/TER, baseline-vs-LoRA comparison, training loss,",
        "and inference latency are model-dependent results. They are not generated",
        "by this preprocessing script. Run the NMT notebook with a trained model",
        "and GPU runtime to obtain those actual results; do not report invented scores."
    ]
    (OUT / "dataset_analysis_results.txt").write_text("\n".join(summary), encoding="utf-8")
    print("\n".join(summary))
    print(f"\nSaved analysis files to: {OUT}")

if __name__ == "__main__":
    main()
