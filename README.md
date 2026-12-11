# Team 8 — Low-Resource Neural Machine Translation for Bato and Caramoran Bikol

A research prototype for translating between **English**, **Bato Bikol**, and **Caramoran Bikol** using a fine-tuned multilingual sequence-to-sequence model.

## Dataset

The supplied parallel corpus contains 2,000 aligned rows and three columns:

- `English`
- `Bato`
- `Caramoran`

The dataset is included at `data/bikol_parallel_corpus.xlsx`.

## Project components

```text
Team8_Bikol_NMT_Translator/
├── app/
│   ├── main.py              # FastAPI backend and translation endpoints
│   └── index.html           # Browser-based translator interface
├── artifacts/
│   └── final_lora_adapter/  # Created after model training (not included)
├── data/
│   └── bikol_parallel_corpus.xlsx
├── notebooks/
│   └── bikol_nmt_training.ipynb
├── requirements.txt
└── README.md
```

## Model and method

- Base model: `facebook/nllb-200-distilled-600M`
- Fine-tuning: LoRA adapters
- Data split: 70% training, 15% validation, 15% test
- Translation directions: English ↔ Bato, English ↔ Caramoran, Bato ↔ Caramoran
- Evaluation in the notebook: BLEU-based evaluation, baseline comparison, latency measurements, and sentence-level error review.

## Important language-code limitation

The notebook uses `bcl_Latn` for both Bato and Caramoran and adds that token to the tokenizer when needed, initializing it from `tgl_Latn`. The task prefix distinguishes the two target varieties. This is a practical modeling workaround; it does **not** mean that Bato and Caramoran are the same dialect or that NLLB-200 officially supports separate standardized language tokens for them. Explain this limitation in the project report and defense.

## Setup

Python 3.10+ is recommended. A GPU (such as a Colab T4) is strongly recommended for training and inference.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## Train the model

1. Open `notebooks/bikol_nmt_training.ipynb` in Google Colab or Jupyter.
2. Upload `data/bikol_parallel_corpus.xlsx` when prompted, or update the notebook's `DATA_PATH`.
3. Run the notebook cells in order through Phase 2.
4. Confirm that `artifacts/final_lora_adapter/adapter_config.json` has been created.
5. Copy the generated `final_lora_adapter` folder into this repository's `artifacts/` folder.

The base NLLB model weights are downloaded from Hugging Face on first use. Training can require substantial GPU memory and storage.

## Run the web translator

From the repository root:

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000).

API documentation is available at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

**Note:** The API expects a trained adapter at `artifacts/final_lora_adapter/`. It will report a clear startup error if training has not produced that folder yet.

## Reproducibility and responsible use

- Review generated translations with fluent speakers of both local varieties.
- Do not treat the model's confidence estimate as proof of correctness.
- Keep the held-out test set separate from training.
- Record the exact model checkpoint, package versions, random seed, and evaluation results used in the final report.
- The included notebook is the primary record of the training and evaluation workflow.


## Dataset analysis script and generated results

A standalone script is included at `scripts/run_analysis.py`. From the repository root:

```bash
pip install pandas openpyxl scikit-learn matplotlib
python scripts/run_analysis.py
```

It creates the cleaned corpus, reproducible 70/15/15 row splits, data-quality
report, sentence-length and vocabulary summaries, translation-direction counts,
a sentence-length chart, and a plain-text results summary in `artifacts/`.

The included `artifacts/dataset_analysis_results.txt` contains results actually
computed from the supplied spreadsheet. **Neural model metrics are not fabricated:**
training loss, BLEU/chrF/TER, baseline-vs-LoRA comparison, latency, and translation
examples require running the model-training/evaluation notebook with the NLLB
checkpoint and a suitable GPU. The web translator also requires the trained
`artifacts/final_lora_adapter/` folder.
Repository and Resources

## GitHub Repository:

https://github.com/kabarrios07/Team7_NMT_Translator

Model Adapter Release:

https://github.com/kabarrios07/Team7_NMT_Translator/releases/tag/v2.3.4
