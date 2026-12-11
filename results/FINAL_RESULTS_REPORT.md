# Completed NMT Experiment Results

These are the results captured in the user's already-executed Google Colab notebook (`inflation_Barrios_Tianzon.ipynb`). The notebook was executed on a Tesla T4 GPU.

## Dataset and split
- Parallel corpus: 2,000 aligned rows; columns: English, Bato, Caramoran.
- Missing/blank rows removed: 0.
- Duplicate rows removed: 0.
- Cleaned aligned rows: 2,000.
- Split: 1,400 training (70%), 300 validation (15%), 300 test (15%).
- Expanded examples across six translation directions: 8,400 train, 1,800 validation, 1,800 test.

## Training
- Base model: `facebook/nllb-200-distilled-600M`.
- Fine-tuning: LoRA, 15 epochs, 31,500 steps.
- Final training loss: 1.435215.
- Final validation loss: 1.426463.
- Training runtime: 6,902.0568 seconds (about 115.0 minutes).
- Trainable parameters: 1,179,648 (0.1914% of 616,252,416 total parameters).
- GPU: Tesla T4.
- Notebook reports that the LoRA adapter was saved and downloaded successfully.

## Overall test-set evaluation
| Model | BLEU | chrF++ | TER |
|---|---:|---:|---:|
| Zero-shot baseline | 2.303429 | 21.775899 | 225.395180 |
| Fine-tuned LoRA | 35.876263 | 59.032926 | 51.671417 |

Higher BLEU and chrF++ are better; lower TER is better. These values are copied from the notebook's displayed comparison table.

## Per-direction test metrics
| Direction | BLEU | chrF++ | TER | Test examples |
|---|---:|---:|---:|---:|
| English → Bato | 25.969821 | 54.263354 | 58.039673 | 300 |
| Bato → English | 36.308115 | 57.964782 | 52.460663 | 300 |
| English → Caramoran | 23.532282 | 50.345593 | 62.462253 | 300 |
| Caramoran → English | 36.241164 | 56.357752 | 53.331101 | 300 |
| Bato → Caramoran | 43.767452 | 65.615475 | 44.134727 | 300 |
| Caramoran → Bato | 47.938287 | 68.555827 | 40.326721 | 300 |

## Inference latency
The notebook measured 30 test examples. Its displayed grouped summary is in `latency_analysis.csv`. Recorded mean latency:
- 1–20 input tokens: 525.431307 ms (3 examples)
- 21–40 input tokens: 613.600751 ms (26 examples)
- 41–80 input tokens: 683.634554 ms (1 example)
- 81–128 input tokens: no examples

The measured means exceed the 300 ms target stated in the notebook's project rubric.

## Error analysis
The notebook selected the 50 lowest-scoring test examples for human review and left `error_category` and `review_notes` blank for manual review. The notebook's saved visible output contains the first 10 examples only; those are exported as `error_analysis_preview_10.csv`. The complete 50-row table is not embedded in the notebook's visible output.

## Important reproducibility note
The notebook's displayed execution outputs and metrics are preserved here. The trained adapter weights are not included in this ZIP unless separately downloaded from the original Colab session. The notebook reports that the adapter was downloaded successfully there, but the current uploaded files do not include the adapter files.
