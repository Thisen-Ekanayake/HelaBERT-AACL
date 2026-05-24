# HelaBERT

BERT pre-training pipeline for Sinhala (හෙළ), trained from scratch on a large Sinhala text corpus using a custom SentencePiece tokenizer.

---

## Overview

HelaBERT trains two model sizes — **small** (~22M params) and **large** (~110M params) — using Masked Language Modelling (MLM) on Sinhala text. The pipeline covers everything from raw text cleaning through tokenization, dataset preparation, and distributed training with W&B experiment tracking.

---

## Model Configurations

| | Small | Large |
|---|---|---|
| Hidden size | 384 | 768 |
| Layers | 6 | 12 |
| Attention heads | 6 | 12 |
| Intermediate size | 1536 | 3072 |
| Max sequence length | 512 | 512 |
| Vocab size | 32,000 | 32,000 |
| Config file | `bert_config_small.json` | `bert_config_large.json` |
| Training script | `bert_train_small.py` | `bert_train_large.py` |

---

## Tokenizer

A SentencePiece **Unigram** model trained on Sinhala text with a 32,000-piece vocabulary, stored in `tokenizer/`.

Special token layout:

| ID | Piece | BERT equivalent |
|----|-------|-----------------|
| 0 | `<pad>` | PAD |
| 1 | `<unk>` | UNK |
| 2 | `<s>` | [CLS] |
| 3 | `</s>` | [SEP] |
| 4 | `[MASK]` | [MASK] |

---

## Pipeline

### 1. Text preprocessing

Scripts in `preprocessing_utils/` clean the raw Sinhala corpus before tokenizer training. Run them sequentially on your raw `.txt` files:

```bash
python preprocessing_utils/remove_non_sinhala_characters.py
python preprocessing_utils/text_normalizer.py
python preprocessing_utils/filter_sinhala_lines_and_rename.py
python preprocessing_utils/remove_extra_whitespace.py
python preprocessing_utils/clean_repeated_punctuation.py
python preprocessing_utils/remove_empty_punctuations.py
python preprocessing_utils/remove_unmatched_brackets_and_dates.py
python preprocessing_utils/split_lines_by_length.py
```

Combine cleaned output into a single `combined.txt` using `preprocessing_utils/combine_txt.py`.

### 2. Dataset tokenization

Shards `combined.txt` into 100 parallel shards, tokenizes each with SentencePiece, and saves overlapping 512-token windows as `.pt` chunk files in `tokenized_chunks/`.

```bash
python bert_dataset_tokenize.py
```

Each window is structured as `[CLS] + 510 content tokens + [SEP]`, with 256-token stride (50% overlap).

### 3. Verify chunks

Run this after tokenization and before training to catch any structural issues:

```bash
python verify_chunks.py
```

Performs six checks: file integrity, sequence length, `[CLS]`/`[SEP]` boundaries, padding consistency, vocabulary range, and a visual decode spot-check.

### 4. Train

Copy the target config to `bert_config.json`, then run the appropriate training script:

```bash
# Small model
cp bert_config_small.json bert_config.json
python bert_train_small.py

# Large model
cp bert_config_large.json bert_config.json
python bert_train_large.py
```

Training resumes automatically from the latest checkpoint in `bert_checkpoints/` if one exists. W&B run IDs are persisted in `wandb_run_id.txt` so runs can be resumed with continuity.

---

## Training Hyperparameters

| | Small | Large |
|---|---|---|
| Learning rate | 1e-4 | 1e-4 |
| Effective batch size | 256 | 256 |
| LR scheduler | Cosine | Cosine |
| Warmup ratio | 5% | 10% |
| Weight decay | 0.01 | 0.01 |
| Epochs | 2 | 6 |
| Precision | FP16 | BF16 |
| MLM probability | 15% | 15% |

---

## Utilities

| Script | Purpose |
|--------|---------|
| `count_tokens.py` | Count total and non-padding tokens across tokenized chunks |
| `count_raw_tokens.py` | Count tokens in the raw text corpus |
| `perplexity_dataset.py` | Reservoir-sample 40k lines from `combined.txt` for perplexity evaluation |

---

## Outputs

| Path | Contents |
|------|----------|
| `tokenized_chunks/` | `.pt` chunk files (lists of `{input_ids, attention_mask}` tensors) |
| `bert_checkpoints/` | Training checkpoints (`checkpoint-<step>/`) |
| `bert_final_model/` | Final saved model |
| `wandb_run_id.txt` | W&B run ID for resumable experiment tracking |

---

## Requirements

```bash
pip install -r requirements.txt
```

Key dependencies: `torch`, `transformers`, `sentencepiece`, `wandb`, `tqdm`.

---

## Hardware

The large model training script is tuned for an **AMD MI300X** (192 GB HBM3) with BF16 precision and full in-memory dataset loading (~35 GB for 4.3M samples). The small model targets more modest GPU memory with FP16 and gradient accumulation.
