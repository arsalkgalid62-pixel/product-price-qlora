# Product Price Predictor (QLoRA)

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-ee4c2c)](https://pytorch.org/)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-yellow)](https://huggingface.co/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Fine-tune **Meta Llama 3.2 3B** with **QLoRA** (4-bit quantization + LoRA adapters) to predict **retail product prices in USD** from short text descriptions. This repository is a standalone, employer-ready portfolio project based on the LLM Engineering course **Week 7** capstone — *“The Price Is Right.”*

| | |
|---|---|
| **Author** | Arsal Kamran |
| **Contact** | [arsalkgalid.62@gmail.com](mailto:arsalkgalid.62@gmail.com) |
| **GitHub** | [@arsalkgalid62-pixel](https://github.com/arsalkgalid62-pixel) |
| **Repository** | [product-price-qlora](https://github.com/arsalkgalid62-pixel/product-price-qlora) |
| **Course** | LLM Engineering — **Week 7** (fine-tuning) |

---

## Table of contents

1. [Overview](#overview)
2. [Problem & solution](#problem--solution)
3. [Highlights for recruiters](#highlights-for-recruiters)
4. [Architecture](#architecture)
5. [Quick start](#quick-start)
6. [Training guide](#training-guide)
7. [Evaluation](#evaluation)
8. [Gradio demo](#gradio-demo)
9. [Project structure](#project-structure)
10. [Configuration reference](#configuration-reference)
11. [Tech stack](#tech-stack)
12. [Hardware & Colab](#hardware--colab)
13. [Troubleshooting](#troubleshooting)
14. [Documentation index](#documentation-index)
15. [License & acknowledgments](#license--acknowledgments)

---

## Overview

E-commerce and catalog systems often need price estimates from unstructured text (titles, summaries, specs). A general LLM can guess prices, but a **domain-fine-tuned** small model is cheaper, faster, and more consistent for this narrow task.

This project:

1. Loads **prompt → completion** pairs from Hugging Face (`ed-donner/items_prompts_lite`).
2. Fine-tunes **Llama 3.2 3B** with **QLoRA** (train only ~1% of parameters).
3. Evaluates predictions with **MAE, MSE, R²**, and interactive **Plotly** charts.
4. Ships a **Gradio** web UI for single-product price prediction.

**Course mapping**

| Week | Topic | Relation to this repo |
|------|--------|------------------------|
| Week 6 | Baselines (constant, GPT) on `items_lite` | Same task, no fine-tuning |
| **Week 7** | **QLoRA fine-tuning** | **This project** |
| Week 8 | Modal deployment | Optional next step |

Original notebooks: `llm_engineering/week7/` (`pricer/`, `day1`–`day5`).

---

## Problem & solution

### Problem

Given a product description (e.g. electronics summary), predict its **price in USD** to the nearest dollar.

### Prompt format (training & inference)

```
What does this cost to the nearest dollar?

{product summary text}

Price is $
```

**Training completion:** e.g. `249.00`  
**Inference:** model generates tokens after `Price is $`; output is parsed to a float.

### Solution

| Component | Choice | Why |
|-----------|--------|-----|
| Base model | [meta-llama/Llama-3.2-3B](https://huggingface.co/meta-llama/Llama-3.2-3B) | Strong small LM; fits consumer GPU with QLoRA |
| Quantization | 4-bit NF4 (bitsandbytes) | Cuts VRAM ~4× vs full precision |
| Adaptation | LoRA on `q_proj`, `v_proj`, `k_proj`, `o_proj` | Parameter-efficient; fast training |
| Trainer | TRL `SFTTrainer` | Standard supervised fine-tuning on `text` field |
| Data | [ed-donner/items_prompts_lite](https://huggingface.co/datasets/ed-donner/items_prompts_lite) | Course dataset; prompt/completion splits |

---

## Highlights for recruiters

- **End-to-end ML pipeline**: data load → QLoRA train → metrics → demo UI
- **Modern HF stack**: Transformers, PEFT, TRL, Datasets, bitsandbytes
- **Reproducible config**: `.env` + dataclass settings (no hardcoded secrets)
- **Evaluation rigor**: MAE, MSE, R², scatter (actual vs predicted), cumulative error band
- **Clean layout**: `src/price_pricer/` package, CLI scripts, separate docs folder
- **Portfolio-ready README**: architecture diagram, full env reference, troubleshooting

---

## Architecture

```mermaid
flowchart TB
    subgraph data [Data]
        HF[(Hugging Face Hub)]
        DS[items_prompts_lite]
        HF --> DS
    end

    subgraph train [Training - GPU]
        LOAD[load_dataset]
        MAP[prompt + completion → text]
        BNB[4-bit Llama 3.2 3B]
        LORA[LoRA adapters]
        SFT[SFTTrainer]
        OUT[outputs/price-*]
        DS --> LOAD --> MAP --> SFT
        BNB --> LORA --> SFT
        SFT --> OUT
    end

    subgraph infer [Inference]
        PEFT[PeftModel + adapters]
        GEN[generate price tokens]
        UI[Gradio app.py]
        OUT --> PEFT --> GEN
        GEN --> UI
    end

    subgraph eval [Evaluation]
        TEST[test split]
        MET[MAE / MSE / R²]
        PLOT[Plotly charts]
        PEFT --> TEST --> MET --> PLOT
    end
```

| Module | File | Responsibility |
|--------|------|----------------|
| Config | `src/price_pricer/config.py` | Env vars, hyperparameters, paths |
| Items | `src/price_pricer/items.py` | Pydantic `Item` model (course-compatible) |
| Train | `src/price_pricer/train.py` | Dataset prep, QLoRA, `SFTTrainer` |
| Inference | `src/price_pricer/inference.py` | Load base + adapter, `predict_text()` |
| Evaluation | `src/price_pricer/evaluation.py` | `Tester`, charts, `evaluate()` |
| CLI train | `scripts/train.py` | Entry point for training |
| CLI eval | `scripts/evaluate.py` | Run test-set evaluation |
| UI | `app.py` | Gradio price predictor |

---

## Quick start

### Prerequisites

- **Python 3.10+**
- **NVIDIA GPU + CUDA** (training; strongly recommended for inference)
- [Hugging Face account](https://huggingface.co/join)
- Accept Llama license: [meta-llama/Llama-3.2-3B](https://huggingface.co/meta-llama/Llama-3.2-3B)
- **HF token** with read access to the model and dataset

### 1. Clone and install

```bash
git clone https://github.com/arsalkgalid62-pixel/product-price-qlora.git
cd product-price-qlora

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
pip install -e .
```

### 2. Configure environment

```bash
cp .env.example .env
```

Edit `.env` — minimum required:

```env
HF_TOKEN=hf_your_token_here
```

After training, add:

```env
ADAPTER_PATH=outputs/price-2025-05-20_14.30.00-lite
```

### 3. Train (GPU)

```bash
python scripts/train.py
```

### 4. Evaluate

```bash
python scripts/evaluate.py --size 200
```

### 5. Run demo UI

```bash
python app.py
```

Open **http://127.0.0.1:7860** — paste a product description and click **Predict price**.

---

## Training guide

### What happens during training

1. Downloads `ed-donner/items_prompts_lite` (train / val / test).
2. Builds `text = prompt + completion` for each row.
3. Loads Llama 3.2 3B in **4-bit** with `BitsAndBytesConfig`.
4. Attaches **LoRA** (`r=32`, `alpha=64`, dropout `0.1`).
5. Runs **1 epoch** by default (fast T4 run; increase `EPOCHS` in `.env` for quality).
6. Saves adapters to `outputs/price-<timestamp>-lite/`.

### CLI options

```bash
# Custom output folder
python scripts/train.py --output-dir outputs/my-run

# More epochs
python scripts/train.py --epochs 3

# Push adapters to Hugging Face Hub (set HF_USER in .env)
python scripts/train.py --push-hub
```

### Default hyperparameters

| Parameter | Default | Notes |
|-----------|---------|--------|
| `EPOCHS` | 1 | Increase for better fit |
| `BATCH_SIZE` | 16 | Lower if OOM |
| `MAX_SEQUENCE_LENGTH` | 128 | Matches lite prompts |
| `LORA_R` | 32 | Rank |
| `LORA_ALPHA` | 64 | Scaling |
| `LEARNING_RATE` | 1e-4 | |
| `SAVE_STEPS` | 100 | Checkpoint frequency |

### After training

Set in `.env`:

```env
ADAPTER_PATH=outputs/price-<your-run-folder>
```

Or upload and use:

```env
HUB_MODEL_NAME=your-username/price-<run-name>
```

---

## Evaluation

`scripts/evaluate.py` runs the fine-tuned model on the **test** split and reports:

| Metric | Meaning |
|--------|---------|
| **Average error (MAE)** | Mean absolute $ difference |
| **MSE** | Mean squared error |
| **R²** | Explained variance (higher is better) |

**Charts** (Plotly):

- **Scatter**: actual price (x) vs predicted (y); points colored green / orange / red by error tier.
- **Error trend**: cumulative average error with 95% confidence band.

```bash
python scripts/evaluate.py --size 200      # default 200 items
python scripts/evaluate.py --no-charts   # metrics only in terminal
```

**Error coloring (course convention)**

- Green: error &lt; $40 or &lt; 20% of actual price  
- Orange: error &lt; $80 or &lt; 40%  
- Red: otherwise  

---

## Gradio demo

`app.py` provides a simple UI:

- Text area for product description  
- **Predict price** button  
- Shows formatted **$** prediction and raw model output  
- Built-in **examples** (MacBook, Switch, Dyson)

Requires `ADAPTER_PATH` (or `HUB_MODEL_NAME`) pointing to trained adapters.

```bash
python app.py
# Custom port
# GRADIO_SERVER_PORT=7861 python app.py
```

---

## Project structure

```
product-price-qlora/
├── src/price_pricer/
│   ├── __init__.py
│   ├── config.py          # Settings from .env
│   ├── items.py           # Item model (Week 7)
│   ├── train.py           # QLoRA training pipeline
│   ├── inference.py       # PeftModel + generation
│   └── evaluation.py      # Metrics + Plotly
├── scripts/
│   ├── train.py           # CLI: fine-tune
│   └── evaluate.py        # CLI: test-set eval
├── docs/
│   ├── GETTING_STARTED.md
│   ├── ARCHITECTURE.md
│   ├── TRAINING.md
│   └── TROUBLESHOOTING.md
├── app.py                 # Gradio UI
├── requirements.txt
├── pyproject.toml
├── .env.example
├── .gitignore
├── LICENSE
└── README.md
```

**Not committed** (see `.gitignore`): `.env`, `outputs/`, `.venv/`, model weights.

---

## Configuration reference

| Variable | Default | Description |
|----------|---------|-------------|
| `HF_TOKEN` | — | **Required** — Hugging Face API token |
| `HF_USER` | — | Your HF username (for `--push-hub`) |
| `BASE_MODEL` | `meta-llama/Llama-3.2-3B` | Base causal LM |
| `DATASET_NAME` | `ed-donner/items_prompts_lite` | Training dataset |
| `ADAPTER_PATH` | — | Local folder with LoRA weights (post-train) |
| `HUB_MODEL_NAME` | — | Load adapters from Hub instead of disk |
| `QUANT_4BIT` | `true` | Use 4-bit QLoRA (set `false` for 8-bit) |
| `EPOCHS` | `1` | Training epochs |
| `BATCH_SIZE` | `16` | Per-device batch size |
| `MAX_SEQUENCE_LENGTH` | `128` | Max tokens per sample |
| `GRADIENT_ACCUMULATION_STEPS` | `1` | Effective batch multiplier |
| `LORA_R` | `32` | LoRA rank |
| `LORA_ALPHA` | `64` | LoRA alpha |
| `LORA_DROPOUT` | `0.1` | LoRA dropout |
| `LEARNING_RATE` | `1e-4` | Adam learning rate |
| `WARMUP_RATIO` | `0.01` | LR warmup fraction |
| `SAVE_STEPS` | `100` | Checkpoint every N steps |
| `LOG_STEPS` | `10` | Log every N steps |
| `OUTPUT_DIR` | auto `outputs/price-*` | Training output directory |
| `EVAL_SIZE` | `200` | Test items for evaluation |
| `SEED` | `42` | Reproducibility |

Full template: [.env.example](.env.example).

---

## Tech stack

| Layer | Technologies |
|-------|----------------|
| Model | Meta Llama 3.2 3B, Hugging Face Transformers |
| Fine-tuning | PEFT (LoRA), TRL SFTTrainer, bitsandbytes (4-bit) |
| Data | Hugging Face `datasets` |
| Metrics | scikit-learn, pandas, Plotly |
| UI | Gradio 4+ |
| Config | python-dotenv, Pydantic |

---

## Hardware & Colab

| Task | VRAM | Example hardware |
|------|------|------------------|
| Training (4-bit QLoRA) | ~8–12 GB | Colab T4, RTX 3060 12GB, RTX 4060 |
| Inference | ~6–8 GB | Same |

**No local GPU?**

1. Open [Google Colab](https://colab.research.google.com/) → **Runtime → Change runtime type → T4 GPU**.
2. Clone this repo and install requirements.
3. Set `HF_TOKEN` in Colab secrets.
4. Run `!python scripts/train.py`.
5. Download the `outputs/` folder (zip).
6. Set `ADAPTER_PATH` on your machine or keep using Colab for `app.py`.

---

## Troubleshooting

| Issue | Fix |
|-------|-----|
| `401` / access denied on Llama | Accept model license on HF; set valid `HF_TOKEN` |
| `CUDA GPU required` | Enable GPU runtime (Colab) or install CUDA PyTorch |
| CUDA OOM | Lower `BATCH_SIZE` to 8 or 4; reduce `MAX_SEQUENCE_LENGTH` |
| `Model not loaded` in Gradio | Train first; set `ADAPTER_PATH` in `.env` |
| Slow `pip install` on Windows | Use wired network; install PyTorch from [pytorch.org](https://pytorch.org/) first |
| `bitsandbytes` errors on CPU | Training/inference need NVIDIA GPU for this project |

More detail: [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md).

---

## Documentation index

| Document | Description |
|----------|-------------|
| [docs/GETTING_STARTED.md](docs/GETTING_STARTED.md) | Step-by-step setup |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Modules and data flow |
| [docs/TRAINING.md](docs/TRAINING.md) | QLoRA training deep dive |
| [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) | Common errors and fixes |
| [docs/GITHUB_SETUP.md](docs/GITHUB_SETUP.md) | Create repo and push to GitHub |

---

## License

MIT — see [LICENSE](LICENSE).

## Acknowledgments

Built from the [LLM Engineering](https://github.com/ed-donner/llm_engineering) **Week 7** curriculum (*The Price Is Right* / QLoRA capstone). Dataset and prompt format: [ed-donner/items_prompts_lite](https://huggingface.co/datasets/ed-donner/items_prompts_lite) on Hugging Face.

This repository is an **independent portfolio implementation** by **Arsal Kamran** — not affiliated with the course author or employer.
