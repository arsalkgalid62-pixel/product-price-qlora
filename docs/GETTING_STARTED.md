# Getting Started

## Prerequisites

- Python 3.10+
- **NVIDIA GPU** with CUDA (training and recommended for inference)
- [Hugging Face account](https://huggingface.co/join) with access to [meta-llama/Llama-3.2-3B](https://huggingface.co/meta-llama/Llama-3.2-3B) (accept the license)
- `HF_TOKEN` with read access to the model and dataset

## Setup

```bash
git clone https://github.com/arsalkgalid62-pixel/product-price-qlora.git
cd product-price-qlora

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
pip install -e .
cp .env.example .env
# Edit .env — set HF_TOKEN and HF_USER
```

Load env vars in your shell or use `python-dotenv` (scripts read `os.environ`; export manually or use a small loader in notebooks).

## Train (GPU)

```bash
python scripts/train.py
```

On success, set `ADAPTER_PATH` in `.env` to the printed folder (e.g. `outputs/price-2025-05-20_14.30.00-lite`).

## Evaluate

```bash
python scripts/evaluate.py --size 200
```

Opens Plotly charts (actual vs predicted, error trend).

## Gradio UI

```bash
python app.py
```

Open http://localhost:7860 — paste a product description and get a predicted price.

## No local GPU?

Use [Google Colab](https://colab.research.google.com/) with a T4 GPU: clone this repo, install requirements, set `HF_TOKEN` in Colab secrets, run `scripts/train.py`, download the `outputs/` folder, then set `ADAPTER_PATH` locally for inference if you have a smaller GPU, or keep running in Colab.
