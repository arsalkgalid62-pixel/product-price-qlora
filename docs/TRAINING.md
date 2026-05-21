# Training Guide (QLoRA)

## Overview

Training fine-tunes **Llama 3.2 3B** to complete prices after the prompt suffix `Price is $`. Only LoRA adapter weights are updated; the base model stays frozen in 4-bit form.

## Data pipeline

1. `load_dataset("ed-donner/items_prompts_lite")`
2. Splits: `train`, `val`, `test`
3. Each row: `prompt`, `completion`
4. Map to `text = prompt + completion` for `SFTTrainer`

Example completion: `129.00`

## LoRA configuration

| Setting | Value |
|---------|--------|
| `r` | 32 |
| `lora_alpha` | 64 |
| `lora_dropout` | 0.1 |
| `target_modules` | q_proj, v_proj, k_proj, o_proj |
| `task_type` | CAUSAL_LM |

## Quantization (4-bit)

```python
BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_quant_type="nf4",
)
```

Set `QUANT_4BIT=false` in `.env` to use 8-bit instead (more VRAM).

## Run training

```bash
python scripts/train.py
```

Output directory is printed at the end. Add to `.env`:

```env
ADAPTER_PATH=outputs/price-YYYY-MM-DD_HH.MM.SS-lite
```

## Push to Hugging Face Hub

```bash
# .env
HF_USER=your-username

python scripts/train.py --push-hub
```

Adapters are pushed to `{HF_USER}/{run-folder-name}`.

## Tuning for quality

| Goal | Change |
|------|--------|
| Better accuracy | `EPOCHS=3`, train longer |
| Less VRAM | `BATCH_SIZE=8` or `4` |
| Longer products | `MAX_SEQUENCE_LENGTH=256` (more VRAM) |
| Faster experiment | Keep defaults (1 epoch, lite dataset) |

## Full dataset

Replace in `.env`:

```env
DATASET_NAME=ed-donner/items_prompts_full
```

Requires more VRAM and training time.
