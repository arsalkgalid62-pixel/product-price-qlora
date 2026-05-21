# Architecture

## Problem

Given a short **product description** (title + summary), predict its **retail price in USD** — the Week 7 “Price Is Right” capstone from LLM Engineering.

## Approach

| Stage | Technology |
|-------|------------|
| Base model | [meta-llama/Llama-3.2-3B](https://huggingface.co/meta-llama/Llama-3.2-3B) |
| Efficiency | 4-bit quantization (bitsandbytes) + LoRA (PEFT) |
| Training | TRL `SFTTrainer` on prompt→completion pairs |
| Data | [ed-donner/items_prompts_lite](https://huggingface.co/datasets/ed-donner/items_prompts_lite) |
| Metrics | MAE, MSE, R² + scatter / error-trend charts |

## Prompt format

```
What does this cost to the nearest dollar?

{product summary}

Price is $
```

Completion during training: e.g. `249.00`

## Package layout

```
src/price_pricer/
  config.py      — env-based hyperparameters
  items.py       — Item model (course Week 7)
  train.py       — QLoRA training pipeline
  inference.py   — PeftModel loading + generation
  evaluation.py  — Tester / evaluate()
scripts/
  train.py
  evaluate.py
app.py           — Gradio demo
```

## Course mapping

- **Week 6**: Baselines and GPT price prediction on `items_lite`
- **Week 7**: QLoRA fine-tune Llama (this project)
- **Week 8**: Deploy fine-tuned model on Modal (optional next step)
