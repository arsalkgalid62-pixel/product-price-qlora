# Troubleshooting

## Hugging Face / Llama access

**Symptom:** `401 Unauthorized` or `Cannot access gated repo`

**Fix:**

1. Log in at [huggingface.co/meta-llama/Llama-3.2-3B](https://huggingface.co/meta-llama/Llama-3.2-3B)
2. Accept the license agreement
3. Create a token with **Read** access: Settings → Access Tokens
4. Set `HF_TOKEN=hf_...` in `.env`

## No CUDA / GPU errors

**Symptom:** `CUDA GPU required for QLoRA training`

**Fix:** Use a machine with NVIDIA GPU and CUDA-enabled PyTorch. On Colab: Runtime → Change runtime type → GPU.

## Out of memory (OOM)

**Symptom:** `CUDA out of memory`

**Fix:**

- `BATCH_SIZE=8` or `4`
- `MAX_SEQUENCE_LENGTH=96`
- Close other GPU applications
- Use Colab T4 with default lite settings

## Gradio: Model not loaded

**Symptom:** UI shows training instructions

**Fix:**

1. Complete `python scripts/train.py`
2. Set `ADAPTER_PATH` to the saved folder in `.env`
3. Restart `python app.py`

## bitsandbytes on Windows

**Symptom:** Import or CUDA errors with `bitsandbytes`

**Fix:**

- Install latest CUDA drivers
- Use Python 3.10–3.11
- Install PyTorch with CUDA from [pytorch.org](https://pytorch.org/get-started/locally/)
- If issues persist, use **Google Colab** (Linux + GPU)

## SSL / pip install slow (Windows)

**Symptom:** `CERTIFICATE_VERIFY_FAILED` during pip

**Fix:**

- Try wired connection or different network
- Upgrade pip: `python -m pip install --upgrade pip`
- Install torch separately first, then `pip install -r requirements.txt`

## Evaluation charts do not open

**Symptom:** Script finishes but no browser window

**Fix:** Charts use Plotly `.show()` — open the generated HTML in a browser, or run in Jupyter. Use `--no-charts` for terminal-only metrics.
