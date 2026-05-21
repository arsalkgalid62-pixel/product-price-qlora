#!/usr/bin/env python3
"""Gradio UI — predict product price from a description."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import gradio as gr

from price_pricer.evaluation import Tester
from price_pricer.inference import PricePredictor, get_predictor

_predictor: PricePredictor | None = None
_load_error: str | None = None


def _ensure_predictor():
    global _predictor, _load_error
    if _predictor is not None:
        return _predictor
    if _load_error:
        raise RuntimeError(_load_error)
    try:
        _predictor = get_predictor()
        return _predictor
    except Exception as exc:
        _load_error = str(exc)
        raise


def predict_price(description: str) -> tuple[str, str]:
    if not description.strip():
        return "Enter a product description.", ""
    try:
        pred = _ensure_predictor()
        raw = pred.predict_text(description)
        price = Tester.post_process(raw)
        return f"${price:,.2f}", f"Model output: {raw}\nAdapter: {pred.adapter_label}"
    except Exception as exc:
        return (
            "Model not loaded",
            f"{exc}\n\nTrain first: python scripts/train.py\n"
            "Then set ADAPTER_PATH=outputs/your-run in .env",
        )


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Product Price Predictor — QLoRA") as demo:
        gr.Markdown(
            """
# Product Price Predictor
Fine-tuned **Llama 3.2 3B** (QLoRA) predicts retail price from a product description.

**Author:** Arsal Kamran · [arsalkgalid.62@gmail.com](mailto:arsalkgalid.62@gmail.com)
            """
        )
        with gr.Row():
            with gr.Column(scale=2):
                desc = gr.Textbox(
                    label="Product description",
                    placeholder="e.g. Sony WH-1000XM5 wireless noise-cancelling headphones, black, refurbished...",
                    lines=6,
                )
                btn = gr.Button("Predict price", variant="primary")
            with gr.Column(scale=1):
                price_out = gr.Textbox(label="Predicted price", interactive=False)
                detail = gr.Textbox(label="Details", interactive=False, lines=4)
        gr.Examples(
            examples=[
                ["Apple MacBook Pro 14-inch M3 Pro 18GB RAM 512GB SSD Space Black"],
                ["Nintendo Switch OLED model white with 2 joy-cons"],
                ["Dyson V15 Detect cordless vacuum with laser slim fluffy"],
            ],
            inputs=desc,
        )
        btn.click(predict_price, inputs=desc, outputs=[price_out, detail])
    return demo


if __name__ == "__main__":
    demo = build_ui()
    demo.launch(server_name="0.0.0.0", server_port=7860)
