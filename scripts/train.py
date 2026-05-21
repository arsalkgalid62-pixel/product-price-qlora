#!/usr/bin/env python3
"""Run QLoRA fine-tuning. Requires NVIDIA GPU + HF access to Llama 3.2 3B."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from price_pricer.config import Settings, settings  # noqa: E402
from price_pricer.train import train_model  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Fine-tune Llama 3.2 3B with QLoRA for price prediction")
    parser.add_argument("--output-dir", default=None, help="Directory for adapters (default: outputs/price-...)")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--push-hub", action="store_true", help="Push adapters to HuggingFace Hub")
    args = parser.parse_args()

    cfg = Settings()
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.push_hub:
        if not cfg.hf_user:
            print("Set HF_USER in .env to push to the Hub.", file=sys.stderr)
            sys.exit(1)
        cfg.hub_model_name = f"{cfg.hf_user}/{Path(args.output_dir or cfg.default_output_dir()).name}"

    output_dir = args.output_dir or cfg.default_output_dir()
    print(f"Training → {output_dir}")
    _, _, test, saved = train_model(cfg, output_dir=output_dir)
    print(f"Done. Adapters saved to: {saved}")
    print(f"Set ADAPTER_PATH={saved} in .env for inference and Gradio UI.")
    print(f"Test set size: {len(test):,} (run scripts/evaluate.py)")


if __name__ == "__main__":
    main()
