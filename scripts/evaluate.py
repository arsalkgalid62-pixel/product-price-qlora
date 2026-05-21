#!/usr/bin/env python3
"""Evaluate fine-tuned model on the test split."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from datasets import load_dataset
from transformers import set_seed

from price_pricer.config import settings
from price_pricer.evaluation import evaluate
from price_pricer.inference import PricePredictor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=settings.eval_size)
    parser.add_argument("--no-charts", action="store_true")
    args = parser.parse_args()

    set_seed(settings.seed)
    test = load_dataset(settings.dataset_name)["test"]
    predictor = PricePredictor()
    print(f"Evaluating adapter: {predictor.adapter_label}")

    evaluate(
        predictor.predict_datapoint,
        test,
        size=args.size,
        show_charts=not args.no_charts,
    )


if __name__ == "__main__":
    main()
