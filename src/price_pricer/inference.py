"""Load base Llama + optional LoRA adapter and predict prices."""

from __future__ import annotations

import os
from functools import lru_cache

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from price_pricer.config import Settings, settings
from price_pricer.evaluation import build_test_prompt


def _login_hf(token: str | None) -> None:
    if not token:
        return
    from huggingface_hub import login

    login(token=token, add_to_git_credential=False)


def _resolve_adapter_path(cfg: Settings) -> str | None:
    if cfg.adapter_path and os.path.isdir(cfg.adapter_path):
        return cfg.adapter_path
    if cfg.hub_model_name:
        return cfg.hub_model_name
    default = "outputs/latest"
    if os.path.isdir(default):
        return default
    return None


class PricePredictor:
    def __init__(self, cfg: Settings | None = None):
        self.cfg = cfg or settings
        _login_hf(self.cfg.hf_token)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cpu":
            raise RuntimeError(
                "GPU strongly recommended for Llama inference. Set ADAPTER_PATH after training on a GPU machine."
            )

        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.cfg.base_model, trust_remote_code=True, token=self.cfg.hf_token
        )
        self.tokenizer.pad_token = self.tokenizer.eos_token

        base = AutoModelForCausalLM.from_pretrained(
            self.cfg.base_model,
            quantization_config=quant_config,
            device_map="auto",
            token=self.cfg.hf_token,
        )

        adapter = _resolve_adapter_path(self.cfg)
        if adapter:
            self.model = PeftModel.from_pretrained(base, adapter, token=self.cfg.hf_token)
            self.adapter_label = adapter
        else:
            self.model = base
            self.adapter_label = "base (no adapter)"

        self.model.eval()

    def predict_text(self, description: str, max_new_tokens: int = 8) -> str:
        prompt = build_test_prompt(description)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            output_ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens)
        prompt_len = inputs["input_ids"].shape[1]
        generated_ids = output_ids[0, prompt_len:]
        return self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

    def predict_datapoint(self, datapoint) -> str:
        if isinstance(datapoint, dict) and "prompt" in datapoint:
            prompt = datapoint["prompt"]
        elif hasattr(datapoint, "prompt"):
            prompt = datapoint.prompt
        else:
            raise ValueError("Datapoint needs a prompt field")
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            output_ids = self.model.generate(**inputs, max_new_tokens=8)
        prompt_len = inputs["input_ids"].shape[1]
        generated_ids = output_ids[0, prompt_len:]
        return self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


@lru_cache(maxsize=1)
def get_predictor() -> PricePredictor:
    return PricePredictor()
