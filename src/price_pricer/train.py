"""QLoRA fine-tuning with TRL SFTTrainer."""

from __future__ import annotations

import os

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
from trl import SFTConfig, SFTTrainer

from price_pricer.config import Settings, settings


def _login_hf(token: str | None) -> None:
    if not token:
        return
    from huggingface_hub import login

    login(token=token, add_to_git_credential=False)


def prepare_datasets(dataset_name: str):
    dataset = load_dataset(dataset_name)
    train = dataset["train"]
    val = dataset["val"]
    test = dataset["test"]

    def add_text(example):
        return {"text": example["prompt"] + example["completion"]}

    train = train.map(add_text, remove_columns=train.column_names)
    val = val.map(add_text, remove_columns=val.column_names)
    return train, val, test


def build_quant_config(use_4bit: bool) -> BitsAndBytesConfig:
    if use_4bit:
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
        )
    return BitsAndBytesConfig(
        load_in_8bit=True,
        bnb_8bit_compute_dtype=torch.float16,
    )


def train_model(cfg: Settings | None = None, output_dir: str | None = None) -> tuple:
    cfg = cfg or settings
    output_dir = output_dir or cfg.default_output_dir()
    os.makedirs(output_dir, exist_ok=True)

    _login_hf(cfg.hf_token)
    set_seed(cfg.seed)

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU required for QLoRA training. Use Google Colab, a cloud GPU, or a local NVIDIA GPU."
        )

    train, val, test = prepare_datasets(cfg.dataset_name)
    quant_config = build_quant_config(cfg.quant_4bit)

    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    base_model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model,
        quantization_config=quant_config,
        device_map="auto",
        token=cfg.hf_token,
    )
    base_model.generation_config.pad_token_id = tokenizer.pad_token_id

    lora_config = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(cfg.target_modules),
    )

    train_args = SFTConfig(
        output_dir=output_dir,
        num_train_epochs=cfg.epochs,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        warmup_ratio=cfg.warmup_ratio,
        fp16=False,
        bf16=False,
        max_grad_norm=0.3,
        logging_steps=cfg.log_steps,
        save_steps=cfg.save_steps,
        save_total_limit=2,
        max_length=cfg.max_sequence_length,
        dataset_text_field="text",
    )

    trainer = SFTTrainer(
        model=base_model,
        train_dataset=train,
        eval_dataset=val,
        peft_config=lora_config,
        args=train_args,
    )
    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    hub_name = cfg.hub_model_name
    if hub_name and cfg.hf_user:
        trainer.model.push_to_hub(hub_name)
        tokenizer.push_to_hub(hub_name)

    return trainer.model, tokenizer, test, output_dir
