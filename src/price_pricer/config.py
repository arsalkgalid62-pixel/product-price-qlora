"""Configuration from environment variables."""

import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[2] / ".env")
load_dotenv()


@dataclass
class Settings:
    base_model: str = os.getenv("BASE_MODEL", "meta-llama/Llama-3.2-3B")
    dataset_name: str = os.getenv("DATASET_NAME", "ed-donner/items_prompts_lite")
    hf_token: str | None = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN")
    hf_user: str = os.getenv("HF_USER", "")
    adapter_path: str | None = os.getenv("ADAPTER_PATH")
    hub_model_name: str | None = os.getenv("HUB_MODEL_NAME")

    quant_4bit: bool = os.getenv("QUANT_4BIT", "true").lower() in ("1", "true", "yes")
    epochs: int = int(os.getenv("EPOCHS", "1"))
    batch_size: int = int(os.getenv("BATCH_SIZE", "16"))
    max_sequence_length: int = int(os.getenv("MAX_SEQUENCE_LENGTH", "128"))
    gradient_accumulation_steps: int = int(os.getenv("GRADIENT_ACCUMULATION_STEPS", "1"))
    lora_r: int = int(os.getenv("LORA_R", "32"))
    lora_alpha: int = int(os.getenv("LORA_ALPHA", "64"))
    lora_dropout: float = float(os.getenv("LORA_DROPOUT", "0.1"))
    learning_rate: float = float(os.getenv("LEARNING_RATE", "1e-4"))
    warmup_ratio: float = float(os.getenv("WARMUP_RATIO", "0.01"))
    save_steps: int = int(os.getenv("SAVE_STEPS", "100"))
    log_steps: int = int(os.getenv("LOG_STEPS", "10"))
    eval_size: int = int(os.getenv("EVAL_SIZE", "200"))
    seed: int = int(os.getenv("SEED", "42"))

    target_modules: tuple[str, ...] = (
        "q_proj",
        "v_proj",
        "k_proj",
        "o_proj",
    )

    def default_output_dir(self) -> str:
        run = datetime.now().strftime("%Y-%m-%d_%H.%M.%S-lite")
        return os.getenv("OUTPUT_DIR", f"outputs/price-{run}")


settings = Settings()
