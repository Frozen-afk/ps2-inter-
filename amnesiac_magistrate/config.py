"""Global constants and factory functions for model, quantization, and training config.

Nothing in this module touches the GPU or loads a model — it only builds config
objects. Import torch/transformers/peft lazily inside functions where possible
so this module stays cheap to import for anything that only needs the constants.
"""
import random

SEED = 42
MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
SYSTEM_PROMPT = "You are a high-level legal magistrate. Deduce statutory liabilities with precise citations."

# Generation token budgets. Raised from the original 85/65/90 after observing that
# some training responses run close to 85 tokens, risking truncation of the
# trailing "Outcome: X." line before it's emitted (see README "Design notes").
MAX_NEW_TOKENS_STANDARD = 110
MAX_NEW_TOKENS_COCOUNSEL_STAGE = 85
MAX_NEW_TOKENS_COCOUNSEL_SYNTHESIS = 115

DEDUCTIVE_CONNECTIVES = ["therefore", "because", "under", "held", "liable", "outcome", "statute", "breach", "dutiable"]

# LoRA hyperparameters, identical across the sequential foil and every modular-bank adapter.
LORA_R = 16
LORA_ALPHA = 32
LORA_TARGET_MODULES = ["q_proj", "v_proj", "gate_proj", "up_proj"]
LORA_DROPOUT = 0.05

TRAIN_EPOCHS = 12
TRAIN_LR = 3.5e-4

# Selective KL anchor hyperparameters (modular bank only; the sequential foil never uses this).
KL_ALPHA = 0.25
KL_TEMP = 1.5
KL_CONNECTIVE_WEIGHT = 3.0

# Router calibration
ROUTER_TEMPERATURE = 0.14
ROUTER_PRIMARY_THRESHOLD = 0.70
ROUTER_SECONDARY_THRESHOLD = 0.18


def seed_everything(seed: int = SEED) -> None:
    """Deterministic seeding across Python, PyTorch, and CUDA cuDNN."""
    import torch
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True


def build_bnb_config():
    from transformers import BitsAndBytesConfig
    import torch
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )


def build_lora_config():
    from peft import LoraConfig
    return LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=LORA_TARGET_MODULES,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
    )


def build_training_args(output_dir: str):
    from transformers import TrainingArguments
    return TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        num_train_epochs=TRAIN_EPOCHS,
        learning_rate=TRAIN_LR,
        fp16=True,
        logging_steps=50,
        save_strategy="no",
        report_to="none",
    )
