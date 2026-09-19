"""Prompt formatting and tokenized-dataset construction for LoRA fine-tuning."""
from typing import Dict, List

from .config import SYSTEM_PROMPT


def build_prompt(query: str, system_prompt: str = SYSTEM_PROMPT) -> str:
    return f"<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n{query}<|im_end|>\n<|im_start|>assistant\n"


def format_dataset(samples: List[Dict], tokenizer, system_prompt: str = SYSTEM_PROMPT, max_length: int = 256):
    """Builds a masked-label HF Dataset: the prompt tokens are masked to -100,
    only the assistant's response tokens contribute to the training loss."""
    from datasets import Dataset

    input_ids_list, attention_mask_list, labels_list = [], [], []
    for s in samples:
        prompt_text = build_prompt(s["query"], system_prompt)
        full_text = prompt_text + f"{s['response']}<|im_end|>"
        p_tok = tokenizer(prompt_text, truncation=True, max_length=max_length)
        f_tok = tokenizer(full_text, truncation=True, max_length=max_length)
        p_len = len(p_tok["input_ids"])
        inp = f_tok["input_ids"]
        att = f_tok["attention_mask"]
        lbl = [-100] * p_len + inp[p_len:]
        input_ids_list.append(inp)
        attention_mask_list.append(att)
        labels_list.append(lbl)
    return Dataset.from_dict({"input_ids": input_ids_list, "attention_mask": attention_mask_list, "labels": labels_list})
