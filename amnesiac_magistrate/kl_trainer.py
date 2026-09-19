"""Selective KL-anchored Trainer: penalizes divergence from the frozen base model
specifically on legal-deduction connective tokens, leaving other tokens unconstrained."""
from typing import Iterable

from .config import DEDUCTIVE_CONNECTIVES, KL_ALPHA, KL_TEMP, KL_CONNECTIVE_WEIGHT


def build_connective_token_ids(tokenizer, connectives: Iterable[str] = DEDUCTIVE_CONNECTIVES) -> set:
    ids = set()
    for word in connectives:
        for t in tokenizer.encode(" " + word, add_special_tokens=False):
            ids.add(t)
    return ids


class SelectiveKLLegalTrainer:
    """Mixin-free wrapper factory: returns a Trainer subclass bound to a device
    and a set of connective token ids, so this module has no import-time torch
    dependency and no reliance on globals from the caller."""

    @staticmethod
    def create(device, connective_token_ids: set):
        import torch
        import torch.nn.functional as F
        from transformers import Trainer

        conn_ids_tensor = torch.tensor(list(connective_token_ids), device=device)

        class _SelectiveKLLegalTrainer(Trainer):
            def __init__(self, *args, alpha_kl: float = KL_ALPHA, temp: float = KL_TEMP,
                         connective_weight: float = KL_CONNECTIVE_WEIGHT, **kwargs):
                super().__init__(*args, **kwargs)
                self.alpha_kl = alpha_kl
                self.temp = temp
                self.connective_weight = connective_weight
                self.conn_ids_tensor = conn_ids_tensor

            def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
                labels = inputs.get("labels")
                outputs = model(**inputs)
                ce_loss = outputs.loss

                if self.alpha_kl > 0:
                    with torch.no_grad():
                        with model.disable_adapter():
                            base_outputs = model(**inputs)

                    token_weights = torch.ones_like(labels, dtype=torch.float32, device=labels.device)
                    is_connective = torch.isin(labels, self.conn_ids_tensor)
                    token_weights[is_connective] = self.connective_weight
                    weight_mask = (token_weights * (labels != -100).float()).unsqueeze(-1)

                    p_base = F.softmax(base_outputs.logits / self.temp, dim=-1)
                    log_p_adapt = F.log_softmax(outputs.logits / self.temp, dim=-1)
                    kl_per_token = F.kl_div(log_p_adapt, p_base, reduction="none")
                    masked_kl = (kl_per_token * weight_mask).sum() / weight_mask.sum().clamp(min=1.0)
                    total_loss = ce_loss + (self.alpha_kl * (self.temp ** 2) * masked_kl)
                else:
                    total_loss = ce_loss

                return (total_loss, outputs) if return_outputs else total_loss

        return _SelectiveKLLegalTrainer
