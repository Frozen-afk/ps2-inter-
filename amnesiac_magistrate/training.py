"""The two training pipelines under test: the catastrophic-forgetting sequential
foil (Phase 0), and the modular parameter-isolated adapter bank with the
selective KL anchor (the proposed architecture)."""
import time
from typing import Any, Dict, List, Tuple

from .config import build_training_args, KL_ALPHA, KL_TEMP, KL_CONNECTIVE_WEIGHT
from .datasets import format_dataset
from .kl_trainer import SelectiveKLLegalTrainer, build_connective_token_ids
from .evaluation import evaluate_seq_foil_full_row


def train_sequential_foil(model, tokenizer, device, regimes_data: Dict, foil_regime_order: List[str],
                           adapter_name: str = "seq_foil") -> Tuple[Any, Dict[int, Dict[str, float]], float]:
    """Wraps `model` in a fresh PEFT adapter and trains it sequentially across all
    four regimes with zero historical rehearsal, evaluating the FULL 4-regime test
    suite after every stage. This is the single source of truth for foil training --
    `pipeline.run()` calls this directly rather than duplicating the loop.
    Returns (peft_model, foil_transfer_matrix, foil_full_bwt)."""
    from transformers import Trainer, DataCollatorForSeq2Seq
    from peft import get_peft_model

    print("\n" + "=" * 75)
    print("TRAINING PHASE 0 SEQUENTIAL FOIL (EMPIRICAL OVERWRITE TEST AT N=20 SCALE)")
    print("=" * 75)

    from .config import build_lora_config
    peft_model = get_peft_model(model, build_lora_config(), adapter_name=adapter_name)
    peft_model.set_adapter(adapter_name)

    t_args = build_training_args("./tmp_foil")
    collator = DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8)

    foil_transfer_matrix: Dict[int, Dict[str, float]] = {}

    peft_model.train()
    stage1_train = regimes_data[foil_regime_order[0]]["train"]
    stage1_ds = format_dataset(stage1_train, tokenizer)
    Trainer(model=peft_model, args=t_args, train_dataset=stage1_ds, data_collator=collator).train()

    print("    Evaluating Stage 1 across all 4 regime test sets (80 generations, no interim skip)...")
    foil_transfer_matrix[1] = evaluate_seq_foil_full_row(
        peft_model, tokenizer, device, regimes_data, foil_regime_order, adapter_name, tag="Stage 1 "
    )
    r_1_1 = foil_transfer_matrix[1][foil_regime_order[0]]
    print(f"[✓] Foil Stage 1 Converged: R_{{1,1}} = {r_1_1:.3f} (N=20 evaluated)")

    for stage_idx, stage_name in enumerate(foil_regime_order[1:], start=2):
        peft_model.train()
        peft_model.set_adapter(adapter_name)
        stage_ds = format_dataset(regimes_data[stage_name]["train"], tokenizer)
        Trainer(model=peft_model, args=t_args, train_dataset=stage_ds, data_collator=collator).train()

        print(f"    Evaluating Stage {stage_idx} across all 4 regime test sets (80 generations, no interim skip)...")
        foil_transfer_matrix[stage_idx] = evaluate_seq_foil_full_row(
            peft_model, tokenizer, device, regimes_data, foil_regime_order, adapter_name, tag=f"Stage {stage_idx} "
        )
        print(f"[✓] Foil Sequentially Overwritten on '{stage_name}' (Zero-Replay)")

    print("\n" + "=" * 75)
    print("FULL SEQUENTIAL FOIL CONTINUAL TRANSFER MATRIX (N=20/REGIME, ALL 16 CELLS MEASURED)")
    print("=" * 75)
    print(f"{'':<10} | " + " | ".join(f"Eval {reg.split('_')[0].upper()}" for reg in foil_regime_order))
    for stage_idx in range(1, 5):
        row = foil_transfer_matrix[stage_idx]
        print(f"Stage {stage_idx}:   | " + " | ".join(f"{row[reg]:.3f}" for reg in foil_regime_order))

    foil_full_bwt = sum(
        foil_transfer_matrix[4][reg] - foil_transfer_matrix[stage_idx][reg]
        for stage_idx, reg in enumerate(foil_regime_order[:3], start=1)
    ) / 3
    print(f"Full 3-term BWT = (1/3) * sum(R_4,j - R_j,j) for j in T1,T2,T3 = {foil_full_bwt:+.3f}")
    print("=" * 75)

    return peft_model, foil_transfer_matrix, foil_full_bwt


def train_modular_bank(peft_model, tokenizer, device, regimes_data: Dict) -> Dict[str, float]:
    """Trains one frozen-backbone LoRA adapter per regime, all preceding adapters
    frozen (BWT_param == 0 by construction). Each adapter is trained with the
    Selective KL Anchor. Returns r_init_scores (each regime's own-adapter baseline)."""
    from transformers import Trainer, DataCollatorForSeq2Seq
    from .config import build_lora_config

    print("\n" + "=" * 75)
    print("TRAINING MODULAR ADAPTER BANK WITH SELECTIVE KL ANCHOR (ZERO-REPLAY)")
    print("=" * 75)

    lora_config = build_lora_config()
    collator = DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8)
    conn_ids = build_connective_token_ids(tokenizer)
    KLTrainer = SelectiveKLLegalTrainer.create(device, conn_ids)

    r_init_scores: Dict[str, float] = {}

    for idx, (reg_key, data) in enumerate(regimes_data.items()):
        t_start = time.time()
        peft_model.add_adapter(reg_key, lora_config)
        peft_model.set_adapter(reg_key)
        peft_model.train()

        train_ds = format_dataset(data["train"], tokenizer)
        t_args = build_training_args(f"./tmp_mod_{reg_key}")

        KLTrainer(
            model=peft_model, args=t_args, train_dataset=train_ds, data_collator=collator,
            alpha_kl=KL_ALPHA, temp=KL_TEMP, connective_weight=KL_CONNECTIVE_WEIGHT,
        ).train()

        peft_model.eval()
        full_test = data["test"]
        c_hits, o_hits = 0, 0
        for item in full_test:
            from .datasets import build_prompt
            import torch
            inputs = tokenizer(build_prompt(item["query"]), return_tensors="pt").to(device)
            with torch.no_grad():
                out = peft_model.generate(**inputs, max_new_tokens=110, do_sample=False, pad_token_id=tokenizer.eos_token_id)
            ans = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).lower()
            if any(c.lower() in ans for c in item["cites"]):
                c_hits += 1
            if any(o.lower() in ans for o in item["outcomes"]):
                o_hits += 1
        r_init_scores[reg_key] = 0.5 * ((c_hits / len(full_test)) + (o_hits / len(full_test)))
        print(f"[✓] Stage {idx + 1} Adapted: '{reg_key}' in {time.time() - t_start:.1f}s | "
              f"Baseline R_{{{idx + 1},{idx + 1}}} = {r_init_scores[reg_key]:.3f} (N={len(full_test)})")

    return r_init_scores


def train_no_kl_control(peft_model, tokenizer, device, regimes_data: Dict, foil_regime_order: List[str],
                         control_adapter_name: str = "t1_no_kl_control") -> None:
    """Trains a fifth adapter on T1's data with alpha_kl=0.0, isolating the KL
    anchor's effect on reasoning retention (§7 ablation)."""
    from transformers import Trainer, DataCollatorForSeq2Seq
    from .config import build_lora_config, build_training_args

    lora_config = build_lora_config()
    peft_model.add_adapter(control_adapter_name, lora_config)
    peft_model.set_adapter(control_adapter_name)
    peft_model.train()

    conn_ids = build_connective_token_ids(tokenizer)
    KLTrainer = SelectiveKLLegalTrainer.create(device, conn_ids)

    t1_train_ds = format_dataset(regimes_data[foil_regime_order[0]]["train"], tokenizer)
    KLTrainer(
        model=peft_model,
        args=build_training_args("./tmp_foil"),
        train_dataset=t1_train_ds,
        data_collator=DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8),
        alpha_kl=0.0,
    ).train()
