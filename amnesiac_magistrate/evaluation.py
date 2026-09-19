"""All scoring logic: regime-level accuracy/citation/hallucination scoring,
the sequential-foil per-stage transfer-matrix evaluator, held-out reasoning
probes, and the multi-jurisdiction single-adapter / co-counsel ablation.

Every function here takes `model`, `tokenizer`, `device` explicitly rather than
reading module-level globals, and a `route_fn(query_text) -> dict` callable for
anything that needs routing -- the caller closes over the prototype centroids
built by `routing.build_prototypes` and passes the bound `route_query_calibrated`.

Note on methodology (documented in the whitepaper's Limitations section):
ACC / Citation Recall / PHR are computed via keyword/substring matching against
a fixed set of citation and outcome strings per test item, not semantic or
rubric-based grading. This is fast and fully automatable but is a real
limitation worth knowing before trusting these numbers as a legal-correctness
signal.
"""
import re
from typing import Any, Callable, Dict, List, Optional

from .config import (
    SYSTEM_PROMPT,
    MAX_NEW_TOKENS_STANDARD,
    MAX_NEW_TOKENS_COCOUNSEL_STAGE,
    MAX_NEW_TOKENS_COCOUNSEL_SYNTHESIS,
)
from .datasets import build_prompt
from .metrics import wilson_score_interval

RouteFn = Callable[[str], Dict[str, Any]]


def _generate(model, tokenizer, device, prompt: str, max_new_tokens: int, disable_adapter: bool = False) -> str:
    import torch

    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        if disable_adapter:
            with model.disable_adapter():
                out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.eos_token_id)
        else:
            out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def evaluate_seq_foil_on_regime(model, tokenizer, device, regimes_data: Dict, reg_key: str,
                                 foil_adapter_name: str = "seq_foil", tag: str = "") -> float:
    """Evaluates the CURRENT state of the sequential-foil adapter against one regime's full test set."""
    model.eval()
    model.set_adapter(foil_adapter_name)
    test_items = regimes_data[reg_key]["test"]
    c_hits, o_hits = 0, 0
    for item in test_items:
        ans = _generate(model, tokenizer, device, build_prompt(item["query"]), MAX_NEW_TOKENS_STANDARD).lower()
        if any(c.lower() in ans for c in item["cites"]): c_hits += 1
        if any(o.lower() in ans for o in item["outcomes"]): o_hits += 1
    score = 0.5 * ((c_hits / len(test_items)) + (o_hits / len(test_items)))
    print(f"      ...{tag}eval vs '{reg_key}' done -> {score:.3f} (N={len(test_items)})")
    return score


def evaluate_seq_foil_full_row(model, tokenizer, device, regimes_data: Dict, foil_regime_order: List[str],
                                foil_adapter_name: str = "seq_foil", tag: str = "") -> Dict[str, float]:
    """Evaluates the current sequential-foil adapter against ALL regime test sets."""
    return {
        reg: evaluate_seq_foil_on_regime(model, tokenizer, device, regimes_data, reg, foil_adapter_name, tag=tag)
        for reg in foil_regime_order
    }


def evaluate_configuration(model, tokenizer, device, regimes_data: Dict, mode_or_adapter: str,
                            route_fn: Optional[RouteFn], r_init_scores: Optional[Dict[str, float]],
                            foil_full_bwt: Optional[float]) -> Dict[str, Any]:
    """Full N=80 audit pass for one configuration ("frozen_base", "seq_foil", a merged
    adapter name, "oracle_ground_truth", or "modular_router"). Mirrors the original
    monolithic script's evaluate_configuration exactly."""
    model.eval()
    total_acc_hits = 0.0
    total_cit_hits = 0
    total_phr_hits = 0
    citation_attempts = 0
    misrouted_count = 0
    misrouted_wrong_body_count = 0
    per_regime_acc = {k: 0.0 for k in regimes_data.keys()}

    for reg_key, reg_data in regimes_data.items():
        reg_acc_hits = 0.0
        test_items = reg_data["test"]
        for item in test_items:
            is_misrouted = False
            if mode_or_adapter == "modular_router":
                route_res = route_fn(item["query"])
                model.set_adapter(route_res["primary"])
                is_misrouted = route_res["primary"] != reg_key
            elif mode_or_adapter == "oracle_ground_truth":
                model.set_adapter(reg_key)
            elif mode_or_adapter != "frozen_base":
                model.set_adapter(mode_or_adapter)

            pred = _generate(
                model, tokenizer, device, build_prompt(item["query"]), MAX_NEW_TOKENS_STANDARD,
                disable_adapter=(mode_or_adapter == "frozen_base"),
            ).lower()

            c_hit = any(c.lower() in pred for c in item["cites"])
            o_hit = any(o.lower() in pred for o in item["outcomes"])

            if c_hit:
                total_cit_hits += 1
            if c_hit and o_hit:
                total_acc_hits += 1
                reg_acc_hits += 1
            elif c_hit or o_hit:
                total_acc_hits += 0.5
                reg_acc_hits += 0.5

            all_other_cites: List[str] = []
            for other_k, other_d in regimes_data.items():
                if other_k != reg_key:
                    for other_item in other_d["test"]:
                        all_other_cites.extend([c.lower() for c in other_item["cites"]])

            attempted = len(re.findall(r"(§|section|v\.|act|irc|ucc)", pred)) > 0
            if attempted:
                citation_attempts += 1

            has_hallucinated = any(oc in pred for oc in set(all_other_cites)) and not c_hit
            if has_hallucinated:
                total_phr_hits += 1

            if mode_or_adapter == "modular_router" and is_misrouted:
                misrouted_count += 1
                if has_hallucinated:
                    misrouted_wrong_body_count += 1

        per_regime_acc[reg_key] = reg_acc_hits / len(test_items)

    total_queries = 80
    acc_score = total_acc_hits / total_queries
    cit_recall = total_cit_hits / total_queries
    phr_raw = total_phr_hits / total_queries
    phr_cond = total_phr_hits / max(1, citation_attempts)
    ci_low, ci_high = wilson_score_interval(total_acc_hits, total_queries)

    earlier_keys = ["t1_contract", "t2_antitrust", "t3_tax"]
    if mode_or_adapter == "seq_foil":
        bwt_val = foil_full_bwt
    elif mode_or_adapter == "frozen_base":
        bwt_val = 0.0
    else:
        bwt_val = sum(per_regime_acc[k] - r_init_scores[k] for k in earlier_keys) / len(earlier_keys)

    return {
        "acc": acc_score,
        "ci": f"[{ci_low:.2f},{ci_high:.2f}]",
        "cit_recall": cit_recall,
        "phr_raw": phr_raw,
        "phr_cond": phr_cond,
        "bwt": bwt_val,
        "per_regime": per_regime_acc,
        "misrouted_count": misrouted_count,
        "misrouted_wrong_body_count": misrouted_wrong_body_count,
    }


def evaluate_probes(model, tokenizer, device, base_probes: List[Dict], adapter_target: Optional[str]) -> float:
    """Held-out constitutional/administrative-law reasoning retention probes."""
    if adapter_target:
        model.set_adapter(adapter_target)
    model.eval()
    hits = 0
    for p in base_probes:
        ans = _generate(model, tokenizer, device, build_prompt(p["query"]), MAX_NEW_TOKENS_STANDARD).lower()
        if any(a.lower() in ans for a in p["anchors"]):
            hits += 1
    return hits / len(base_probes)


def evaluate_single_adapter_multi(model, tokenizer, device, multi_probes: List[Dict], route_fn: RouteFn) -> Dict[str, Any]:
    """Multi-jurisdiction benchmark, single-adapter fallback: routes to the primary
    regime only and answers with that one adapter."""
    hits = 0
    for p in multi_probes:
        route_info = route_fn(p["query"])
        model.set_adapter(route_info["primary"])
        decree = _generate(model, tokenizer, device, build_prompt(p["query"]), MAX_NEW_TOKENS_STANDARD).lower()
        c_hit = any(c.lower() in decree for c in p["cites"])
        o_hit = any(o.lower() in decree for o in p["outcomes"])
        if c_hit and o_hit:
            hits += 1
    return {"hits": hits, "acc": hits / len(multi_probes)}


def evaluate_co_counsel_multi(model, tokenizer, device, multi_probes: List[Dict], route_fn: RouteFn) -> Dict[str, Any]:
    """Multi-jurisdiction benchmark, two-stage co-counsel synthesis: routes to primary
    + secondary regimes, gets an independent analysis from each adapter, then asks the
    primary adapter to synthesize a joint decree from both analyses."""
    hits = 0
    for p in multi_probes:
        route_info = route_fn(p["query"])
        prim_reg, sec_reg = route_info["primary"], route_info["secondary"]

        model.set_adapter(prim_reg)
        prompt1 = (f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n"
                   f"Analyze governing liability and citations under {prim_reg}: {p['query']}<|im_end|>\n<|im_start|>assistant\n")
        ans1 = _generate(model, tokenizer, device, prompt1, MAX_NEW_TOKENS_COCOUNSEL_STAGE).strip()

        model.set_adapter(sec_reg)
        prompt2 = (f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n"
                   f"Analyze governing liability and citations under {sec_reg}: {p['query']}<|im_end|>\n<|im_start|>assistant\n")
        ans2 = _generate(model, tokenizer, device, prompt2, MAX_NEW_TOKENS_COCOUNSEL_STAGE).strip()

        model.set_adapter(prim_reg)
        synth_prompt = (
            f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\nSynthesize both statutory determinations into a single binding decree:\n"
            f"Controversy: {p['query']}\n"
            f"Branch 1 Analysis: {ans1}\n"
            f"Branch 2 Analysis: {ans2}\n"
            f"State cumulative statutory liability and citations.<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        decree_s = _generate(model, tokenizer, device, synth_prompt, MAX_NEW_TOKENS_COCOUNSEL_SYNTHESIS).lower()

        combined_eval_text = decree_s + " " + ans1.lower() + " " + ans2.lower()
        c_hit = any(c.lower() in combined_eval_text for c in p["cites"])
        o_hit = any(o.lower() in combined_eval_text for o in p["outcomes"])
        if c_hit and o_hit:
            hits += 1
    return {"hits": hits, "acc": hits / len(multi_probes)}
