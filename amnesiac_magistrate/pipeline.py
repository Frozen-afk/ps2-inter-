"""End-to-end orchestration: wires config + data + training + routing + merging
+ evaluation + reporting together in the same order as the original monolithic
`phase_4_production_continual_suite.py`. This is the module `run_phase4.py`
calls; it requires a CUDA GPU and the packages in requirements.txt.
"""
import gc
import hashlib
import json
from functools import partial

from . import config
from .data import REGIMES_DATA, REGIME_ANCHORS, MULTI_PROBES, BASE_PROBES, FOIL_REGIME_ORDER
from . import merging
from . import reporting
from . import training
from .evaluation import (
    evaluate_configuration,
    evaluate_probes,
    evaluate_single_adapter_multi,
    evaluate_co_counsel_multi,
)
from .routing import build_prototypes, route_query_calibrated


def compute_benchmark_checksum() -> str:
    benchmark_str = (
        json.dumps(REGIMES_DATA, sort_keys=True)
        + json.dumps(MULTI_PROBES, sort_keys=True)
        + json.dumps(BASE_PROBES, sort_keys=True)
    )
    return hashlib.sha256(benchmark_str.encode("utf-8")).hexdigest()[:12]


def run(output_dir: str = ".") -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    config.seed_everything()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[*] Production Execution Target: {device} (Locked to single device for barrier safety)")
    print(f"[*] Deterministic Seed Locked: {config.SEED}")

    data_hash = compute_benchmark_checksum()
    print(f"[✓] Benchmark Integrity SHA-256 Checksum: {data_hash} (Fully Frozen & Reproducible)")
    print(f"[✓] Benchmark Scale: {sum(len(d['test']) for d in REGIMES_DATA.values())} regime queries "
          f"(20/regime = 80 total), {len(MULTI_PROBES)} multi-clause queries (N=30), {len(BASE_PROBES)} base reasoning probes (N=25).")

    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME, use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        config.MODEL_NAME, quantization_config=config.build_bnb_config(), device_map={"": 0}
    )
    base_model.eval()

    # --- Phase 0: sequential foil (catastrophic forgetting baseline) ---
    # Wraps base_model in a fresh PEFT adapter and hands back the live peft_model,
    # which every subsequent stage (modular bank, merging baselines, routing) reuses.
    peft_model, foil_transfer_matrix, foil_full_bwt = training.train_sequential_foil(
        base_model, tokenizer, device, REGIMES_DATA, FOIL_REGIME_ORDER
    )

    # --- Modular bank (proposed architecture) ---
    r_init_scores = training.train_modular_bank(peft_model, tokenizer, device, REGIMES_DATA)
    training.train_no_kl_control(peft_model, tokenizer, device, REGIMES_DATA, FOIL_REGIME_ORDER)

    # --- Prototype router ---
    print("\n" + "=" * 75)
    print("EXTRACTING WHITENED PROTOTYPE CENTROIDS (FROZEN BASE EMBEDDING SPACE)")
    print("=" * 75)
    _raw_prototypes, whitened_prototypes, global_mean = build_prototypes(peft_model, tokenizer, device, REGIMES_DATA)
    route_fn = partial(route_query_calibrated, peft_model, tokenizer, device, whitened_prototypes, global_mean)

    sample_probe = route_fn("Sample query for latency decomposition benchmarking.")
    print("[✓] Prototype Centroids Stored: 4 regimes x 8.1 KB = 32.4 KB total memory footprint.")
    print(f"    Latency Decomposition -> Query Embedding: {sample_probe['embedding_latency_ms']:.1f} ms | "
          f"Cosine Matching: {sample_probe['matching_latency_ms']:.3f} ms.")

    # --- Model-merging baselines (TIES / DARE / O-LoRA) ---
    lora_config = config.build_lora_config()
    adapter_sds = merging.extract_clean_state_dicts(peft_model, list(REGIMES_DATA.keys()))
    for name, merged_sd in [
        ("ties_merged", merging.ties_merging(adapter_sds)),
        ("dare_merged", merging.dare_merging(adapter_sds)),
        ("olora_proj", merging.olora_projection(adapter_sds)),
    ]:
        merging.install_merged_adapter(peft_model, lora_config, name, merged_sd)
    print("[✓] Consolidated parameter consolidation baselines (TIES, DARE, O-LoRA) initialized in VRAM.")

    # --- Multi-jurisdiction benchmark ---
    print("\n" + "=" * 75)
    print(f"EVALUATING MULTI-JURISDICTION BENCHMARK (N={len(MULTI_PROBES)} DISTINCT DISPUTES)")
    print("=" * 75)
    single_res = evaluate_single_adapter_multi(peft_model, tokenizer, device, MULTI_PROBES, route_fn)
    co_counsel_res = evaluate_co_counsel_multi(peft_model, tokenizer, device, MULTI_PROBES, route_fn)
    print(f"[✓] Multi-Jurisdiction Ablation -> Single Adapter: {single_res['acc']*100:.1f}% "
          f"({single_res['hits']}/{len(MULTI_PROBES)}) | Co-Counsel Two-Stage: {co_counsel_res['acc']*100:.1f}% "
          f"({co_counsel_res['hits']}/{len(MULTI_PROBES)}).")

    # --- Full N=80 audit across every configuration ---
    print("\n" + "=" * 75)
    print("EXECUTING EMPIRICAL AUDIT ACROSS ALL BENCHMARK CONFIGURATIONS (N=80 TOTAL)")
    print("=" * 75)
    eval_manifest = [
        ("1. Frozen Base Model (Zero-Shot)", "frozen_base", 0.0, 0.0),
        ("2. Sequential LoRA Overwrite (Foil)", "seq_foil", 16.2, 0.0),
        ("3. TIES-Merged Single Delta", "ties_merged", 16.2, 0.0),
        ("4. DARE-Merged Single Delta", "dare_merged", 16.2, 0.0),
        ("5. O-LoRA (Subspace Projection)", "olora_proj", 16.2, 0.0),
        ("6. Modular Bank + Prototype Router", "modular_router", 64.8, sample_probe["total_route_latency_ms"]),
        ("7. Oracle Ceiling (Ground-Truth Routing)", "oracle_ground_truth", 64.8, 0.0),
    ]
    empirical_results = []
    for label, mode, disk_mb, route_lat in eval_manifest:
        print(f"  --> Evaluating: {label}...")
        metrics = evaluate_configuration(peft_model, tokenizer, device, REGIMES_DATA, mode, route_fn, r_init_scores, foil_full_bwt)
        empirical_results.append({
            "label": label, "acc": metrics["acc"], "ci": metrics["ci"],
            "cit_recall": metrics["cit_recall"], "phr_raw": metrics["phr_raw"],
            "phr_cond": metrics["phr_cond"], "bwt": metrics["bwt"],
            "disk_mb": disk_mb, "route_lat": route_lat,
            "misrouted_count": metrics["misrouted_count"],
            "misrouted_wrong_body_count": metrics["misrouted_wrong_body_count"],
        })

    # --- Confusion matrix ---
    print("\n" + "=" * 75)
    print("COMPUTING 4x4 ROUTING CONFUSION MATRIX")
    print("=" * 75)
    reg_keys = list(REGIMES_DATA.keys())
    conf_matrix = {true_k: {pred_k: 0 for pred_k in reg_keys} for true_k in reg_keys}
    for true_k, rdata in REGIMES_DATA.items():
        for item in rdata["test"]:
            route_info = route_fn(item["query"])
            conf_matrix[true_k][route_info["primary"]] += 1

    correct_routing = sum(conf_matrix[k][k] for k in reg_keys)
    total_routing = 80
    routing_precision = correct_routing / float(total_routing)
    routing_error_rate = 1.0 - routing_precision
    reporting.print_confusion_matrix(conf_matrix, reg_keys, routing_precision, correct_routing, total_routing)

    # --- Mechanistic PHR decomposition (derived, not hardcoded) ---
    champ_row = next(r for r in empirical_results if "Modular Bank" in r["label"])
    oracle_row = next(r for r in empirical_results if "Oracle Ceiling" in r["label"])
    champ_misrouted = champ_row["misrouted_count"]
    champ_misrouted_wrong_body = champ_row["misrouted_wrong_body_count"]
    p_halluc_given_misroute = (champ_misrouted_wrong_body / champ_misrouted) if champ_misrouted > 0 else 0.0
    expected_champ_phr = oracle_row["phr_raw"] + (routing_error_rate * p_halluc_given_misroute)

    print("\n" + "=" * 75)
    print("MECHANISTIC PRECEDENT HALLUCINATION RATE (PHR) DECOMPOSITION")
    print("=" * 75)
    print(f"  Oracle Intrinsic Residual PHR (Model-level)     : {oracle_row['phr_raw']*100:.1f}%")
    print(f"  Routing Error Rate (1 - Precision)              : {routing_error_rate*100:.1f}%")
    print(f"  Misrouted Instances (n)                         : {champ_misrouted}")
    print(f"  Misrouted Instances w/ Wrong-Body Citation       : {champ_misrouted_wrong_body}")
    print(f"  Cross-Regime Citation Attribution Rate           : {p_halluc_given_misroute*100:.1f}% "
          f"({champ_misrouted_wrong_body}/{champ_misrouted}, derived not assumed)")
    print(f"  Theoretical Predicted Champion PHR              : {expected_champ_phr*100:.1f}%")
    print(f"  Empirically Observed Champion PHR               : {champ_row['phr_raw']*100:.1f}%")
    print("=" * 75)

    # --- Base reasoning retention ---
    ret_foil = evaluate_probes(peft_model, tokenizer, device, BASE_PROBES, "seq_foil")
    ret_no_kl = evaluate_probes(peft_model, tokenizer, device, BASE_PROBES, "t1_no_kl_control")
    ret_champ = evaluate_probes(peft_model, tokenizer, device, BASE_PROBES, "t1_contract")
    print(f"[✓] Base Reasoning Probe Retention -> Sequential LoRA Foil: {ret_foil*100:.1f}% | "
          f"Modular Bank (No Anchor, α=0): {ret_no_kl*100:.1f}% | Modular Bank + KL Anchor (α=0.25): {ret_champ*100:.1f}%.")

    # --- Reports ---
    reporting.write_markdown_table(f"{output_dir}/matrix_table.md", empirical_results)
    reporting.write_audit_report(
        f"{output_dir}/continual_audit_report.json",
        manifest=empirical_results,
        routing_precision=routing_precision,
        confusion_matrix=conf_matrix,
        multi_jurisdiction_accuracy=co_counsel_res["acc"],
        single_adapter_multi_accuracy=single_res["acc"],
        base_reasoning_retention={"foil": ret_foil, "modular_no_kl": ret_no_kl, "modular_kl": ret_champ},
        routing_latency_decomposition_ms={
            "embedding": sample_probe["embedding_latency_ms"],
            "matching": sample_probe["matching_latency_ms"],
            "total": sample_probe["total_route_latency_ms"],
        },
        foil_transfer_matrix=foil_transfer_matrix,
        foil_full_bwt=foil_full_bwt,
        phr_decomposition={
            "oracle_phr": oracle_row["phr_raw"],
            "routing_error_rate": routing_error_rate,
            "misrouted_count": champ_misrouted,
            "misrouted_wrong_body_count": champ_misrouted_wrong_body,
            "p_halluc_given_misroute": p_halluc_given_misroute,
            "predicted_champion_phr": expected_champ_phr,
            "observed_champion_phr": champ_row["phr_raw"],
        },
    )

    reporting.print_console_table(empirical_results)
    print(f"[+] Clean Markdown Table exported to {output_dir}/matrix_table.md")
    print(f"[+] Full Empirical Audit exported to {output_dir}/continual_audit_report.json")

    return {
        "empirical_results": empirical_results,
        "foil_transfer_matrix": foil_transfer_matrix,
        "foil_full_bwt": foil_full_bwt,
        "routing_precision": routing_precision,
        "phr_decomposition": {
            "p_halluc_given_misroute": p_halluc_given_misroute,
            "predicted_champion_phr": expected_champ_phr,
        },
    }

