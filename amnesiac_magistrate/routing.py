"""Non-parametric prototype-centroid router: hybrid causal pooling, whitening,
and temperature-calibrated cosine routing over the frozen base model's latent space.
Zero raw client text is retained -- only one centroid vector per regime.
"""
import time
from typing import Any, Dict, List, Tuple

from .config import ROUTER_TEMPERATURE
from .data import REGIME_ANCHORS


def embed_query_vector(model, tokenizer, device, query_text: str):
    """Extracts a representation through the frozen base backbone with hybrid causal pooling.
    Always runs with adapters disabled, regardless of which adapter is currently active."""
    import torch
    import torch.nn.functional as F

    inputs = tokenizer(query_text, return_tensors="pt", truncation=True, max_length=128).to(device)
    with torch.no_grad():
        with model.disable_adapter():
            outputs = model(inputs["input_ids"], attention_mask=inputs["attention_mask"], output_hidden_states=True)
            hidden = outputs.hidden_states[-1].float()
            mask = inputs["attention_mask"].to(hidden.device)
            last_idx = (mask.sum(dim=1) - 1).long()
            last_token_emb = hidden[torch.arange(hidden.size(0), device=hidden.device), last_idx]
            sum_hidden = (hidden * mask.unsqueeze(-1).float()).sum(dim=1)
            mean_emb = sum_hidden / mask.sum(dim=1).clamp(min=1e-8).unsqueeze(-1)
            combined = F.normalize(last_token_emb, p=2, dim=-1) + F.normalize(mean_emb, p=2, dim=-1)
            return F.normalize(combined, p=2, dim=-1)


def build_prototypes(model, tokenizer, device, regimes_data: Dict) -> Tuple[Dict, Dict, Any]:
    """Builds whitened per-regime prototype centroids from each regime's training
    queries plus its topic anchor strings. Returns (raw_prototypes, whitened_prototypes, global_mean)."""
    import torch
    import torch.nn.functional as F

    raw_prototypes = {}
    all_query_vectors = []
    for reg_key, data in regimes_data.items():
        corpus_texts = [item["query"] for item in data["train"]] + REGIME_ANCHORS[reg_key]
        vectors = [embed_query_vector(model, tokenizer, device, text) for text in corpus_texts]
        centroid = torch.cat(vectors, dim=0).mean(dim=0, keepdim=True)
        raw_prototypes[reg_key] = F.normalize(centroid, p=2, dim=-1)
        all_query_vectors.extend(vectors)

    global_mean = torch.cat(all_query_vectors, dim=0).mean(dim=0, keepdim=True)
    whitened_prototypes = {k: F.normalize(v - global_mean, p=2, dim=-1) for k, v in raw_prototypes.items()}
    return raw_prototypes, whitened_prototypes, global_mean


def route_query_calibrated(model, tokenizer, device, whitened_prototypes: Dict, global_mean,
                            query_text: str, tau: float = ROUTER_TEMPERATURE) -> Dict[str, Any]:
    import torch
    import torch.nn.functional as F

    t0 = time.perf_counter()
    q_vec = embed_query_vector(model, tokenizer, device, query_text)
    t_emb = time.perf_counter()
    q_centered = F.normalize(q_vec - global_mean, p=2, dim=-1)
    similarities = {k: torch.sum(q_centered * proto).item() for k, proto in whitened_prototypes.items()}
    t_sim = time.perf_counter()

    sim_tensor = torch.tensor(list(similarities.values()), dtype=torch.float32)
    scaled = (sim_tensor / tau) - torch.max(sim_tensor / tau)
    probs = torch.softmax(scaled, dim=0).tolist()
    prob_dict = {k: probs[i] for i, k in enumerate(similarities.keys())}
    ranked = sorted(prob_dict.items(), key=lambda x: x[1], reverse=True)
    return {
        "primary": ranked[0][0], "primary_conf": ranked[0][1],
        "secondary": ranked[1][0], "secondary_conf": ranked[1][1],
        "is_multi_clause": (ranked[0][1] < 0.70) and (ranked[1][1] > 0.18),
        "embedding_latency_ms": (t_emb - t0) * 1000.0,
        "matching_latency_ms": (t_sim - t_emb) * 1000.0,
        "total_route_latency_ms": (t_sim - t0) * 1000.0,
    }
