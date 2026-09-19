"""Parameter-consolidation baselines: TIES, DARE, and orthogonal-subspace O-LoRA.
Benchmarked against Modular Parameter Isolation in §9 of the whitepaper -- these
answer "can the quarterly adapters just be merged into one static delta?" (no,
see the whitepaper's revocation-cost argument, independent of the accuracy deltas)."""
from typing import Dict, List


def extract_clean_state_dicts(model, target_adapter_names: List[str]) -> Dict[str, Dict]:
    sds = {}
    for name in target_adapter_names:
        model.set_adapter(name)
        sd = {}
        for k, v in model.named_parameters():
            if f".{name}." in k:
                sd[k.replace(f".{name}.", ".default.")] = v.detach().cpu().clone().float()
        sds[name] = sd
    return sds


def ties_merging(state_dicts: Dict[str, Dict], density: float = 0.5) -> Dict:
    import torch

    names = list(state_dicts.keys())
    ref_keys = list(state_dicts[names[0]].keys())
    merged = {}
    for k in ref_keys:
        stacked = torch.stack([state_dicts[n][k] for n in names], dim=0)
        flat = stacked.reshape(stacked.shape[0], -1)
        k_val = max(1, int(flat.shape[-1] * density))
        thresh = torch.topk(flat.abs(), k_val, dim=-1).values[:, -1].unsqueeze(-1)
        trimmed = stacked * (flat.abs() >= thresh).reshape(stacked.shape)
        sign = torch.sign(trimmed.sum(dim=0))
        sign[sign == 0] = 1.0
        aligned = (torch.sign(trimmed) == sign.unsqueeze(0)) & (trimmed != 0)
        counts = aligned.sum(dim=0).clamp(min=1.0)
        merged[k] = ((trimmed * aligned).sum(dim=0) / counts).half()
    return merged


def dare_merging(state_dicts: Dict[str, Dict], drop_rate: float = 0.4, seed: int = 42) -> Dict:
    import torch

    names = list(state_dicts.keys())
    ref_keys = list(state_dicts[names[0]].keys())
    merged = {}
    scale = 1.0 / (1.0 - drop_rate)
    torch.manual_seed(seed)
    for k in ref_keys:
        stacked = torch.stack([state_dicts[n][k] for n in names], dim=0)
        mask = (torch.rand_like(stacked) > drop_rate).float()
        merged[k] = (stacked * mask * scale).mean(dim=0).half()
    return merged


def olora_projection(state_dicts: Dict[str, Dict]) -> Dict:
    """Orthogonal subspace projection of input LoRA matrices onto historical null spaces."""
    import torch

    names = list(state_dicts.keys())
    ref_keys = list(state_dicts[names[0]].keys())
    projected = {k: torch.zeros_like(state_dicts[names[0]][k]) for k in ref_keys}
    for k in ref_keys:
        if "lora_A" in k:
            basis_span = []
            for n in names:
                mat = state_dicts[n][k].float()
                if len(basis_span) > 0:
                    P = torch.cat(basis_span, dim=0)
                    proj = mat @ P.T @ torch.pinverse(P @ P.T + 1e-6 * torch.eye(P.shape[0])) @ P
                    mat = mat - proj
                basis_span.append(mat)
            projected[k] = torch.stack(basis_span, dim=0).mean(dim=0).half()
        else:
            projected[k] = torch.stack([state_dicts[n][k] for n in names], dim=0).mean(dim=0).half()
    return projected


def install_merged_adapter(model, lora_config, name: str, merged_state_dict: Dict) -> None:
    """Registers a new adapter named `name` on `model` and copies merged weights into it."""
    model.add_adapter(name, lora_config)
    model.set_adapter(name)
    import torch
    with torch.no_grad():
        for k, v in model.named_parameters():
            if f".{name}." in k:
                clean_k = k.replace(f".{name}.", ".default.")
                if clean_k in merged_state_dict:
                    v.copy_(merged_state_dict[clean_k].to(v.device))
