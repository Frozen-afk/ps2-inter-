#!/usr/bin/env python3
"""Reproduces the Fisher's exact test cited in the whitepaper (§5.3, §11) for the
sequential-foil vs. Champion precedent-hallucination-rate comparison.

The original whitepaper draft claimed "p < 0.0001" for this comparison without
any test actually computing it. This script performs the real test so the claim
in the final whitepaper (p ≈ 0.14, not significant at N=80) is reproducible
rather than asserted.

Usage:
    python scripts/significance_test.py [path/to/continual_audit_report.json]

With no argument, uses the PHR percentages and N=80 from the most recent
finalized whitepaper run (foil 16.2% -> 13/80, champion 7.5% -> 6/80).
"""
import json
import sys


def phr_to_count(pct: float, n: int = 80) -> int:
    """Recovers the exact hit count from a printed PHR percentage (N=80 denominator)."""
    for k in range(n + 1):
        if abs(round(100 * k / n, 1) - pct) < 1e-9:
            return k
    raise ValueError(f"No integer count out of {n} matches {pct}%")


def run_fisher_exact(foil_hits: int, champ_hits: int, n: int = 80):
    import scipy.stats as stats

    table = [[foil_hits, n - foil_hits], [champ_hits, n - champ_hits]]
    odds, p = stats.fisher_exact(table)
    return p, odds


def main() -> None:
    if len(sys.argv) > 1:
        with open(sys.argv[1]) as f:
            report = json.load(f)
        manifest = {row["label"]: row for row in report["manifest"]}
        foil_row = next(v for k, v in manifest.items() if "Sequential LoRA" in k)
        champ_row = next(v for k, v in manifest.items() if "Modular Bank" in k)
        foil_hits = phr_to_count(round(foil_row["phr_raw"] * 100, 1))
        champ_hits = phr_to_count(round(champ_row["phr_raw"] * 100, 1))
    else:
        # Defaults: the finalized whitepaper run (§4.2): foil PHR=16.2%, champion PHR=7.5%, N=80.
        foil_hits, champ_hits = 13, 6

    p, odds_ratio = run_fisher_exact(foil_hits, champ_hits)
    print(f"Foil hallucinations:     {foil_hits}/80 ({foil_hits/80*100:.1f}%)")
    print(f"Champion hallucinations: {champ_hits}/80 ({champ_hits/80*100:.1f}%)")
    print(f"Fisher's exact test (two-sided): p = {p:.4f}, odds ratio = {odds_ratio:.3f}")
    print("Significant at alpha=0.05:", "yes" if p < 0.05 else "no")


if __name__ == "__main__":
    main()
