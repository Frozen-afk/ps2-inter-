"""Renders the comparison table (console + markdown) and the full JSON audit
report. No GPU dependency -- pure formatting over already-computed metrics."""
import json
from typing import Any, Dict, List


def render_markdown_table(empirical_results: List[Dict[str, Any]]) -> str:
    lines = [
        "| Configuration | ACC (95% CI) | Citation Recall | PHR (Cond) | BWT | Disk | Route Latency |",
        "|---|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]
    for row in empirical_results:
        lines.append(
            f"| **{row['label']}** | {row['acc']:.3f} {row['ci']} | {row['cit_recall']:.3f} | "
            f"{row['phr_raw']*100:.1f}% ({row['phr_cond']*100:.1f}%) | {row['bwt']:+.3f} | "
            f"{row['disk_mb']:.1f} MB | {row['route_lat']:.1f} ms |"
        )
    return "\n".join(lines) + "\n"


def print_console_table(empirical_results: List[Dict[str, Any]]) -> None:
    print("\n" + "=" * 125)
    print("RECONCILED CONTINUAL LEARNING COMPARATIVE MATRIX")
    print("=" * 125)
    print(f"{'Configuration':<38} | {'ACC (95% CI)':<18} | {'Citation Recall':<15} | {'PHR (Cond)':<14} | {'BWT':<7} | {'Disk':<8} | {'Route Latency'}")
    print("-" * 125)
    for row in empirical_results:
        phr_str = f"{row['phr_raw']*100:.1f}% ({row['phr_cond']*100:.1f}%)"
        disk_str = f"{row['disk_mb']:.1f} MB"
        lat_str = f"{row['route_lat']:.1f} ms"
        print(f"{row['label']:<38} | {row['acc']:.3f} {row['ci']:<12} | {row['cit_recall']:<15.3f} | {phr_str:<14} | {row['bwt']:<+7.3f} | {disk_str:<8} | {lat_str}")
    print("=" * 125)


def print_confusion_matrix(conf_matrix: Dict[str, Dict[str, int]], reg_keys: List[str],
                            routing_precision: float, correct_routing: int, total_routing: int) -> None:
    print(f"{'Ground Truth':<18} | " + " | ".join([f"{k[:8]:<8}" for k in reg_keys]))
    print("-" * 65)
    for true_k in reg_keys:
        row_str = f"{true_k:<18} | "
        for pred_k in reg_keys:
            row_str += f"{conf_matrix[true_k][pred_k]:<8} | "
        print(row_str)
    print(f"[✓] Empirical Routing Precision: {routing_precision*100:.1f}% ({correct_routing}/{total_routing}) across N={total_routing} unique test instances.")


def write_audit_report(path: str, **audit_fields: Any) -> None:
    with open(path, "w") as f:
        json.dump(audit_fields, f, indent=2)


def write_markdown_table(path: str, empirical_results: List[Dict[str, Any]]) -> None:
    with open(path, "w") as f:
        f.write(render_markdown_table(empirical_results))
