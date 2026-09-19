#!/usr/bin/env python3
"""Entry point: runs the full Phase 4 production continual-learning suite.

Requires a CUDA GPU and the packages in requirements.txt (torch, transformers,
peft, bitsandbytes, datasets, accelerate). Not runnable on CPU-only machines in
any reasonable time -- see README.md for Kaggle/Colab setup.

Usage:
    python run_phase4.py [--output-dir DIR]
"""
import argparse

from amnesiac_magistrate.pipeline import run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=".", help="Where to write matrix_table.md and continual_audit_report.json")
    args = parser.parse_args()
    run(output_dir=args.output_dir)


if __name__ == "__main__":
    main()
