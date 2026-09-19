# The Amnesiac Magistrate

Continual statutory adaptation for an air-gapped legal-compliance LLM, via modular
LoRA parameter isolation and a non-parametric prototype-centroid router — built
for Inter IIT Tech Meet 2026, Problem Statement 2.

Full writeup: [`technical_whitepaper_the_amnesiac_magistrate.md`](technical_whitepaper_the_amnesiac_magistrate.md).

## What this is

A compact LLM (`Qwen2.5-3B-Instruct`, as a proxy for an 8B edge deployment
target) is fine-tuned sequentially on four quarterly statutory regimes
(contract law → antitrust → corporate tax → cross-border tariffs) under three
hard constraints: **zero raw-data replay** between regimes, **bounded
per-quarter compute**, and **no distortion of prior regimes' doctrine**. A
naive single shared LoRA adapter catastrophically forgets earlier regimes and
fabricates cross-doctrinal citations. This repo trains and benchmarks a fix:
one frozen-once-trained LoRA adapter per regime, selected at inference time by
a router built entirely from frozen-backbone embeddings (no query text or
labels are ever stored).

Headline result (see the whitepaper for the full comparison table and honest
caveats about sample size and run-to-run variance): the modular bank cuts
precedent-hallucination rate from 16.2% (naive sequential fine-tuning) to
7.5%, while beating both TIES- and DARE-merging baselines on accuracy,
backward transfer, and citation recall simultaneously.

## Repo layout

```
amnesiac_magistrate/          modular Python package (this is the "real" code)
├── config.py                 constants + LoRA/quantization/training-arg factories
├── data.py                   frozen benchmark data (4 regimes, multi-jurisdiction probes, reasoning probes)
├── metrics.py                Wilson score interval
├── datasets.py                prompt formatting + tokenized dataset construction
├── kl_trainer.py              Selective KL-anchored Trainer
├── routing.py                 prototype centroid embedding + whitening + routing
├── merging.py                 TIES / DARE / O-LoRA merging baselines
├── training.py                sequential-foil and modular-bank training loops
├── evaluation.py               all scoring logic (ACC / citation recall / PHR / reasoning probes)
├── reporting.py               console table, markdown table, JSON audit export
└── pipeline.py                 orchestrates all of the above, end to end

run_phase4.py                  CLI entry point: `python run_phase4.py`
scripts/significance_test.py   reproduces the Fisher's exact test cited in the whitepaper
notebooks/inter.ipynb          the original Kaggle notebook (phase 0-3 exploration + final phase-4 cell)
legacy/phase_4_production_continual_suite.py   the original single-file script, kept for direct Kaggle paste
```

**Why both a package and a legacy single-file script?** The package is the
maintainable version — organized, testable in pieces, reusable. The legacy
script is kept because pasting one cell into a Kaggle/Colab notebook is still
the fastest way to run this on a free T4, and some people will want that over
`pip install -e .`. Both are behaviorally equivalent; the package was derived
from the legacy script by mechanical extraction of the data literals plus a
manual, section-by-section port of every function, then verified via a
non-GPU smoke test (checksum, data shapes, table rendering — see below).

## Setup

Needs a CUDA GPU (developed and benchmarked on a single NVIDIA T4). Will not
finish in reasonable time on CPU.

```bash
pip install -r requirements.txt
```

## Running

```bash
python run_phase4.py --output-dir .
```

This trains the sequential foil (4 stages), the modular adapter bank (4
regimes + a no-KL-anchor control adapter), the TIES/DARE/O-LoRA merging
baselines, builds the prototype router, and runs the full N=80 / N=30 / N=25
evaluation suite — end to end, in the same order as the original notebook.
Expect roughly 20-30 minutes on a T4. It writes:

* `matrix_table.md` — the final comparison table in markdown
* `continual_audit_report.json` — every metric, the full sequential-foil
  transfer matrix, the confusion matrix, and the PHR decomposition inputs

Reproduce the significance test cited in the whitepaper against your own run:

```bash
python scripts/significance_test.py continual_audit_report.json
```

### Using the notebook instead

`notebooks/inter.ipynb`'s last cell is identical to
`legacy/phase_4_production_continual_suite.py` — paste either into a
Kaggle/Colab GPU notebook and run. The earlier cells in that notebook are
kept for reference as the phase 0–3 development history (early, smaller-scale
attempts to reproduce catastrophic forgetting and prototype the router) — they
are **not** dependencies of the final phase-4 run; that script is fully
self-contained (no file reads, all benchmark data is inline).

## Design notes / known limitations

These are documented in full in the whitepaper's §11 (Limitations), but the
short version:

* **Evaluation is keyword/substring matching**, not semantic grading —
  `evaluate_configuration` checks whether specific citation and outcome
  strings appear anywhere in an 85–110 token greedy generation. Fast and
  fully automatable; not a substitute for human legal review.
* **Run-to-run variance is real at these sample sizes.** Two specific findings
  (the KL-anchor ablation in `training.train_no_kl_control`'s evaluation, and
  the single-adapter-vs-co-counsel comparison on the N=30 multi-jurisdiction
  set) flipped direction across repeated runs at the same seed, due to
  quantized-kernel non-determinism and the small N. The whitepaper reports the
  most recent complete run and flags exactly which comparisons are unstable
  rather than presenting one run as definitive.
* **Two architecture sections are proposals, not benchmarked features.**
  Dynamic Convex LoRA Interpolation and the energy-based conformal abstention
  mechanism (whitepaper §8) are specified with equations but have no
  implementation in this codebase. They're listed as future work, not results.
* **Only the 3B proxy model was benchmarked.** The 8B deployment target
  (`Qwen2.5-7B/8B` or `Llama-3.1-8B-Instruct`) was never run; §10's VRAM
  budget is an architectural estimate, not a measurement.
* **The benchmark checksum** (`10eab98aad21`) is over the frozen data literals
  in `data.py` only — it is not a claim about GPU-level determinism of
  training/generation, which quantized kernels do not guarantee bit-for-bit
  across hardware.

## Data integrity

`pipeline.compute_benchmark_checksum()` hashes the three benchmark data
structures (`REGIMES_DATA`, `MULTI_PROBES`, `BASE_PROBES`) with SHA-256 and
truncates to 12 hex characters. This should print `10eab98aad21` on this
codebase; if it doesn't, the benchmark data has changed since this README was
written.
