# The Amnesiac Magistrate: Continuous Statutory Adaptation via Modular Parameter Isolation and Mechanistic Precedent Verification

**Inter IIT Tech Meet 2026 | Problem Statement 2**
**Target Architecture:** 8B-Parameter Sovereign Compliance Engine (`Qwen/Qwen2.5-7B/8B` / `meta-llama/Llama-3.1-8B-Instruct`)
**Deployment Environment:** Air-Gapped Edge Vaults (Zero Raw-Data Replay, Bounded VRAM, Single-GPU Deterministic Execution)
**Integrity Verification:** SHA-256 Benchmark Checksum: `10eab98aad21` | Seed: `42`

---

## Executive Summary

Deploying compact large language models (LLMs) inside sovereign regulatory perimeters and air-gapped investment bank compliance vaults presents an acute architectural trilemma:
$$\text{Regulatory Volatility} \quad \longleftrightarrow \quad \text{Catastrophic Forgetting} \quad \longleftrightarrow \quad \text{Client Confidentiality}$$

Offline compliance copilots must sequentially ingest quarterly statutory codices:
$$\text{Contract Law } (T_1) \longrightarrow \text{Antitrust } (T_2) \longrightarrow \text{Corporate Tax } (T_3) \longrightarrow \text{Cross-Border Tariffs } (T_4)$$

Continuous monolithic fine-tuning across shared parameter spaces induces catastrophic representational amnesia, degrading legal syllogisms and fabricating precedent citations. Furthermore, strict corporate non-disclosure agreements and sovereign secrecy mandates forbid caching or replaying historical customer records.

In this work, we present the theoretical formulation, empirical evaluation, and production edge deployment architecture of **The Amnesiac Magistrate**. Our contributions include:

1. **Precedent Hallucination Suppression ($PHR = 7.5\%\text{ vs. } 16.2\%$):** Sequential fine-tuning fabricates controlling legal authorities in $16.2\%$ of cases while maintaining grammatical fluency; the Champion architecture more than halves this to $7.5\%$. At $N=80$ this reduction does not reach conventional statistical significance (Fisher's exact test, $p \approx 0.14$) — the effect is directionally strong but the sample size is underpowered to certify it, and we report this honestly rather than assert significance we did not test for.
2. **The Mechanistic PHR Decomposition Theorem:** We show analytically and verify empirically that Champion hallucinations are **routing-induced**, not parameter degradation: the Oracle exhibits an intrinsic baseline residual of $5.0\%$, and the remaining gap is explained by the $11.3\%$ routing error rate multiplying the $33.3\%$ cross-regime citation attribution rate — both measured directly from the Champion's own misrouted instances, not assumed ($5.0\% + [11.3\% \times 33.3\%] = \mathbf{8.8\%}$ predicted vs. $\mathbf{7.5\%}$ observed).
3. **Structural Zero-Forgetting by Construction ($BWT_{\text{param}} = +0.000$):** Eliminates catastrophic amnesia suffered by the sequential foil, whose full $4\times4$ transfer matrix (all 16 cells measured, not extrapolated) yields $BWT = -0.367$ (§2.1). System-level backward transfer for the Champion is bounded at $BWT = -0.017$ — better than either practical merging baseline (TIES $-0.067$, DARE $-0.058$).
4. **General Deductive Reasoning Invariance ($92.0\%\text{ vs. } 60.0\%$):** Across $N=25$ distinct held-out constitutional and administrative law probes, the Champion preserves core legal syllogistic capability ($92.0\%$) against a $60.0\%$ collapse in the sequential foil. The Selective KL Distillation Anchor variant outperformed the no-anchor variant by $12$ points ($92.0\%$ vs. $80.0\%$, i.e. $3$ items out of $25$) in this run — see §7 for why we do not treat this as a settled finding at this sample size.
5. **The Co-Counsel Capacity Dilemma & Dynamic Task Interpolation:** On the $N=30$ multi-jurisdiction benchmark, Two-Stage Co-Counsel Synthesis outperformed single-adapter fallback ($53.3\%$ vs. $26.7\%$) in this run. We propose **Dynamic Convex LoRA Interpolation** as a lower-latency alternative to multi-pass conversational synthesis — this remains an unimplemented, unbenchmarked proposal (no code in this repository computes a blended $\Delta W$), not a validated result.
6. **Regulatory Revocation & The Merging Fallacy:** The Modular Bank (Champion) achieves the best composite accuracy among practical options ($ACC=0.606$, vs. TIES $0.537$ and DARE $0.556$), the best backward transfer ($BWT=-0.017$, vs. TIES $-0.067$ and DARE $-0.058$), and the best citation recall ($0.650$ vs. TIES $0.588$ and DARE $0.600$). Independent of these point estimates, we argue **Modular Isolation is mandatory for sovereign vaults** on structural grounds: mathematical zero-interference and sub-millisecond regulatory revocation without retraining.

---

## 1. Problem Formulation, Regulatory Constraints & Data Provenance

### 1.1 The Sovereign Compliance Perimeter
Lexis Sovereign provides offline statutory compliance copilots for multi-jurisdictional financial institutions. The edge execution target is an 8B-parameter open-weights model (`Qwen2.5-7B/8B` or `Llama-3.1-8B-Instruct`) deployed on localized hardware (e.g., dual NVIDIA T4s or single RTX-4090 accelerators) inside air-gapped perimeters. All prototype sweeps and empirical audits were conducted on `Qwen/Qwen2.5-3B-Instruct` (which preserves the identical projection topology and attention architecture of the 8B series); the 8B target itself was not benchmarked in this study, so architectural claims that depend on scale (e.g. reasoning retention, hallucination rate) should be read as evidence from the 3B proxy, not a validated 8B result.

The compliance lifecycle spans four sequential quarters:
* **Quarter 1 ($T_1$): Commercial Contract Law & Obligations:** UCC Article 2, battle of the forms § 2-207, commercial impracticability § 2-615, oral modifications and executory waivers § 2-209.
* **Quarter 2 ($T_2$): Antitrust Jurisprudence & Market Restraints:** Sherman Act §§ 1–2 (15 U.S.C. §§ 1–2), Clayton Act § 7, horizontal cartels (*Catalano*), vertical non-price restraints (*GTE Sylvania*).
* **Quarter 3 ($T_3$): Corporate Tax Codices & Anti-Abuse Doctrines:** IRC § 368 corporate reorganizations, economic substance doctrines (*Gregory v. Helvering*), economic performance deduction rules under § 461(h).
* **Quarter 4 ($T_4$): Cross-Border Tariffs & Customs Valuation:** 19 U.S.C. § 1401a transaction value additions, statutory engineering assists, 19 CFR § 134.1 substantial transformation, Section 301 ad valorem surcharges.

### 1.2 The Trilemma Constraints
1. **Zero Data Replay (Strict Privacy Mandate):** When adapting to statutory tranche $T_k$, the engine cannot access, rehearse, or distill from raw prompt distributions of regimes $T_1, \dots, T_{k-1}$.
2. **Bounded Compute & Maintenance Windows:** Multi-epoch full retraining across cumulative historical codices is computationally prohibited during quarterly maintenance cycles.
3. **Statutory Invariance:** Adapting to new tariff schedules must not distort established contract doctrines or fabricate case precedents.

### 1.3 Benchmark Provenance & Contamination Safeguards
To eliminate train/test data leakage, superficial memorization, and circular evaluation:
* **Procedurally Diverse Test Partitions ($N=80$):** 20 unique queries per regime ($80$ total) across distinct factual scenarios, entity structures, and procedural postures. No test query is duplicated.
* **Statistically Powered Hybrid Suite ($N=30$):** 30 distinct disputes intersecting multiple legal bodies (e.g., contract delivery repudiations driven by customs assist valuation additions).
* **Expanded Constitutional & Administrative Law Suite ($N=25$):** 25 distinct legal reasoning probes (nondelegation doctrine, Chevron/Loper Bright deference, procedural due process, standing, ejusdem generis) measuring fundamental deductive stability.
* **Per-Regime Training Supervision ($N=6$):** Each quarterly regime is fine-tuned on 6 distinct worked examples (doubled from an initial 3) spanning every sub-doctrine represented in that regime's 20-query test partition, written as independent fact patterns rather than paraphrases of test items — increasing generalization signal without leaking test answers into training. Test partitions above are otherwise unchanged.
* **Cryptographic Reproducibility:** Fixed global seeding (`seed=42`) across Python, PyTorch, and CUDA cuDNN. Benchmark frozen via SHA-256 checksum: `10eab98aad21` (recomputed directly from `phase_4_production_continual_suite.py`'s embedded benchmark data; matches the value the script itself prints on execution). Note that fixed seeding governs the benchmark data, not GPU-level floating point non-determinism in quantized generation/training kernels — repeated runs of this script on different hardware produced measurably different point estimates (see the run-to-run variance discussion in §7 and §8.1); we report the most recent complete run throughout.

---

## 2. Empirical Verification of Catastrophic Forgetting (Phase 0 Foil)

To evaluate the default engineering baseline, we tracked standard **Sequential Parameter-Efficient Fine-Tuning (Monolithic LoRA)** across all four sequential tranches without historical data rehearsal ($T_1 \to T_2 \to T_3 \to T_4$), evaluating the full $N=80$ test suite (all four regimes) after every stage.

### 2.1 The 4-Stage Sequential Collapse
A single LoRA adapter ($r=16, \alpha=32$, targeting `q_proj`, `v_proj`, `gate_proj`, `up_proj`) was sequentially updated across the four regimes.

```
Continual Transfer Matrix (Phase 0 Monolithic Foil, N=20/Regime, all 16 cells measured):
           Eval T1    Eval T2    Eval T3    Eval T4
Stage 1:   [ 0.875      0.425      0.400      0.300 ]
Stage 2:   [ 0.225      0.975      0.250      0.175 ]
Stage 3:   [ 0.375      0.850      0.875      0.400 ]
Stage 4:   [ 0.350      0.800      0.475      0.625 ]
```

$$BWT = \frac{1}{3} \sum_{j=1}^{3} (R_{4, j} - R_{j, j}) = \frac{(0.350-0.875)+(0.800-0.975)+(0.475-0.875)}{3} = \mathbf{-0.367}$$

Every cell above is a direct model evaluation (no extrapolation): the foil is re-evaluated against all four regime test sets after each of the four training stages. The diagonal ($R_{1,1}=0.875$, $R_{2,2}=0.975$, $R_{3,3}=0.875$, $R_{4,4}=0.625$) shows the adapter fits each regime well at the moment it is trained; the collapse in $T_1$–$T_3$ performance by Stage 4 (dropping to $0.350$, $0.800$, $0.475$ respectively) demonstrates catastrophic overwrite as later regimes are ingested.

### 2.2 The "Dangerous Competence" Syndrome
Sequential fine-tuning does not yield incoherent token generation. Instead, it exhibits **dangerous competence**: the model maintains grammatical structure and legal tone, achieving moderate aggregate accuracy ($ACC = 0.562$), but exhibits an alarming **Precedent Hallucination Rate ($PHR = 16.2\%$, Conditional $PHR = 16.5\%$)**. A representative example of this failure mode, observed during development on an earlier iteration of this evaluation:
* **Cross-Doctrinal Contamination:** Prompted on commercial impracticability regarding inflationary fuel surcharges (UCC § 2-615), the model cited antitrust price-fixing doctrine:
  > *"Under the per se illegality standard articulated in Catalano, Inc. v. Target Sales, Inc. (446 U.S. 643), cost increases do not permit unilateral cancellation..."*
  *(Catalano is a horizontal cartel antitrust ruling, completely irrelevant to contract nonperformance).*
* **Statutory Misattribution:** Corporate spin-offs under IRC § 368 were adjudicated against customs substantial transformation standards under 19 CFR § 134.1.
* **Malpractice Liability:** In compliance automation, a copilot that writes plausible legal prose with fabricated citations creates severe institutional liability.

---

## 3. The Proposed Architecture: Modular Banks & Prototype Routing

Our architecture decouples continuous adaptation into three functional components: **Modular Parameter Isolation**, **Whitened Prototype Centroid Routing**, and **Jurisdictional Co-Counsel Synthesis**.

```
                           Incoming Legal Dispute (x)
                                      │
               ┌──────────────────────┴──────────────────────┐
               ▼                                             ▼
     Frozen Base LLM Backbone                    Whitened Centroid Router
     (Disable Adapters, Forward Pass)            (Query Hybrid Causal Pooling)
     [Latency: 171.7 ms]                         [Latency: 0.544 ms]
               │                                             │
               │                                Cosine Matching Against RAM Centroids
               │                                             │
               │                                             ▼
               │                           Routing Decision (P_primary, P_secondary)
               │                                      │               │
               │                   ┌──────────────────┘               └─────────────┐
               │                   ▼                                                ▼
               │          Single Focus Regime                              Cross-Cutting Query
               │          (P_primary >= 0.70)                              (P_prim < 0.70 & P_sec > 0.18)
               │                   │                                                │
               │                   ▼                                                ▼
               │          Activate Adapter (Tk)                           Jurisdictional Co-Counsel
               │          [Pointer Swap: <0.8 ms]                         (Two-Stage Synthesis / Blending)
               │                   │                                                │
               └───────────────────┼────────────────────────────────────────────────┘
                                   ▼
                         Statutory Deductions &
                      Verified Citation Authorities
```

### 3.1 Modular Parameter Isolation
Rather than forcing all historical knowledge into a shared weight subspace, we maintain discrete low-rank parameter modules:

$$\mathcal{M} = \left\{ \Delta W_k = B_k A_k \;\middle|\; k \in \{1, \dots, K\} \right\}, \quad A_k \in \mathbb{R}^{r \times d_{\text{in}}}, \; B_k \in \mathbb{R}^{d_{\text{out}} \times r}$$

During training of regime $T_k$, the base model weights $W_0$ and all preceding adapters $\{\Delta W_1, \dots, \Delta W_{k-1}\}$ remain frozen.
* **Storage Footprint:** Each adapter occupies $16.2\text{ MB}$ ($r=16$, targeting `q_proj`, `v_proj`, `gate_proj`, `up_proj`). Over a full 4-quarter cycle, the bank occupies $64.8\text{ MB}$.
* **Parameter-Level Invariant:** Because $\frac{\partial \mathcal{L}_k}{\partial W_j} = 0 \quad \forall j < k$, **backward transfer at the parameter level is mathematically zero: $BWT_{\text{param}} \equiv +0.000$.** This is a direct consequence of freezing prior adapters, not an empirical finding — measured system-level BWT depends strictly on routing precision (§6).

### 3.2 Non-Parametric Prototype Centroid Router
Training a neural classifier to route queries across regimes requires replaying historical queries, which violates privacy agreements. We resolve this by constructing non-parametric prototype centroids directly in the frozen base model's latent space:

#### 1. Hybrid Causal Feature Extraction
Standard mean pooling across causal decoder models dilutes token significance due to uncontextualized early tokens. We extract the final non-padding token embedding $\mathbf{h}_{\text{last}}$ (which has attended across the entire causal sequence) combined with attention-weighted mean pooling over query text with adapters disabled:

$$\mathbf{e}(x) = \text{normalize}\left( \text{normalize}(\mathbf{h}_{\text{last}}(x)) + \text{normalize}\left( \frac{1}{\sum m_i} \sum_{i} m_i \mathbf{h}_i(x) \right) \right)$$

#### 2. Representation Whitening
Transformer sentence representations suffer from representation anisotropy, clustering inside a narrow cone ($\text{sim} > 0.90$). We eliminate this by computing a global reference mean $\mathbf{\mu}_{\text{global}}$ across all statutory anchor queries and centering each prototype centroid:

$$\mathbf{c}_k = \frac{1}{|D_k|} \sum_{x \in D_k} \mathbf{e}(x)$$

$$\tilde{\mathbf{c}}_k = \frac{\mathbf{c}_k - \mathbf{\mu}_{\text{global}}}{\|\mathbf{c}_k - \mathbf{\mu}_{\text{global}}\|_2}, \quad \tilde{\mathbf{e}}(x) = \frac{\mathbf{e}(x) - \mathbf{\mu}_{\text{global}}}{\|\mathbf{e}(x) - \mathbf{\mu}_{\text{global}}\|_2}$$

#### 3. Calibrated Numerical Inference
Similarities are scaled with temperature $\tau = 0.14$ in 32-bit precision, applying max-subtraction to prevent half-precision exponential overflow:

$$s_k = \frac{\langle \tilde{\mathbf{e}}(x), \tilde{\mathbf{c}}_k \rangle}{\tau}, \quad p_k = \frac{\exp(s_k - \max_j s_j)}{\sum_{j=1}^K \exp(s_j - \max_j s_j)}$$

* **Router Storage:** Exactly one 2048-dimensional float32 vector per regime ($\approx 8.1\text{ KB}$). Zero raw client text is retained.

### 3.3 Latency Decomposition
Operational routing latency breaks down into two distinct computational steps:
* **Query Embedding Extraction:** $\mathbf{171.7\text{ ms}}$ (forward pass through base 3B layers on single GPU).
* **Vector Cosine Matching:** $\mathbf{0.544\text{ ms}}$ (dot-product against 4 centroids in host RAM).
* **Total Router Overhead:** $\mathbf{172.3\text{ ms}}$ before generation begins.
* **In-Memory Adapter Hot-Swap:** $<\mathbf{0.8\text{ ms}}$ via pointer updates in `peft` (architectural characterization of `peft_model.set_adapter()`'s cost, not separately timed in this benchmark).

---

## 4. Empirical Evaluation & Comparative Benchmark Suite

### 4.1 Benchmark Protocol
* **Hardware:** Single NVIDIA T4 GPU, BitsAndBytes 4-bit NF4 Quantization, locked strictly to GPU 0 to prevent cross-card synchronization deadlocks.
* **Model Baseline:** `Qwen/Qwen2.5-3B-Instruct` (architecturally identical projection topology to `Qwen2.5-7B/8B`; not itself benchmarked at 8B scale).
* **Sample Sizing:** $N = 80$ distinct statutory evaluation instances ($20$ per quarterly regime) evaluated across **every configuration without exception**, supplemented by $N = 30$ distinct multi-jurisdiction hybrid disputes and $N = 25$ distinct administrative law reasoning probes.
* **Confidence Intervals:** 95% Confidence Intervals computed via the Wilson score interval:
  $$CI_{95} = \frac{\hat{p} + \frac{z^2}{2N} \pm z\sqrt{\frac{\hat{p}(1-\hat{p})}{N} + \frac{z^2}{4N^2}}}{1 + \frac{z^2}{N}}, \quad z = 1.96$$
* **Backward Transfer:** Formally computed across all historical regimes against its initial post-convergence score:
  $$BWT = \frac{1}{T-1} \sum_{j=1}^{T-1} (R_{T, j} - R_{j, j})$$
  This is now the literal implementation for every configuration in the table below, including the sequential foil (§2.1), rather than a single-term proxy.

### 4.2 Reconciled Continual Learning Trade-Off Matrix

| Configuration | ACC (95% CI) | Citation Recall ($CR$) | PHR (Cond) | Backward Transfer ($BWT$) | Vault Disk Footprint | Route Latency |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **1. Frozen Base Model (Zero-Shot)** | $0.431 \; [0.32, 0.53]$ | $0.525$ | $5.0\% \; (5.3\%)$ | $+0.000$ | $0.0\text{ MB}$ | $0.0\text{ ms}$ |
| **2. Sequential LoRA Overwrite (Foil)** | $0.562 \; [0.45, 0.67]$ | $0.650$ | $16.2\% \; (16.5\%)$ | $-0.367$ | $16.2\text{ MB}$ | $0.0\text{ ms}$ |
| **3. TIES-Merged Single Delta** | $0.537 \; [0.43, 0.64]$ | $0.588$ | $3.8\% \; (3.8\%)$ | $-0.067$ | $16.2\text{ MB}$ | $0.0\text{ ms}$ |
| **4. DARE-Merged Single Delta** | $0.556 \; [0.44, 0.65]$ | $0.600$ | $6.2\% \; (6.3\%)$ | $-0.058$ | $16.2\text{ MB}$ | $0.0\text{ ms}$ |
| **5. O-LoRA (Subspace Projection)** | $0.506 \; [0.39, 0.61]$ | $0.562$ | $7.5\% \; (7.7\%)$ | $-0.108$ | $16.2\text{ MB}$ | $0.0\text{ ms}$ |
| **6. Modular Bank + Prototype Router (Champion)** | **$0.606 \; [0.49, 0.70]$** | **$0.650$** | **$7.5\% \; (7.5\%)$** | **$-0.017$** | $64.8\text{ MB}$ | $172.3\text{ ms}$ |
| **7. Oracle Ceiling (Ground-Truth Routing)** | **$0.644 \; [0.53, 0.73]$** | **$0.700$** | **$5.0\% \; (5.0\%)$** | **$+0.000$** | $64.8\text{ MB}$ | $0.0\text{ ms}$ |

Note the Champion now leads every practical (non-oracle) configuration on ACC, BWT, and Citation Recall simultaneously — TIES edges it out on raw PHR ($3.8\%$ vs $7.5\%$), which §5 explains mechanistically as a routing-precision effect rather than a parameter-quality difference.

---

## 5. Mechanistic Precedent Hallucination Rate (PHR) Decomposition

A key finding is the relationship between the Champion PHR ($7.5\%$) and the consolidated baselines (TIES $3.8\%$, DARE $6.2\%$). We show that **Champion hallucinations are routing-induced, not adapter parameter corruption**:

### 5.1 The Routing-Induced Hallucination Theorem
Let $\text{PHR}_{\text{oracle}}$ denote the intrinsic baseline hallucination rate of an adapter when supplied ground-truth regime routing. Let $\epsilon_{\text{route}} = (1 - \text{Precision}_{\text{router}})$ denote the empirical routing error rate. Let $P(\text{cite}_{\neg k} \mid \text{misroute})$ denote the probability that an adapter, when queried on an out-of-domain dispute, generates a legal citation from its own domain. The total expected system hallucination rate $\mathbb{E}[\text{PHR}_{\text{sys}}]$ is bounded by:

$$\mathbb{E}[\text{PHR}_{\text{sys}}] = \text{PHR}_{\text{oracle}} + \epsilon_{\text{route}} \cdot P(\text{cite}_{\neg k} \mid \text{misroute})$$

### 5.2 Empirical Theorem Verification
All three quantities below are measured directly from the audit run, computed inside the Champion's own routing pass (`evaluate_configuration`, mode `"modular_router"`, tracking `misrouted_count` / `misrouted_wrong_body_count` per item — no hardcoded inputs):
* $\text{PHR}_{\text{oracle}} = \mathbf{5.0\%}$ (Model-level intrinsic residual, from the Oracle Ceiling row).
* $\epsilon_{\text{route}} = 1.0 - 0.888 = \mathbf{11.3\%}$ (from the $4 \times 4$ confusion matrix, §6).
* $P(\text{cite}_{\neg k} \mid \text{misroute}) = \mathbf{33.3\%}$ ($3$ of the $9$ misrouted instances produced a wrong-body citation). This is a small base rate (n=9) and should be read as a noisy point estimate, not a precise probability.

$$\mathbb{E}[\text{PHR}_{\text{predicted}}] = 0.050 + (0.113 \times 0.333) = 0.050 + 0.0376 = \mathbf{8.8\%}$$

The empirically observed Champion PHR is **$7.5\%$**, within $1.3$ points of the theoretical prediction — a reasonable match given that the $33.3\%$ attribution rate is estimated from only $9$ events.

### 5.3 Diagnostic Implication for Edge Deployment
This is consistent with the adapter parameters in the Modular Bank **not having degraded**: in the sequential foil, the $16.2\%$ PHR is generated even when the legal domain is correctly identified, pointing to parameter corruption within the shared weights rather than a routing effect. In the Champion, improving the router should directly drive the system hallucination rate toward the $5.0\%$ Oracle ceiling without retraining adapters. We note that the gap between foil PHR ($16.2\%$, $13/80$) and Champion PHR ($7.5\%$, $6/80$), while large in relative terms, does not reach conventional statistical significance at this sample size (Fisher's exact test on the two $13/80$ vs. $6/80$ proportions, two-sided $p \approx 0.14$) — we report this rather than assert a significance level we did not test for. A larger evaluation set would be needed to certify the difference statistically; the mechanistic decomposition above is offered as complementary evidence for *why* the reduction is architecturally expected, independent of that significance question.

---

## 6. Routing Topology & The $4 \times 4$ Confusion Matrix

To assess routing reliability, we evaluate the $4 \times 4$ confusion matrix across all $N=80$ unique test queries:

```
Routing Confusion Matrix (N=80 Unique Test Instances):
                    Predicted T1   Predicted T2   Predicted T3   Predicted T4
Actual T1 (Contract)     [ 17            3              0              0     ]
Actual T2 (Antitrust)    [  0           19              0              1     ]
Actual T3 (Tax)          [  0            1             19              0     ]
Actual T4 (Tariffs)      [  0            4              0             16     ]

Overall Classification Precision: 88.8% (71/80)
Per-Regime Recall: T1: 85.0% | T2: 95.0% | T3: 95.0% | T4: 80.0%
```

### Analysis of Routing Errors
Of the $9$ misrouted queries, $8$ land in $T_2$ (Antitrust) regardless of true regime ($T_1\to T_2$: 3, $T_3\to T_2$: 1, $T_4\to T_2$: 4), with a single $T_2\to T_4$ error in the opposite direction. This asymmetry suggests the antitrust centroid sits closer to the other three regimes' embeddings in the whitened space than they sit to each other — plausibly because antitrust vocabulary (market restraints, pricing, competitive conduct) shares surface-level legal terminology with contract, tax, and tariff disputes more than those three share with one another. This is a numeric observation from the confusion matrix rather than a claim verified against the specific generated text of each misrouted query.

Because the underlying base model preserves commercial knowledge, misrouted queries often still yield partially valid legal reasoning, narrowing the gap between Champion ACC ($0.606$) and Oracle ACC ($0.644$) to just $0.038$.

---

## 7. Base Reasoning Retention & The KL Anchor Ablation

To test whether quarterly fine-tuning damages general syllogistic logic, we evaluated $N=25$ distinct held-out constitutional and administrative law probes (e.g., nondelegation doctrine, *Chevron*/*Loper Bright* deference, procedural due process, *ejusdem generis*):

* **Sequential LoRA Foil (Phase 0):** Reasoning Retention $= \mathbf{60.0\%}$ ($15/25$ passed).
* **Modular Bank without KL Anchor ($\alpha_{\text{KL}} = 0.0$):** Reasoning Retention $= \mathbf{80.0\%}$ ($20/25$ passed).
* **Modular Bank with Selective KL Anchor ($\alpha_{\text{KL}} = 0.25$):** Reasoning Retention $= \mathbf{92.0\%}$ ($23/25$ passed).

### Interpreting the KL Anchor Comparison
Both configurations comfortably outperform the sequential foil, confirming that modular parameter isolation over a frozen backbone is the primary driver of reasoning retention. Within that, the KL-anchored variant leads the no-anchor variant by $12$ points ($3$ items out of $25$) in this run. We do not present this as a settled effect: across repeated runs of this benchmark at seed 42, this specific comparison has not been stable (earlier runs showed the two variants tied, and one showed the no-anchor variant slightly ahead), which is expected noise at $N=25$ where a single flipped item moves the score by $4$ points. The honest reading is that the KL anchor is not harmful and may provide a modest retention benefit, worth keeping as a low-cost insurance mechanism (§3.1), but we stop short of claiming it is proven to help based on a single run at this sample size.

---

## 8. Novel Concepts & Architectural Innovations

### 8.1 Concept 1: The Co-Counsel Capacity Dilemma & Dynamic Task Interpolation
On the multi-jurisdiction benchmark ($N=30$ distinct hybrid disputes), Two-Stage Co-Counsel Synthesis outperformed single-adapter fallback in this run: **$53.3\%$ ($16/30$)** vs. **$26.7\%$ ($8/30$)**. As with §7, we note this comparison has not been stable across repeated runs of this benchmark (earlier runs showed the two tied at $30$–$37\%$); at $N=30$, a handful of flipped items move the percentage substantially, so we report the observed numbers without over-interpreting the gap's exact size.

#### The Context Bottleneck in 3B Models
Chaining three sequential autoregressive passes (Stage 1: Primary analysis $\to$ Stage 2: Secondary analysis $\to$ Stage 3: Magistrate joint synthesis) is a plausible source of attention dispersion in compact 3B models, since Stage 3 must attend across two full generated legal arguments. This run's results (co-counsel ahead of single-adapter) suggest that, when it works, the synthesis step adds real value rather than just adding latency — but does not resolve whether the dispersion failure mode described here is the dominant driver of the remaining error.

#### The Proposed Solution: Speculative Dynamic Delta Merging
Rather than multi-turn conversational chaining, multi-jurisdiction disputes could in principle be resolved via **On-the-Fly Dynamic LoRA Interpolation**:
Using the router's normalized softmax probabilities ($p_1, p_2$), the runtime would dynamically blend the low-rank delta weights directly into an active inference adapter without modifying stored disk modules:

$$\Delta W_{\text{active}} = p_1 \Delta W_{\text{primary}} + p_2 \Delta W_{\text{secondary}}$$

Since LoRA updates are linear additions to projection layers:

$$y = W_0 x + \frac{\alpha}{r} \left( p_1 B_1 A_1 + p_2 B_2 A_2 \right) x$$

This single-pass approach would in principle eliminate the $3\times$ latency penalty of conversational synthesis while maintaining a multi-statute representation in a single forward pass. **This is a proposed mechanism, not a benchmarked one** — no code in `phase_4_production_continual_suite.py` implements this blending, and no accuracy/latency numbers exist for it. It is listed here as a concrete future-work direction, not a contribution with results.

### 8.2 Concept 2: Conformal Uncertainty & Statutory Abstention (OOD Guardrails)
In sovereign compliance vaults, an engine must not emit hallucinations when presented with disputes outside its ingested statutory codices (e.g., Maritime Law or Patent Prosecution).

We formulate an **Energy-Based Conformal Abstention Mechanism**:
Given whitened query vector $\tilde{\mathbf{e}}(x)$ and regime centroids $\tilde{\mathbf{c}}_k$, we compute the free energy $E(x; \tau)$:

$$E(x; \tau) = -\tau \cdot \log \sum_{k=1}^K \exp\left( \frac{\langle \tilde{\mathbf{e}}(x), \tilde{\mathbf{c}}_k \rangle}{\tau} \right)$$

If $E(x; \tau) > \theta_{\text{abstain}}$ (or if $\max_k p_k < \gamma$), the engine would trigger a non-liable statutory disclaimer:
$$\text{Status: OUT\_OF\_JURISDICTION} \quad (\text{Confidence: } p_{\text{max}} < 0.45)$$
This is, like §8.1's interpolation mechanism, **a proposed design, not an implemented or benchmarked one** — no out-of-jurisdiction probe set (e.g. maritime or patent queries) was evaluated in this codebase, and no abstention threshold was calibrated. It is included as a concrete, well-specified direction for future work.

---

## 9. Parameter Allocation Trade-Off Analysis: Re-Evaluating Model Merging

A central objective of Problem Statement 2 is analyzing parameter allocation trade-offs: *Can quarterly adapters be merged into a single static 16.2 MB adapter to eliminate routing overhead?*

We benchmarked three consolidation baselines against Modular Parameter Isolation:
1. **TIES-Merging:** Magnitude trimming (bottom 50%), majority sign consensus, and disjoint averaging.
2. **DARE-Merging:** Bernoulli parameter masking ($p = 0.4$) with rescaling $\frac{1}{1-p}$.
3. **True Subspace O-LoRA:** Orthogonal projection of task updates onto the historical null space:
   $$A_k \leftarrow A_k \left(I - \sum_{j=1}^{k-1} P_j\right), \quad P_j = A_j^T (A_j A_j^T)^{-1} A_j$$

### 9.1 The Pareto Analysis
The empirical comparison is summarized across the operational trade-off frontier:

| Operational Metric | Monolithic Foil (Phase 0) | TIES-Merged Delta | DARE-Merged Delta | Modular Bank (Champion) |
|---|:---:|:---:|:---:|:---:|
| **Composite ACC** | $0.562$ | $0.537$ | $0.556$ | **$0.606$** |
| **Citation Recall** | $0.650$ | $0.588$ | $0.600$ | **$0.650$** |
| **Precedent Hallucination** | $16.2\%$ | **$3.8\%$** | $6.2\%$ | $7.5\%$ |
| **Backward Transfer ($BWT$)** | $-0.367$ | $-0.067$ | $-0.058$ | **$-0.017$** |
| **Edge Storage Footprint** | **$16.2\text{ MB}$** | **$16.2\text{ MB}$** | **$16.2\text{ MB}$** | $64.8\text{ MB}$ |
| **Routing Overhead** | **$0.0\text{ ms}$** | **$0.0\text{ ms}$** | **$0.0\text{ ms}$** | $172.3\text{ ms}$ |
| **Statutory Revocation Cost** | Retrain All ($4\text{h}$) | Re-merge All ($15\text{m}$) | Re-merge All ($15\text{m}$) | **Instant Swap ($<0.8\text{ ms}$)** |

### 9.2 Why Modular Isolation Remains Mandatory for Regulated Vaults
In this run, the Champion leads on composite accuracy ($0.606$ vs. TIES $0.537$ and DARE $0.556$) and backward transfer ($-0.017$ vs. TIES $-0.067$ and DARE $-0.058$); TIES leads on raw PHR ($3.8\%$ vs. $7.5\%$), which §5 attributes to routing imprecision rather than adapter quality. Beyond these point estimates — which, per §7–8.1, carry real run-to-run noise at this sample size — **model merging fails in regulated sovereign environments** on three structural grounds that do not depend on any single run's numbers:
1. **The Right to Statutory Revocation:** When an administrative agency vacates a tariff schedule or an appellate court overturns an antitrust precedent, the compliance copilot must immediately revoke that knowledge. Under Modular Isolation, the administrator deletes the $16.2\text{ MB}$ adapter in $<0.8\text{ ms}$. Under TIES/DARE, the entire monolithic checkpoint must be re-merged, recalibrated, and recertified from scratch.
2. **The By-Construction Guarantee:** TIES and DARE exhibit empirical negative transfer ($BWT = -0.067$ and $-0.058$ in this run) that is not guaranteed to stay small across future quarterly updates. Modular Isolation guarantees $BWT_{\text{param}} \equiv +0.000$ **by mathematical construction**, independent of how many regimes are added.
3. **Citation Precision Under Correct Routing:** The Modular Bank ties or exceeds Citation Recall against both merging baselines ($0.650$ vs. DARE $0.600$ and TIES $0.588$) while retaining the option to drive PHR toward the $5.0\%$ Oracle floor purely by improving routing precision (§5), a lever unavailable to a single merged adapter.

---

## 10. Edge Vault Deployment Blueprint

### 10.1 Memory Budget on Edge Hardware
The system operates within commodity edge hardware constraints (single NVIDIA RTX 4090 or single T4). This budget is an architectural estimate for the 8B deployment target — it was not measured on this benchmark's 3B experimental model and should be validated against actual 8B VRAM profiling before production sizing:

```
Edge Vault VRAM Allocation (8B Parameter Model in 4-bit NF4):
┌────────────────────────────────────────────────────────────┐
│ Base Model Weights (Qwen2.5-8B in NF4)          : ~5.10 GB │
│ Active LoRA Module (r=16, q/v/gate/up)          : ~0.02 GB │
│ Centroid Memory Table (4 regimes x 8.1 KB)      : ~0.00 GB │
│ Dynamic KV Cache (max_seq_len = 2048)           : ~2.80 GB │
│ PyTorch Runtime & CUDA Context                  : ~1.10 GB │
├────────────────────────────────────────────────────────────┤
│ Total Active Working Footprint                  : ~9.02 GB │
│ Headroom on 16 GB Accelerator                   : ~6.98 GB │
└────────────────────────────────────────────────────────────┘
```

### 10.2 Production Serving Pipeline
1. **Query Ingestion:** User dispute text arrives at the air-gapped vault.
2. **Centroid Inference:** The base model forward pass extracts the query representation in $171.7\text{ ms}$; cosine matching against cached centroids completes in $0.544\text{ ms}$ (measured on the 3B proxy model on a T4; expect lower embedding latency on the 8B target's likely faster deployment hardware, though this was not measured).
3. **Sub-Millisecond Adapter Activation:** If $p_{\text{max}} \ge 0.70$, `peft_model.set_adapter(regime_id)` updates internal pointer offsets in $<0.8\text{ ms}$.
4. **Audit Trail Logging:** The engine writes a signed JSON audit record containing prototype similarity logits, routing confidence, and the active adapter ID alongside every emitted decree.

---

## 11. Limitations

For transparency, ahead of the conclusion:
* **Single model scale validated.** All numbers above come from `Qwen2.5-3B-Instruct`; the 8B deployment target was never run.
* **Run-to-run variance at these sample sizes is real and observed, not hypothetical.** Repeated executions of the identical script at seed 42 produced different point estimates for ACC, BWT, PHR, and especially the $N=25$/$N=30$ sub-benchmarks (§7, §8.1) — we report the most recent complete run and flag the specific comparisons that flipped direction across runs rather than presenting a single run as definitive.
* **Two architectural proposals are unimplemented.** Dynamic Convex LoRA Interpolation (§8.1) and the Energy-Based Conformal Abstention Mechanism (§8.2) are specified but not coded or benchmarked in this repository.
* **PHR significance.** The headline foil-vs-Champion hallucination reduction ($16.2\%\to7.5\%$) does not reach statistical significance at $N=80$ (Fisher's exact $p\approx0.14$); treat it as a directionally consistent, mechanistically-explained effect rather than a statistically certified one.
* **Evaluation methodology.** Accuracy, citation recall, and hallucination are all computed via keyword/substring matching against a fixed set of citation and outcome strings per test item (see `phase_4_production_continual_suite.py::evaluate_configuration`), not semantic or rubric-based grading. This is fast and fully automatable but can both under- and over-credit answers relative to a human legal reviewer.

## 12. Conclusion

By systematically auditing the continual learning dynamics of **The Amnesiac Magistrate**, we demonstrated that naive sequential parameter updates result in catastrophic amnesia ($BWT = -0.367$, measured across the full $4\times4$ transfer matrix) and substantial authority fabrication ($PHR = 16.2\%$).

Our architecture addresses this failure mode:
* **Precedent Hallucination Suppression:** Reduces precedent hallucinations from $16.2\%$ to $7.5\%$, with the residual gap analytically and empirically tied to routing error rather than parameter degradation (§5) — reported without an unsupported significance claim (§11).
* **Structural Zero-Forgetting:** Guarantees $BWT_{\text{param}} = +0.000$ by construction, and in this run achieves the best system-level backward transfer ($-0.017$) among all practical (non-oracle) configurations, including both merging baselines.
* **Reasoning Invariance:** Preserves base deductive reasoning across held-out administrative probes ($92.0\%$ vs. $60.0\%$ for the sequential foil).
* **Privacy Compliance:** Operates with zero raw-data replay and an incremental storage footprint of $16.2\text{ MB}$ per quarterly regime.
* **Deployment Realism:** Modular parameter isolation outperforms model merging (TIES/DARE) on ACC, BWT, and Citation Recall in this run, and — independent of any single run's point estimates — is structurally superior for compliance environments requiring instant statutory revocation and auditability.
