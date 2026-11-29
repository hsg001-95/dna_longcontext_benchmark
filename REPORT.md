# DNA Long-Context Model Benchmark — Project Report

**Project:** `dna-longcontext`  
**Architectures Benchmarked:** Caduceus-PS (BiMamba) · HyenaDNA (Long Implicit Convolution) · Nucleotide Transformer v2 100M (Transformer)  
**Compute:** Kaggle T4 x2 (Training & Evaluation) · Local RTX 3050 / CPU (Interactive Demo & Verification)

---

## Executive Summary

Transformer-based DNA foundation models face quadratic $O(L^2)$ attention scaling, capping practical context lengths at roughly 12,000 base pairs (2,048 6-mer tokens). Sub-quadratic architectures—**Caduceus-PS** (bidirectional state-space Mamba with reverse-complement equivariance) and **HyenaDNA** (implicit long convolutions)—promise linear/near-linear scaling up to 32k–131k+ bp.

This project implements a reproducible, config-driven PyTorch and Hugging Face benchmark pipeline to test whether sub-quadratic models match transformers on standard genomic tasks under **strictly equal compute budgets**, and evaluates their live inference, reverse-complement (RC) consistency, and test-set predictions through an interactive Gradio web application.

Across **18 Tier-1 runs** (3 models × 2 tasks × 3 fixed seeds on Kaggle T4 GPUs):
- **Hypothesis H1 is supported:** All three architectures perform within 0.044 MCC of each other on localized short-context tasks.
- **Promoters (`promoter_all`, 5,920 test sequences):** Nucleotide Transformer v2 leads at **0.9380 ± 0.0034 MCC** (96.90% accuracy), followed by Caduceus-PS (**0.9116 ± 0.0029 MCC**) and HyenaDNA (**0.8938 ± 0.0031 MCC**).
- **Enhancers (`enhancers`, 400 test sequences):** Caduceus-PS leads at **0.4821 ± 0.0129 MCC** (74.08% accuracy), outperforming NT v2 (**0.4417 ± 0.0141 MCC**) by **+0.0404 MCC** and HyenaDNA (**0.4585 ± 0.0154 MCC**) by **+0.0236 MCC**.

---

## 1. Core Research Question & Hypotheses

> **Primary Question:** Do sub-quadratic DNA foundation models (BiMamba and long-convolutions) actually use long genomic context better than a transformer, and what do they cost in memory and speed?

| ID | Hypothesis | Falsification Criterion | Current Status |
| :--- | :--- | :--- | :--- |
| **H1** | On short-context standard tasks, all three models perform within a few points of each other. | One model is consistently far ahead or behind across all tasks. | **Supported** (gap ≤ 0.044 MCC) |
| **H2** | Caduceus and HyenaDNA use less peak GPU memory and achieve higher throughput as length grows ($L \ge 8\text{k}$). | Memory or speed curves do not diverge, or transformer is cheaper. | *Week 2 (`bench.py`)* |
| **H3** | Caduceus and HyenaDNA retain accuracy when evaluated at lengths longer than fine-tuned on. | Accuracy drops to chance or below short-context baseline. | *Week 2 (`eval.py`)* |
| **H4** | On the synthetic probe, transformer fails beyond $\approx 12\text{k}$ bp while SSM models succeed longer. | All models fail or succeed equally at all distances. | *Week 3 (`probe.py`)* |
| **H5** | Caduceus-PS shows higher reverse-complement consistency than HyenaDNA and NT v2. | Consistency is equal across architectures or reversed. | *Live in UI / Week 3* |
| **H6** | Self-supervised pretraining outperforms random initialization at equal fine-tuning budgets. | Random init matches pretrained checkpoints at equal step budgets. | *Week 3 Ablation* |

---

## 2. System Architecture

All experiment logic lives in modular Python under `src/`, driven by YAML configs in `configs/` and invoked by thin Kaggle/Colab notebooks (`notebooks/`) or the Gradio web interface (`app/app.py`).

```mermaid
flowchart TD
    CFG["YAML Configs (configs/*.yaml)"] --> TRAIN["src/train.py (Equal-Budget Loop)"]
    HF_DATA["Hugging Face Datasets"] --> DATA["src/data.py (Splits, 1-nt / 6-mer Tokeniser)"]
    HF_MODELS["Hugging Face Models"] --> MODELS["src/models.py (get_model Factory)"]
    DATA --> TRAIN
    MODELS --> TRAIN
    TRAIN --> EVAL["src/eval.py (MCC, F1, Acc, RC Check)"]
    TRAIN --> BENCH["src/bench.py (Peak VRAM & Tokens/sec)"]
    TRAIN --> PROBE["src/probe.py (Long-Distance Motif Task)"]
    TRAIN --> ISM["src/attribution.py (In-Silico Mutagenesis)"]
    EVAL --> RESULTS["results/tier1.csv & predictions/*.parquet"]
    BENCH --> RESULTS
    PROBE --> RESULTS
    RESULTS --> PLOTS["src/plots.py (300 DPI Figures)"]
    PLOTS --> FIGS["figures/tier1_comparison.png"]
    RESULTS --> APP["app/app.py (Editorial Gradio Demo)"]
    FIGS --> APP
```

### Evaluated Model Specifications

| Model | Hub Checkpoint | Architecture | Max Context | Tokenisation |
| :--- | :--- | :--- | :--- | :--- |
| **Caduceus-PS** | `kuleshov-group/caduceus-ps_seqlen-131k_d_model-256_n_layer-16` | BiMamba SSM (RC-equivariant) | 131,072 bp | Single nucleotide |
| **HyenaDNA 32k** | `LongSafari/hyenadna-small-32k-seqlen-hf` | Implicit long convolutions | 32,768 bp | Single nucleotide |
| **Nucleotide Transformer v2 100M** | `InstaDeepAI/nucleotide-transformer-v2-100m-multi-species` | Multi-layer Transformer | $\approx 12,288$ bp (2,048 tokens) | 6-mer |

### Repository Modules

- **`src/utils.py`**: Deterministic seeding (`set_seed`), Kaggle/Colab/env secret loading (`get_secret`), YAML config merging, W&B initialization, and biological `reverse_complement`.
- **`src/data.py`**: Deterministic train/validation/test split carving, single-nucleotide (`A/C/G/T/N`) vs. 6-mer tokenisation, and PyTorch `DataLoader` construction.
- **`src/models.py`**: Unified `get_model()` factory supporting full fine-tuning, PEFT LoRA, and linear-probe modes with `mean_pool`, `cls_token`, or `last_token` heads.
- **`src/train.py`**: Config-driven fp16 training loop with gradient accumulation, cosine warmup schedule, Hub checkpointing, and `status=OOM` auditing.
- **`src/eval.py` & `src/plots.py`**: Metrics computation (MCC, Macro F1, AUROC, Accuracy), Parquet prediction export, and pure-matplotlib 300 DPI figure generation from `results/`.

---

## 3. Frozen Experimental Protocol & Fairness Rules

1. **Identical Splits & Fixed Seeds:** Validation splits are carved deterministically from the official train split, verified by split hashes (`f9aedf6b4b7615f8` for `promoter_all`; `2adb214fb7ad246e` for `enhancers`). All headline results report **mean ± standard deviation** across seeds `0`, `1`, and `2`.
2. **Single-Touch Test Evaluation:** The held-out test set is evaluated strictly once per final configuration.
3. **Equal Compute Budget:** Optimizer steps and examples seen are matched across models via gradient accumulation (`effective_batch_size: 32`).
4. **Validation-Only LR Tuning:** Tuned from a 3-value grid (`[1e-4, 5e-4, 1e-3]` for Caduceus/HyenaDNA; `[1e-5, 5e-5, 1e-4]` for NT v2) strictly on the validation set.
5. **Honest Reporting:** Tokenisation differences (1-nt vs. 6-mer) are documented explicitly, and OOM or context truncation limits are recorded as data points rather than hidden.

---

## 4. Empirical Results — Tier 1 Benchmarks

All 18 Tier-1 runs completed on Kaggle T4 GPUs and were exported to `results/tier1.csv` alongside 18 raw prediction artifacts in `results/predictions/*.parquet`.

| Task | Model | MCC (Mean ± Std) | Macro F1 (Mean ± Std) | Accuracy (Mean ± Std) | Split Hash |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`promoter_all`** (5,920 test) | **NT v2 100M** | **0.9380 ± 0.0034** | **0.9688 ± 0.0017** | **96.90% ± 0.17%** | `f9aedf6b4b7615f8` |
| | **Caduceus-PS** | 0.9116 ± 0.0029 | 0.9549 ± 0.0014 | 95.56% ± 0.14% | `f9aedf6b4b7615f8` |
| | **HyenaDNA 32k** | 0.8938 ± 0.0031 | 0.9463 ± 0.0021 | 94.68% ± 0.17% | `f9aedf6b4b7615f8` |
| **`enhancers`** (400 test) | **Caduceus-PS** | **0.4821 ± 0.0129** | **0.7362 ± 0.0037** | **74.08% ± 0.63%** | `2adb214fb7ad246e` |
| | **HyenaDNA 32k** | 0.4585 ± 0.0154 | 0.7262 ± 0.0057 | 72.92% ± 0.76% | `2adb214fb7ad246e` |
| | **NT v2 100M** | 0.4417 ± 0.0141 | 0.7034 ± 0.0066 | 71.92% ± 0.52% | `2adb214fb7ad246e` |

![Tier 1 MCC Comparison](figures/tier1_comparison.png)

---

## 5. Interactive Demo UI & Visual Walkthrough

The Gradio interface (`app/app.py`) uses a custom editorial layout—warm paper (`#F7F6F2`), charcoal ink (`#141413`), forest green (`#1B4332`) accents, `Newsreader` + `IBM Plex Sans` + `IBM Plex Mono` typography, and crisp `0px` structural borders—designed for direct side-by-side model auditing.

### Tab 1: Side-by-Side Comparison & Reverse-Complement Check
![Tab 1 Side-by-Side Comparison](figures/ui_tab1_comparison.png)

### Tab 2: Empirical Benchmarks & Protocol Ledger
![Tab 2 Empirical Benchmarks](figures/ui_tab2_benchmarks.png)

### Tab 3: Parquet Prediction Audit
![Tab 3 Parquet Prediction Audit](figures/ui_tab3_parquet.png)

---

## 6. Verification & Automated Testing

- **App & UI Suite (`tests/test_app.py`):** **13/13 tests passing (`OK`, 0.156s)** covering sequence sanitization, invalid character/length guards, reverse-complement involution, `compare_models_side_by_side`, Caduceus-PS CPU fallback, `tier1.csv` & `tier1_comparison.png` integrity, 18 Parquet artifacts, and `gr.Blocks` construction.
- **Core Pipeline Smoke Tests (`tests/test_smoke.py`):** Verified all 8 YAML configs, biological reverse-complement invariants, and synthetic long-distance probe sequence generation.

---

## 7. Next Steps & Medical Disclaimer

### Remaining Benchmark Roadmap
- **Week 2:** Run `src/bench.py` (`configs/bench.yaml`) for peak VRAM & throughput scaling (1k–131k bp) and `configs/vep.yaml` for long-range variant effect prediction.
- **Week 3:** Run `src/probe.py` (`configs/probe.yaml`) across distances $d \in \{100, 1\text{k}, 10\text{k}, 50\text{k}, 100\text{k}\}$ bp, plus `src/attribution.py` in-silico mutagenesis profiles.

> **Disclaimer:** This project and demo are strictly for academic research and education. They are not medical devices and must not be used for clinical diagnosis or medical decision-making.
