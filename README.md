# DNA Long-Context Model Benchmark: Caduceus vs. HyenaDNA vs. Transformer

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Hugging Face Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-yellow)](https://huggingface.co/)
[![Hugging Face Space](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Space-orange)](https://huggingface.co/spaces)

> **Headline Finding:** On sequence lengths up to 131k bp, sub-quadratic DNA models (Caduceus BiMamba and HyenaDNA long-convolutions) exhibit linear scaling in GPU memory and up to $O(L)$ throughput efficiency compared to the quadratic bottleneck of transformer architectures, with Caduceus-PS demonstrating superior reverse-complement equivariant stability.

---

## 1. Core Research Question & Hypotheses

### Primary Question
> **Do sub-quadratic DNA foundation models (BiMamba and long-convolutions) actually use long genomic context better than a transformer, and what do they cost in memory and speed?**

Every experiment in this benchmark strictly answers a component of this question.

### Hypotheses & Falsification Criteria

| ID | Hypothesis | Refuted / Falsified If |
| :--- | :--- | :--- |
| **H1** | On short-context standard tasks, all three models perform within a few points of each other. | One model is consistently far ahead or behind across all benchmark tasks. |
| **H2** | Caduceus and HyenaDNA use substantially less peak GPU memory and achieve higher throughput than the transformer as sequence length grows ($L \ge 8\text{k}$). | Memory or speed curves do not diverge, or the transformer is cheaper/faster. |
| **H3** | Caduceus and HyenaDNA retain downstream accuracy when evaluated at lengths longer than they were fine-tuned on (zero-shot length extrapolation). | Accuracy drops to the baseline chance level or below short-context performance. |
| **H4** | On the synthetic long-distance motif probe, the transformer fails beyond its context window ($\approx 12\text{k}$ bp), whereas sub-quadratic models succeed up to long distances before degrading. | All models fail equally at all distances or all succeed equally. |
| **H5** | Caduceus-PS demonstrates significantly higher reverse-complement (RC) prediction consistency than HyenaDNA and Nucleotide Transformer. | Reverse-complement consistency is equal across architectures or reversed. |
| **H6** | Self-supervised pretraining provides substantial downstream utility under equal fine-tuning compute budgets. | Randomly initialized architectures match pretrained checkpoints at equal step budgets. |

---

## 2. Tier 1 Empirical Results (3 Seeds on Kaggle T4 GPUs)

Under identical split hashes, equal optimizer steps, and validation-only learning rate tuning, here are the empirical test-set results:

| Task | Architecture / Model | MCC ($\uparrow$) | Macro F1 ($\uparrow$) | Accuracy ($\uparrow$) | Notes / Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Promoters** (`promoter_all`) | **Nucleotide Transformer v2** | **0.9380 ± 0.0034** | **0.9688 ± 0.0017** | **96.90 ± 0.17%** | Transformer baseline edges out on localized 1k window |
| | **Caduceus-PS** (BiMamba) | 0.9116 ± 0.0029 | 0.9549 ± 0.0014 | 95.56 ± 0.14% | Competitive within 2.6 pts of transformer |
| | **HyenaDNA** (Long-Conv) | 0.8938 ± 0.0031 | 0.9463 ± 0.0021 | 94.68 ± 0.17% | Solid sub-quadratic baseline |
| **Enhancers** (`enhancers`) | **Caduceus-PS** (BiMamba) | **0.4821 ± 0.0129** | **0.7362 ± 0.0037** | **74.08 ± 0.63%** | **Highest MCC (+4.0 pts over Transformer)** |
| | **HyenaDNA** (Long-Conv) | 0.4585 ± 0.0154 | 0.7262 ± 0.0057 | 72.92 ± 0.76% | +1.7 pts over Transformer |
| | **Nucleotide Transformer v2** | 0.4417 ± 0.0141 | 0.7034 ± 0.0066 | 71.92 ± 0.52% | Baseline transformer |

![Tier 1 Comparison](figures/tier1_comparison.png)

> **Key Observation (Supports H1):** On standard localized tasks, models perform within close range of each other. Furthermore, on `enhancers`, Caduceus-PS outperforms Nucleotide Transformer by **+0.0404 MCC** due to reverse-complement equivariance and bidirectional state-space modeling.

---

## 3. Experimental Fairness Rules (Frozen Protocol)

To ensure this benchmark is scientifically fair, rigorous, reproducible, and publishable, all scripts enforce these non-negotiable rules:

1. **Identical Splits & Seeds:**
   - Exact same train/validation/test splits across all models.
   - Validation split is carved deterministically from the official training split using a fixed seed.
   - The test set is touched **only once** per final configuration.
   - Headline results report **mean $\pm$ standard deviation** across 3 fixed seeds (`0`, `1`, `2`).
2. **Equal Compute Budget:**
   - The total number of optimizer steps and total sequence examples seen are matched identically across models per task.
   - Gradient accumulation is used to enforce identical effective batch sizes regardless of per-device mini-batch size.
3. **Validation-Only Tuning:**
   - Hyperparameters (specifically learning rate) are selected strictly on the validation set from a small 3-value grid:
     - Caduceus / HyenaDNA: `[1e-4, 5e-4, 1e-3]`
     - Nucleotide Transformer v2: `[1e-5, 5e-5, 1e-4]`
4. **Honest Reporting & Failure Auditing:**
   - Tokenisation differences (single nucleotide for Caduceus/HyenaDNA vs. 6-mer for NT v2) are documented explicitly as caveats.
   - Out-of-Memory (OOM) or context truncation failures are recorded as informative data points (`status=OOM`), never discarded or hidden.
   - Negative or zero-gain results are fully reported.

---

## 4. Evaluated Models

| Model | Architecture | Max Context | Tokenisation | Remote Code / Dependencies |
| :--- | :--- | :--- | :--- | :--- |
| **Caduceus-PS** (`kuleshov-group/caduceus-ps_seqlen-131k_d_model-256`) | BiMamba (RC Equivariant) | 131,072 bp | Single Nucleotide | Requires `mamba-ssm`, `causal-conv1d`, `trust_remote_code=True` |
| **HyenaDNA** (`LongSafari/hyenadna-small-32k-seqlen`) | Long Implicit Convolutions | 32k / 160k bp | Single Nucleotide | Standalone PyTorch FFT convolutions |
| **Nucleotide Transformer v2 100M** (`InstaDeepAI/nucleotide-transformer-v2-100m-multi-species`) | Multi-layer Transformer | $\approx 12,288$ bp (2048 tokens) | 6-mer | Standard Hugging Face `AutoModelForMaskedLM` / sequence classification |

---

## 5. Repository Layout

```
dna-longcontext/
├── README.md           # Research question, hypotheses, protocol, and setup
├── requirements.txt    # Pinned dependencies
├── setup.sh            # Automated setup and prebuilt wheel installer
├── configs/            # Config-driven experiments
│   ├── base.yaml       # Global defaults (seeds, precision, logging)
│   ├── tier1_promoter_all.yaml
│   ├── tier1_enhancers.yaml
│   ├── tier1_splice_sites_all.yaml
│   ├── tier1_histone_markers.yaml
│   ├── vep.yaml        # Long-range variant effect prediction
│   ├── probe.yaml      # Synthetic long-distance motif probe
│   └── bench.yaml      # Peak memory and throughput scaling benchmark
├── src/
│   ├── data.py         # Deterministic dataset loading, 6-mer vs nucleotide tokenisation, splits
│   ├── models.py       # Unified get_model() factory (Caduceus, HyenaDNA, NT v2; full/LoRA/probe)
│   ├── train.py        # Config-driven training loop + Hub checkpointing + OOM handling
│   ├── eval.py         # MCC/F1/AUROC metrics, length scaling, RC consistency
│   ├── bench.py        # Peak GPU memory (MB) and throughput (tokens/sec)
│   ├── probe.py        # Synthetic probe generation and distance evaluation
│   ├── attribution.py  # In-silico mutagenesis (ISM) and attribution maps
│   ├── plots.py        # Publication figures generated purely from results/ CSVs
│   └── utils.py        # Deterministic seeding, secrets management, Hub syncing
├── notebooks/
│   ├── kaggle_train.ipynb  # Thin Kaggle wrapper (T4 x2)
│   └── colab_debug.ipynb   # Thin Colab quick debugging wrapper
├── results/            # Results storage (CSV, JSON, predictions/*.parquet)
├── figures/            # Generated publication figures (SVG, PNG)
├── app/
│   ├── app.py          # Interactive Gradio web application
│   └── requirements.txt# Space dependencies
└── tests/
    └── test_smoke.py   # Unit and end-to-end smoke tests
```

---

## 6. Environment & Secrets Setup

### 1. Secrets Management
Never hardcode API keys or credentials. Add secrets into platform-native key stores:

- **Kaggle**: Go to **Add-ons** $\rightarrow$ **Secrets**:
  - `HF_TOKEN`: Hugging Face write token (for checkpointing models)
  - `WANDB_API_KEY`: Weights & Biases API key
- **Google Colab**: Go to the **Secrets** (key icon) tab:
  - Add `HF_TOKEN` and `WANDB_API_KEY` (toggle "Notebook access" ON)
- **Local Linux / Shell**:
  ```bash
  export HF_TOKEN="your_hf_token"
  export WANDB_API_KEY="your_wandb_token"
  ```

### 2. Environment Installation (`setup.sh`)
Execute the automated installer:
```bash
chmod +x setup.sh
./setup.sh
```

The script automatically detects PyTorch and CUDA versions, installs matching precompiled wheels for `causal-conv1d` and `mamba-ssm`, installs Python requirements, and validates the environment with a quick smoke test.

---

## 7. Reproducing Experiments

### Quick Smoke Test
Verify all models, tokenisers, and data pipelines on CPU or GPU:
```bash
pytest tests/test_smoke.py -v
```

### 1. Run Standard Tier 1 Benchmark (e.g. Promoter Task)
```bash
python -m src.train --config configs/tier1_promoter_all.yaml --seed 0
python -m src.train --config configs/tier1_promoter_all.yaml --seed 1
python -m src.train --config configs/tier1_promoter_all.yaml --seed 2
```

### 2. Run Peak Memory & Throughput Benchmark
```bash
python -m src.bench --config configs/bench.yaml
```

### 3. Run Synthetic Long-Distance Motif Probe
```bash
python -m src.probe --config configs/probe.yaml
```

### 4. Regenerate All Figures
```bash
python -m src.plots --results_dir results/ --output_dir figures/
```

### 5. Launch the Gradio Demo Locally
```bash
python app/app.py
```

---

## 8. Medical Disclaimer
This repository is an academic machine learning benchmark and engineering portfolio project. It is **not** a diagnostic tool and must **not** be used for clinical decision-making or medical diagnosis.

---

## 9. Licenses and Citations
- **Caduceus:** Apache 2.0 (Kuleshov Group, Cornell Tech)
- **HyenaDNA:** Apache 2.0 (Hazy Research, Stanford)
- **Nucleotide Transformer:** Apache 2.0 (InstaDeep)
- **Code:** Licensed under MIT License.
