"""
Unit and integration smoke tests for DNA Long-Context Benchmark.
Verifies determinism, tokenisation, model factory, metrics, configs, and data integrity.
"""

import sys
import os
import pytest

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.utils import set_seed, reverse_complement, load_yaml_config
from src.probe import generate_synthetic_probe_data

# Check if optional heavy scientific dependencies are present
try:
    import torch
    import numpy as np
    from src.data import SingleNucleotideTokenizer
    from src.models import get_model
    from src.eval import compute_metrics, evaluate_reverse_complement_consistency
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def test_directory_and_configs():
    """Verify all required configs exist and parse properly."""
    config_dir = os.path.join(os.path.dirname(__file__), "..", "configs")
    expected_configs = [
        "base.yaml",
        "tier1_promoter_all.yaml",
        "tier1_enhancers.yaml",
        "tier1_splice_sites_all.yaml",
        "tier1_histone_markers.yaml",
        "vep.yaml",
        "probe.yaml",
        "bench.yaml"
    ]
    for cfg in expected_configs:
        path = os.path.join(config_dir, cfg)
        assert os.path.exists(path), f"Missing configuration file: {cfg}"
        data = load_yaml_config(path, base_config_path=os.path.join(config_dir, "base.yaml"))
        assert isinstance(data, dict), f"Config {cfg} failed to parse as dict"


def test_reverse_complement():
    """Verify reverse complement biological correctness."""
    seq = "ATGCGATC"
    expected = "GATCGCAT"
    rc = reverse_complement(seq)
    assert rc == expected, f"Expected {expected}, got {rc}"
    # Double involution property: RC(RC(seq)) == seq
    assert reverse_complement(rc) == seq
    # N character handling
    assert reverse_complement("ACGTN") == "NACGT"


def test_synthetic_probe_generation():
    """Verify synthetic probe generates valid sequences and planted motifs."""
    seq_len = 1024
    distance = 200
    num_samples = 20
    planted = "TATAAA"
    reporter = "GCGCGC"

    seqs, labels = generate_synthetic_probe_data(
        seq_length=seq_len,
        distance=distance,
        num_samples=num_samples,
        planted_motif=planted,
        target_reporter=reporter,
        seed=42
    )

    assert len(seqs) == num_samples
    assert len(labels) == num_samples
    assert all(len(s) == seq_len for s in seqs)
    # Check that planted motif is present in all sequences
    assert all(planted in s for s in seqs)


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed in this environment")
def test_seeding_determinism():
    """Verify that set_seed ensures reproducible tensor generation."""
    set_seed(42)
    t1 = torch.randn(10)
    set_seed(42)
    t2 = torch.randn(10)
    assert torch.equal(t1, t2), "Seeding is non-deterministic!"


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed in this environment")
def test_tokenizer():
    """Verify SingleNucleotideTokenizer truncation, padding, and masks."""
    tokenizer = SingleNucleotideTokenizer(max_length=16)
    seq = "ACGT"
    out = tokenizer(seq, max_length=8, padding="max_length")

    assert out["input_ids"].shape == (1, 8)
    assert out["attention_mask"].shape == (1, 8)
    assert out["attention_mask"].sum().item() == 4
    assert out["input_ids"][0, 0].item() == tokenizer.vocab["A"]
    assert out["input_ids"][0, 1].item() == tokenizer.vocab["C"]


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed in this environment")
def test_model_instantiation_and_forward():
    """Verify models instantiate and run forward pass producing proper shapes."""
    for model_name in ["caduceus", "hyenadna", "nucleotide_transformer"]:
        model = get_model(model_name, num_labels=2)
        model.eval()

        input_ids = torch.randint(1, 5, (2, 32), dtype=torch.long)
        attention_mask = torch.ones((2, 32), dtype=torch.long)
        labels = torch.tensor([0, 1], dtype=torch.long)

        out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        logits = out["logits"] if isinstance(out, dict) else out.logits
        loss = out["loss"] if isinstance(out, dict) else out.loss

        assert logits.shape == (2, 2), f"Logits shape mismatch for {model_name}: {logits.shape}"
        assert loss is not None and not torch.isnan(loss), f"Loss calculation failed for {model_name}"


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed in this environment")
def test_metrics_computation():
    """Verify metrics calculation for accuracy, MCC, F1."""
    y_true = [0, 1, 0, 1, 1, 0]
    y_pred = [0, 1, 0, 1, 1, 0]
    probs = np.array([[0.9, 0.1], [0.1, 0.9], [0.8, 0.2], [0.2, 0.8], [0.3, 0.7], [0.85, 0.15]])

    metrics = compute_metrics(y_true, y_pred, probs=probs, metric_name="mcc")
    assert metrics["accuracy"] == 1.0
    assert metrics["mcc"] == 1.0
    assert metrics["f1_macro"] == 1.0
    assert metrics["auroc"] == 1.0


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed in this environment")
def test_rc_consistency_runner():
    """Verify RC consistency test function executes and returns valid rates."""
    model = get_model("caduceus", num_labels=2)
    tokenizer = SingleNucleotideTokenizer(max_length=64)
    sequences = ["ACGTACGTACGT", "TATAAACGCGCG"]

    results = evaluate_reverse_complement_consistency(model, tokenizer, sequences, device="cpu")
    assert "rc_consistency_rate" in results
    assert "rc_mean_prob_diff" in results
    assert 0.0 <= results["rc_consistency_rate"] <= 1.0
