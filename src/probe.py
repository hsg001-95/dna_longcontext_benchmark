"""
Synthetic Long-Distance Motif Probe (Tier 3 Task).
Generates controlled background DNA with planted motif and reporter at distance d.
Evaluates model accuracy across distance d in [100, 1k, 10k, 50k, 100k] bp.
"""

import os
import random
import argparse

try:
    import pandas as pd
except ImportError:
    pd = None

try:
    import numpy as np
except ImportError:
    np = None

try:
    import torch
    from .data import SingleNucleotideTokenizer, DNADataset
    from .models import get_model
    from .eval import evaluate_model
except ImportError:
    torch = None

from .utils import set_seed, load_yaml_config

def generate_synthetic_probe_data(
    seq_length: int = 131072,
    distance: int = 1000,
    num_samples: int = 200,
    planted_motif: str = "TATAAA",
    target_reporter: str = "GCGCGC",
    noise_reporter: str = "ATATAT",
    seed: int = 42
):
    """
    Generates synthetic sequences where presence of planted_motif correlated with target_reporter
    at distance d defines class label 1 vs 0.
    """
    random.seed(seed)
    if np is not None:
        np.random.seed(seed)
    bases = ["A", "C", "G", "T"]
    sequences = []
    labels = []

    motif_len = len(planted_motif)
    rep_len = len(target_reporter)

    for i in range(num_samples):
        # Generate random uniform DNA background
        if np is not None:
            bg = list(np.random.choice(bases, size=seq_length))
        else:
            bg = [random.choice(bases) for _ in range(seq_length)]

        label = 1 if i % 2 == 1 else 0

        # Choose start position such that start + distance + reporter fits in seq_length
        max_start = seq_length - distance - rep_len - 10
        if max_start <= 0:
            start_pos = 10
        else:
            start_pos = random.randint(10, max_start) if np is None else int(np.random.randint(10, max_start))

        reporter_pos = start_pos + distance

        # Plant motif
        bg[start_pos : start_pos + motif_len] = list(planted_motif)

        # Plant reporter based on label
        rep = target_reporter if label == 1 else noise_reporter
        bg[reporter_pos : reporter_pos + rep_len] = list(rep)

        sequences.append("".join(bg))
        labels.append(label)

    return sequences, labels


def run_probe_evaluation(config_path: str = "configs/probe.yaml"):
    """Evaluate models on the synthetic probe across configured distances."""
    config = load_yaml_config(config_path)
    output_file = os.path.join(config.get("results_dir", "results"), "probe.csv")
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    distances = config.get("distances", [100, 1000, 10000, 50000, 100000])
    models = ["caduceus", "hyenadna", "nucleotide_transformer"]
    seq_length = config.get("sequence_length", 131072)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    results = []

    for model_name in models:
        print(f"\n--- Testing Synthetic Probe on {model_name} ---")
        try:
            model = get_model(model_name, num_labels=2).to(device)
            tokenizer = SingleNucleotideTokenizer(max_length=seq_length)
        except Exception as e:
            print(f"Model init note: {e}")
            continue

        for dist in distances:
            # Transformer baseline window limitation check
            if model_name == "nucleotide_transformer" and dist > 12000:
                print(f"Distance {dist} bp exceeds Transformer window. Recording CHANCE/OOM.")
                results.append({
                    "model": model_name,
                    "distance_bp": dist,
                    "accuracy": 0.50, # Chance level
                    "status": "WINDOW_EXCEEDED"
                })
                continue

            seqs, labels = generate_synthetic_probe_data(
                seq_length=min(seq_length, max(dist + 200, 1024)),
                distance=dist,
                num_samples=100,
                seed=42
            )

            ds = DNADataset(seqs, labels, tokenizer, max_length=min(seq_length, max(dist + 200, 1024)))
            loader = torch.utils.data.DataLoader(ds, batch_size=2, shuffle=False)

            metrics, _, _ = evaluate_model(model, loader, device, metric_name="accuracy")
            acc = metrics["accuracy"]
            print(f"Distance {dist:6d} bp -> Probe Accuracy: {acc:.3f}")

            results.append({
                "model": model_name,
                "distance_bp": dist,
                "accuracy": acc,
                "status": "SUCCESS"
            })

    df = pd.DataFrame(results)
    df.to_csv(output_file, index=False)
    print(f"\nProbe results written to: {output_file}")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/probe.yaml")
    args = parser.parse_args()
    run_probe_evaluation(args.config)
