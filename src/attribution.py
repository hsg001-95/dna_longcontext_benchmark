"""
In-silico Mutagenesis (ISM) and sequence attribution profiling.
Systematically mutates nucleotides across a window to measure impact on predictions.
"""

import os
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

def in_silico_mutagenesis(model, tokenizer, sequence: str, window_start: int = 0, window_end: int = 100, device="cpu"):
    """
    Computes attribution matrix Delta P(y=1) for every alternate base substitution.
    """
    model.eval()
    bases = ["A", "C", "G", "T"]
    seq_list = list(sequence.upper())
    seq_len = len(seq_list)
    end_pos = min(window_end, seq_len)
    positions = range(window_start, end_pos)

    # Baseline probability
    enc_ref = tokenizer(sequence, return_tensors="pt")
    with torch.no_grad():
        out_ref = model(enc_ref["input_ids"].to(device))
        logits_ref = out_ref["logits"] if isinstance(out_ref, dict) else out_ref.logits
        prob_ref = float(torch.softmax(logits_ref, dim=-1)[0, 1].cpu())

    ism_matrix = np.zeros((4, len(positions))) # 4 bases x window_length

    with torch.no_grad():
        for col_idx, pos in enumerate(positions):
            orig_base = seq_list[pos]
            for row_idx, alt_base in enumerate(bases):
                if alt_base == orig_base:
                    ism_matrix[row_idx, col_idx] = 0.0
                    continue

                mut_seq_list = seq_list.copy()
                mut_seq_list[pos] = alt_base
                mut_seq = "".join(mut_seq_list)

                enc_mut = tokenizer(mut_seq, return_tensors="pt")
                out_mut = model(enc_mut["input_ids"].to(device))
                logits_mut = out_mut["logits"] if isinstance(out_mut, dict) else out_mut.logits
                prob_mut = float(torch.softmax(logits_mut, dim=-1)[0, 1].cpu())

                # Delta probability
                ism_matrix[row_idx, col_idx] = prob_mut - prob_ref

    return ism_matrix, prob_ref, positions


def plot_attribution_heatmap(ism_matrix, positions, sequence, output_path="figures/ism_attribution.png"):
    """Visualizes the attribution matrix as a publication-ready heatmap."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(14, 3.5), dpi=300)
    bases = ["A", "C", "G", "T"]

    cax = ax.imshow(ism_matrix, cmap="coolwarm", aspect="auto", interpolation="nearest")
    fig.colorbar(cax, ax=ax, label=r"$\Delta$ Predicted Probability")

    ax.set_yticks(range(4))
    ax.set_yticklabels(bases, fontsize=11, fontweight="bold")
    ax.set_xlabel("Genomic Position (bp)", fontsize=11)
    ax.set_title("In-Silico Mutagenesis (ISM) Saliency Profile", fontsize=12, fontweight="bold")

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Attribution plot saved to: {output_path}")
