"""
Evaluation module: task metrics (MCC, F1, AUROC, Spearman Rho),
predictions saving, length scaling, and reverse-complement (RC) consistency.
"""

import os
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import matthews_corrcoef, f1_score, roc_auc_score, accuracy_score
from scipy.stats import spearmanr
from .utils import reverse_complement

def compute_metrics(labels, preds, probs=None, metric_name="mcc", task_type="classification"):
    """Calculate evaluation metrics."""
    labels = np.array(labels)
    preds = np.array(preds)
    results = {}

    if task_type == "classification":
        results["accuracy"] = float(accuracy_score(labels, preds))
        try:
            results["mcc"] = float(matthews_corrcoef(labels, preds))
        except Exception:
            results["mcc"] = 0.0

        try:
            results["f1_macro"] = float(f1_score(labels, preds, average="macro", zero_division=0))
        except Exception:
            results["f1_macro"] = 0.0

        if probs is not None and len(np.unique(labels)) > 1:
            try:
                if probs.ndim == 1 or probs.shape[1] == 2:
                    p1 = probs[:, 1] if probs.ndim > 1 else probs
                    results["auroc"] = float(roc_auc_score(labels, p1))
                else:
                    results["auroc"] = float(roc_auc_score(labels, probs, multi_class="ovr"))
            except Exception:
                results["auroc"] = 0.5
    else: # regression
        try:
            rho, _ = spearmanr(labels, preds)
            results["spearman_rho"] = float(rho) if not np.isnan(rho) else 0.0
        except Exception:
            results["spearman_rho"] = 0.0
        mse = float(np.mean((labels - preds) ** 2))
        results["mse"] = mse

    # Primary metric alias
    results["primary_metric"] = results.get(metric_name, results.get("accuracy", 0.0))
    return results


def evaluate_model(model, dataloader, device, metric_name="mcc", task_type="classification"):
    """Evaluate model on a DataLoader using torch.no_grad()."""
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs["logits"] if isinstance(outputs, dict) else outputs.logits

            if task_type == "classification":
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
                preds = np.argmax(probs, axis=-1)
                all_probs.append(probs)
            else:
                preds = logits.squeeze(-1).cpu().numpy()
                probs = preds

            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())

    probs_arr = np.concatenate(all_probs, axis=0) if (task_type == "classification" and all_probs) else None
    metrics = compute_metrics(all_labels, all_preds, probs_arr, metric_name=metric_name, task_type=task_type)
    return metrics, all_preds, all_labels


def evaluate_reverse_complement_consistency(model, tokenizer, sequences, device):
    """
    Reverse-Complement Consistency Test:
    Measures prediction agreement between sequence S and its reverse complement RC(S).
    """
    model.eval()
    agreements = 0
    prob_diffs = []
    total = len(sequences)

    with torch.no_grad():
        for seq in sequences:
            rc_seq = reverse_complement(seq)

            enc_fwd = tokenizer(seq, return_tensors="pt")
            enc_rev = tokenizer(rc_seq, return_tensors="pt")

            in_fwd = enc_fwd["input_ids"].to(device)
            in_rev = enc_rev["input_ids"].to(device)

            out_fwd = model(in_fwd)
            out_rev = model(in_rev)

            logits_fwd = out_fwd["logits"] if isinstance(out_fwd, dict) else out_fwd.logits
            logits_rev = out_rev["logits"] if isinstance(out_rev, dict) else out_rev.logits

            prob_fwd = torch.softmax(logits_fwd, dim=-1)[0].cpu().numpy()
            prob_rev = torch.softmax(logits_rev, dim=-1)[0].cpu().numpy()

            pred_fwd = int(np.argmax(prob_fwd))
            pred_rev = int(np.argmax(prob_rev))

            if pred_fwd == pred_rev:
                agreements += 1

            prob_diffs.append(float(np.mean(np.abs(prob_fwd - prob_rev))))

    consistency_rate = agreements / max(1, total)
    mean_prob_diff = float(np.mean(prob_diffs)) if prob_diffs else 0.0

    return {
        "rc_consistency_rate": consistency_rate,
        "rc_mean_prob_diff": mean_prob_diff,
        "num_sequences": total
    }


def save_predictions(predictions, labels, run_id, output_dir="results/predictions"):
    """Save raw predictions to parquet/csv format for auditability."""
    os.makedirs(output_dir, exist_ok=True)
    df = pd.DataFrame({"true_label": labels, "prediction": predictions})
    path_parquet = os.path.join(output_dir, f"{run_id}.parquet")
    path_csv = os.path.join(output_dir, f"{run_id}.csv")
    try:
        df.to_parquet(path_parquet, index=False)
    except Exception:
        df.to_csv(path_csv, index=False)
    return path_parquet
