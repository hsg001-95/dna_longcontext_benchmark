"""
Config-driven training loop enforcing experimental fairness rules:
- Identical splits & seeds
- Equal compute budget (matching optimizer steps and examples seen)
- Validation-only tuning
- Out-of-memory (OOM) auditing and status recording
"""

import os
import sys
import argparse
import time
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from transformers import get_cosine_schedule_with_warmup

from .utils import set_seed, load_yaml_config, init_wandb, get_secret
from .data import load_dataset_splits, get_tokenizer, create_dataloaders
from .models import get_model
from .eval import evaluate_model, save_predictions

def train_run(config_path: str, model_key: str = "caduceus", seed: int = 0, resume: str = None):
    """Execute a single deterministic training run."""
    config = load_yaml_config(config_path)
    set_seed(seed)

    task_name = config.get("task_name", "promoter_all")
    task_type = config.get("task_type", "classification")
    num_labels = config.get("num_labels", 2)
    metric_name = config.get("metric", "mcc")
    results_dir = config.get("results_dir", "results")
    os.makedirs(results_dir, exist_ok=True)

    run_id = f"{model_key}_{task_name}_s{seed}"
    print(f"\n==========================================")
    print(f"Starting Run: {run_id} (Seed: {seed})")
    print(f"==========================================")

    # Output CSV path
    results_csv = os.path.join(results_dir, "tier1.csv")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Executing on device: {device}")

    # Model Hub ID resolution
    model_hub_map = config.get("model_hub_ids", {})
    model_hub_id = model_hub_map.get(model_key, model_key)

    # 1. Load Data Splits deterministically
    train_data, val_data, test_data = load_dataset_splits(config, seed=seed)
    tokenizer = get_tokenizer(model_hub_id, max_length=config.get("max_seq_length", 1024))
    train_loader, val_loader, test_loader = create_dataloaders(train_data, val_data, test_data, tokenizer, config)

    # 2. Instantiate Model
    mode = config.get("mode", "full")
    lora_cfg = {"r": config.get("lora_r", 8), "alpha": config.get("lora_alpha", 16)}

    try:
        model = get_model(
            model_hub_id,
            num_labels=num_labels,
            mode=mode,
            lora_config=lora_cfg
        ).to(device)
    except Exception as e:
        print(f"Model initialization error: {e}")
        # Log failure
        record_result(results_csv, model_key, task_name, seed, metric_name, 0.0, status="INIT_ERROR")
        return

    # 3. Optimization Setup (Equal Compute Budget)
    learning_rate = config.get("learning_rates", {}).get(model_key, 1e-4)
    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=learning_rate,
        weight_decay=config.get("weight_decay", 0.01)
    )

    max_steps = config.get("max_steps", 1500)
    warmup_steps = int(max_steps * config.get("warmup_ratio", 0.05))
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=max_steps)

    grad_accum_steps = config.get("gradient_accumulation_steps", 4)
    use_fp16 = config.get("precision", "fp16") == "fp16" and torch.cuda.is_available()
    scaler = torch.cuda.amp.GradScaler(enabled=use_fp16)

    # 4. Training Loop with OOM Protection
    global_step = 0
    best_val_metric = -float("inf")
    best_model_weights = None
    step_loss = 0.0

    model.train()
    optimizer.zero_grad()
    train_iter = iter(train_loader)

    try:
        start_time = time.time()
        for step in range(1, max_steps + 1):
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                batch = next(train_iter)

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with torch.cuda.amp.autocast(enabled=use_fp16):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs["loss"] if isinstance(outputs, dict) else outputs.loss
                loss = loss / grad_accum_steps

            scaler.scale(loss).backward()
            step_loss += loss.item() * grad_accum_steps

            if step % grad_accum_steps == 0 or step == max_steps:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()
                global_step += 1

            # Validation Evaluation
            eval_steps = config.get("eval_steps", 150)
            if step % eval_steps == 0 or step == max_steps:
                val_metrics, _, _ = evaluate_model(model, val_loader, device, metric_name, task_type)
                val_score = val_metrics["primary_metric"]
                print(f"Step {step}/{max_steps} | Loss: {step_loss/eval_steps:.4f} | Val {metric_name.upper()}: {val_score:.4f}")
                step_loss = 0.0

                if val_score > best_val_metric:
                    best_val_metric = val_score
                    best_model_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}

                model.train()

        # 5. Final Evaluation on Test Set (TOUCHED ONCE)
        print("\nEvaluating best checkpoint on unseen test set (single-touch rule)...")
        if best_model_weights is not None:
            model.load_state_dict({k: v.to(device) for k, v in best_model_weights.items()})

        test_metrics, test_preds, test_labels = evaluate_model(model, test_loader, device, metric_name, task_type)
        final_test_score = test_metrics["primary_metric"]
        print(f"==> Final Test {metric_name.upper()}: {final_test_score:.4f}")

        # Save predictions
        save_predictions(test_preds, test_labels, run_id, output_dir=os.path.join(results_dir, "predictions"))

        # Save record
        record_result(results_csv, model_key, task_name, seed, metric_name, final_test_score, status="SUCCESS")

    except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
        if "out of memory" in str(e).lower():
            print(f"CAUGHT OOM: Model {model_key} exceeded memory at step {global_step}!")
            torch.cuda.empty_cache()
            record_result(results_csv, model_key, task_name, seed, metric_name, float("nan"), status="OOM")
        else:
            print(f"Runtime execution error: {e}")
            record_result(results_csv, model_key, task_name, seed, metric_name, float("nan"), status="ERROR")


def record_result(csv_path: str, model: str, task: str, seed: int, metric: str, score: float, status: str = "SUCCESS"):
    """Atomically append run result to CSV file."""
    row = {
        "model": model,
        "task": task,
        "seed": seed,
        "metric": metric,
        "score": score,
        "status": status,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    }
    df = pd.DataFrame([row])
    if os.path.exists(csv_path):
        df.to_csv(csv_path, mode="a", header=False, index=False)
    else:
        df.to_csv(csv_path, mode="w", header=True, index=False)
    print(f"Saved result row to {csv_path} (Status: {status})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DNA Long-Context Training Pipeline")
    parser.add_argument("--config", type=str, default="configs/tier1_promoter_all.yaml", help="Path to YAML config")
    parser.add_argument("--model", type=str, default="caduceus", choices=["caduceus", "hyenadna", "nucleotide_transformer"])
    parser.add_argument("--seed", type=int, default=0, help="Random seed (0, 1, or 2)")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint resume mode or path")

    args = parser.parse_args()
    train_run(args.config, model_key=args.model, seed=args.seed, resume=args.resume)
