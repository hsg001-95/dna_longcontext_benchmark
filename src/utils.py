"""
Utility functions for deterministic seeding, secrets management, W&B logging, and Hub checkpoints.
"""

import os
import random
import yaml

try:
    import numpy as np
except ImportError:
    np = None

try:
    import torch
except ImportError:
    torch = None

def set_seed(seed: int = 42):
    """Enforce exact determinism across random, numpy, and torch."""
    random.seed(seed)
    if np is not None:
        np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)

def get_secret(key_name: str, default: str = "") -> str:
    """Retrieve secret from environment, Kaggle secrets, or Colab userdata."""
    # 1. Standard environment variable
    val = os.getenv(key_name, "")
    if val:
        return val

    # 2. Kaggle Secrets
    try:
        from kaggle_secrets import UserSecretsClient
        user_secrets = UserSecretsClient()
        val = user_secrets.get_secret(key_name)
        if val:
            return str(val)
    except Exception:
        pass

    # 3. Colab userdata
    try:
        from google.colab import userdata
        val = userdata.get(key_name)
        if val:
            return str(val)
    except Exception:
        pass

    return default

def load_yaml_config(config_path: str, base_config_path: str = "configs/base.yaml") -> dict:
    """Load YAML config and merge with base defaults."""
    config = {}
    if os.path.exists(base_config_path):
        with open(base_config_path, "r") as f:
            base = yaml.safe_load(f) or {}
            config.update(base)

    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            specific = yaml.safe_load(f) or {}
            config.update(specific)
    else:
        raise FileNotFoundError(f"Config file not found: {config_path}")

    return config

def init_wandb(config: dict, run_name: str, group: str = "benchmark"):
    """Initialize Weights & Biases with offline fallback if API key is missing."""
    import wandb
    api_key = get_secret("WANDB_API_KEY")
    if api_key:
        wandb.login(key=api_key)
        mode = "online"
    else:
        mode = "offline"

    run = wandb.init(
        project=config.get("project_name", "dna-longcontext"),
        name=run_name,
        group=group,
        config=config,
        mode=mode
    )
    return run

def reverse_complement(seq: str) -> str:
    """Compute the reverse complement of a DNA string."""
    complement = {"A": "T", "T": "A", "C": "G", "G": "C", "N": "N",
                  "a": "t", "t": "a", "c": "g", "g": "c", "n": "n"}
    return "".join(complement.get(base, "N") for base in reversed(seq))
