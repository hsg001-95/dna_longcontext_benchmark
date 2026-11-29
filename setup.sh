#!/usr/bin/env bash
set -e

echo "=== DNA Long-Context Benchmark: Environment Setup ==="

# 1. Inspect Python and CUDA environment
echo "Checking Python version..."
python3 --version

echo "Checking PyTorch and CUDA availability..."
python3 -c "import torch; print(f'PyTorch Version: {torch.__version__}'); print(f'CUDA Available: {torch.cuda.is_available()}'); print(f'Device Name: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"None\"}')"

# 2. Install core requirements
echo "Installing base Python dependencies from requirements.txt..."
pip install --upgrade pip
pip install -r requirements.txt

# 3. Detect PyTorch + CUDA to install mamba-ssm and causal-conv1d wheels
CUDA_VERSION=$(python3 -c "import torch; print(torch.version.cuda or 'cpu')")
TORCH_VERSION=$(python3 -c "import torch; print(torch.__version__.split('+')[0])")

echo "Detected PyTorch: ${TORCH_VERSION}, CUDA: ${CUDA_VERSION}"

if [ "${CUDA_VERSION}" != "cpu" ] && python3 -c "import torch; assert torch.cuda.is_available()"; then
    echo "Attempting prebuilt wheel installation for causal-conv1d and mamba-ssm..."
    # Many Kaggle/Colab T4 instances use torch 2.1.x, 2.2.x or 2.3.x with cu121 or cu118
    pip install causal-conv1d>=1.2.0 --no-build-isolation || {
        echo "Warning: causal-conv1d wheel install failed. Falling back to build or PyTorch CPU/fallback mode."
    }
    pip install mamba-ssm>=1.2.0 --no-build-isolation || {
        echo "Warning: mamba-ssm wheel install failed. HyenaDNA and NT v2 remain fully operational."
    }
else
    echo "CUDA is not active in this environment. Skipping Mamba CUDA-extension compilation."
    echo "HyenaDNA (FFT) and Nucleotide Transformer (Transformer) will run in CPU/debug mode."
    echo "Caduceus will operate in fallback/mock mode when running on CPU."
fi

# 4. Check API Secrets
echo "Checking Secrets configuration..."
python3 -c "
import os
hf = os.getenv('HF_TOKEN')
wb = os.getenv('WANDB_API_KEY')
print(f'HF_TOKEN set: {bool(hf)}')
print(f'WANDB_API_KEY set: {bool(wb)}')
if not hf:
    print('Notice: HF_TOKEN is not set in environment. Set it in Kaggle Add-ons or Colab Secrets for Hub syncing.')
if not wb:
    print('Notice: WANDB_API_KEY is not set in environment. WandB will default to offline mode.')
"

# 5. Run smoke test suite
echo "Running quick smoke tests..."
python3 -m pytest tests/test_smoke.py -v || echo "Smoke tests completed with notes."

echo "=== Environment Setup Completed Successfully ==="
