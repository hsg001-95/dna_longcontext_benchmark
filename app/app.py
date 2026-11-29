import os
import sys
import time
import glob
import html
import pandas as pd
import torch
import gradio as gr
from transformers import AutoTokenizer, AutoModel, AutoModelForMaskedLM

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(ROOT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

MAX_SEQ_LEN = 32768
ALLOWED_CHARS = set("ACGTN")
COMPLEMENT_MAP = str.maketrans("ACGTN", "TGCAN")

MODEL_SPECS = {
    "nt_v2_100m": {
        "label": "Nucleotide Transformer v2 100M (Transformer)",
        "short": "NT v2 100M",
        "arch": "Transformer · 6-mer · ~12k bp window",
        "ckpt": "InstaDeepAI/nucleotide-transformer-v2-100m-multi-species",
        "cls": AutoModelForMaskedLM,
        "max_tokens": 2048,
    },
    "hyenadna_32k": {
        "label": "HyenaDNA 32k (Long Convolution)",
        "short": "HyenaDNA 32k",
        "arch": "Implicit Long-Conv · 1-nt · 32k bp window",
        "ckpt": "LongSafari/hyenadna-small-32k-seqlen-hf",
        "cls": AutoModel,
        "max_tokens": 32768,
    },
    "caduceus_ps": {
        "label": "Caduceus-PS 131k (BiMamba RC-Equivariant)",
        "short": "Caduceus-PS 131k",
        "arch": "BiMamba SSM · RC-Equivariant · 131k bp window",
        "ckpt": "kuleshov-group/caduceus-ps_seqlen-131k_d_model-256_n_layer-16",
        "cls": AutoModelForMaskedLM,
        "max_tokens": 131072,
    },
}

LABEL_TO_MODEL = {v["label"]: k for k, v in MODEL_SPECS.items()}
TASK_LABELS = {
    "Promoter Detection (promoter_all)": "promoter_all",
    "Enhancer Detection (enhancers)": "enhancers",
}

_MODEL_CACHE = {}

CUSTOM_THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.emerald,
    secondary_hue=gr.themes.colors.stone,
    neutral_hue=gr.themes.colors.stone,
    font=[gr.themes.GoogleFont("IBM Plex Sans"), "ui-sans-serif", "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("IBM Plex Mono"), "ui-monospace", "monospace"],
).set(
    body_background_fill="#F7F6F2",
    body_background_fill_dark="#F7F6F2",
    background_fill_primary="#F7F6F2",
    background_fill_primary_dark="#F7F6F2",
    background_fill_secondary="#EFECE6",
    background_fill_secondary_dark="#EFECE6",
    body_text_color="#141413",
    body_text_color_dark="#141413",
    body_text_color_subdued="#5C5A55",
    body_text_color_subdued_dark="#5C5A55",
    block_background_fill="#F7F6F2",
    block_background_fill_dark="#F7F6F2",
    block_border_color="#D6D3CB",
    block_border_color_dark="#D6D3CB",
    block_border_width="1px",
    block_radius="0px",
    block_shadow="none",
    block_label_text_color="#141413",
    block_label_text_color_dark="#141413",
    block_title_text_color="#141413",
    block_title_text_color_dark="#141413",
    code_background_fill="#EFECE6",
    code_background_fill_dark="#EFECE6",
    table_even_background_fill="#FFFFFF",
    table_even_background_fill_dark="#FFFFFF",
    table_odd_background_fill="#F7F6F2",
    table_odd_background_fill_dark="#F7F6F2",
    table_row_focus="#EFECE6",
    table_row_focus_dark="#EFECE6",
    checkbox_background_color="#FFFFFF",
    checkbox_background_color_dark="#FFFFFF",
    checkbox_background_color_selected="#1B4332",
    checkbox_background_color_selected_dark="#1B4332",
    checkbox_border_color="#141413",
    checkbox_border_color_dark="#141413",
    checkbox_border_color_selected="#1B4332",
    checkbox_border_color_selected_dark="#1B4332",
    checkbox_label_background_fill="#FFFFFF",
    checkbox_label_background_fill_dark="#FFFFFF",
    checkbox_label_background_fill_selected="#EFECE6",
    checkbox_label_background_fill_selected_dark="#EFECE6",
    checkbox_label_text_color="#141413",
    checkbox_label_text_color_dark="#141413",
    checkbox_label_text_color_selected="#141413",
    checkbox_label_text_color_selected_dark="#141413",
    checkbox_label_border_color="#D6D3CB",
    checkbox_label_border_color_dark="#D6D3CB",
    checkbox_border_radius="0px",
    button_primary_background_fill="#1B4332",
    button_primary_background_fill_dark="#1B4332",
    button_primary_background_fill_hover="#143326",
    button_primary_background_fill_hover_dark="#143326",
    button_primary_text_color="#F7F6F2",
    button_primary_text_color_dark="#F7F6F2",
    button_secondary_background_fill="#FFFFFF",
    button_secondary_background_fill_dark="#FFFFFF",
    button_secondary_border_color="#141413",
    button_secondary_border_color_dark="#141413",
    button_secondary_text_color="#141413",
    button_secondary_text_color_dark="#141413",
    input_background_fill="#FFFFFF",
    input_background_fill_dark="#FFFFFF",
    input_border_color="#141413",
    input_border_color_dark="#141413",
    input_radius="0px",
    border_color_primary="#141413",
    border_color_primary_dark="#141413",
)

CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Newsreader:ital,opsz,wght@0,6..72,500;0,6..72,600;1,6..72,500&family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

.gradio-container {
    background-color: #F7F6F2 !important;
    color: #141413 !important;
    max-width: 100% !important;
    width: 100% !important;
    margin: 0 !important;
    padding: 14px 18px 36px 18px !important;
}

.no-spinner .wrap {
    display: none !important;
}

/* Force crisp editorial light-paper contrast even when browser prefers dark mode */
.gradio-container label,
.gradio-container label span,
.gradio-container .block-info,
.gradio-container [data-testid="block-info"] {
    color: #141413 !important;
    opacity: 1 !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.78rem !important;
    font-weight: 600 !important;
}

.gradio-container code {
    background-color: #EFECE6 !important;
    color: #141413 !important;
    border: 1px solid #D6D3CB !important;
    padding: 2px 6px !important;
    border-radius: 0px !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.78rem !important;
}

.gradio-container table,
.gradio-container thead,
.gradio-container tbody,
.gradio-container tr,
.gradio-container th,
.gradio-container td {
    background-color: #FFFFFF !important;
    color: #141413 !important;
    border-color: #D6D3CB !important;
}

.gradio-container thead th {
    background-color: #EFECE6 !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.76rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.04em !important;
}

.gradio-container tbody tr:nth-child(even) td {
    background-color: #F7F6F2 !important;
}

.gradio-container tbody tr:hover td {
    background-color: #EFECE6 !important;
    color: #141413 !important;
}

.gradio-container input[type="text"],
.gradio-container input[type="number"],
.gradio-container textarea,
.gradio-container select,
.gradio-container .wrap,
.gradio-container .secondary-wrap,
.gradio-container ul.options,
.gradio-container ul.options li {
    background-color: #FFFFFF !important;
    color: #141413 !important;
}

.gradio-container input[type="checkbox"],
.gradio-container input[type="radio"] {
    accent-color: #1B4332 !important;
    cursor: pointer !important;
    background-color: #FFFFFF !important;
    border: 1px solid #141413 !important;
}

.gradio-container input[type="checkbox"]:checked,
.gradio-container input[type="radio"]:checked {
    background-color: #1B4332 !important;
    border-color: #1B4332 !important;
}

button, .gr-button {
    border-radius: 0px !important;
    box-shadow: none !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.82rem !important;
    letter-spacing: 0.03em !important;
    text-transform: uppercase !important;
    transition: background-color 120ms ease, border-color 120ms ease !important;
}

.tabs > .tab-nav {
    border-bottom: 1px solid #141413 !important;
    gap: 0px !important;
    margin-bottom: 20px !important;
}

.tabs > .tab-nav > button {
    border-radius: 0px !important;
    border: 1px solid transparent !important;
    border-bottom: none !important;
    padding: 10px 18px !important;
    color: #5C5A55 !important;
    background: transparent !important;
}

.tabs > .tab-nav > button.selected {
    color: #141413 !important;
    background: #FFFFFF !important;
    border: 1px solid #141413 !important;
    border-bottom: 2px solid #F7F6F2 !important;
    font-weight: 600 !important;
}

.editorial-header {
    display: grid;
    grid-template-columns: 7fr 5fr;
    border-top: 2px solid #141413;
    border-bottom: 1px solid #141413;
    margin-bottom: 22px;
    background: #F7F6F2;
}

.editorial-header-main {
    padding: 26px 28px 26px 0px;
    border-right: 1px solid #141413;
}

.editorial-kicker {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.74rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #1B4332;
    margin-bottom: 10px;
}

.editorial-title {
    font-family: 'Newsreader', Georgia, serif;
    font-size: 2.35rem;
    font-weight: 600;
    line-height: 1.08;
    letter-spacing: -0.03em;
    color: #141413;
    margin: 0 0 12px 0;
}

.editorial-lead {
    font-family: 'IBM Plex Sans', sans-serif;
    font-size: 0.98rem;
    line-height: 1.55;
    color: #3F3E3A;
    margin: 0;
    max-width: 62ch;
}

.editorial-ledger {
    padding: 22px 0px 22px 26px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.78rem;
}

.ledger-row {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    padding: 7px 0;
    border-bottom: 1px solid #D6D3CB;
    gap: 12px;
}

.ledger-row:last-child {
    border-bottom: none;
}

.ledger-key {
    color: #5C5A55;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

.ledger-val {
    color: #141413;
    font-weight: 600;
    text-align: right;
}

.dna-input textarea {
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.85rem !important;
    line-height: 1.5 !important;
    letter-spacing: 0.04em !important;
    border-radius: 0px !important;
}

.panel-card {
    background: #FFFFFF;
    border: 1px solid #141413;
    border-radius: 0px;
    padding: 18px 20px;
    margin-bottom: 14px;
    min-height: 135px;
}

.panel-card-muted {
    background: #EFECE6;
    border: 1px solid #D6D3CB;
    border-radius: 0px;
    padding: 18px 20px;
    margin-bottom: 14px;
    min-height: 135px;
}

.card-index {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.73rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #5C5A55;
    margin-bottom: 8px;
}

.metric-headline {
    font-family: 'Newsreader', Georgia, serif;
    font-size: 1.45rem;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: #141413;
    margin-bottom: 8px;
}

.metric-meta {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.8rem;
    color: #3F3E3A;
    line-height: 1.5;
}

.prob-track {
    width: 100%;
    height: 6px;
    background: #E5E2DC;
    margin: 12px 0 10px 0;
}

.prob-fill {
    height: 100%;
    background: #1B4332;
}

.status-ok {
    color: #1B4332;
}

.status-warn {
    color: #9A3412;
}

.alert-error {
    background: #FEF2F2;
    border: 1px solid #991B1B;
    border-left: 4px solid #991B1B;
    color: #7F1D1D;
    padding: 12px 16px;
    margin-bottom: 14px;
    font-family: 'IBM Plex Sans', sans-serif;
    font-size: 0.9rem;
}

.editorial-split {
    display: grid;
    grid-template-columns: 7fr 5fr;
    border-top: 1px solid #141413;
    border-bottom: 1px solid #141413;
    margin-bottom: 22px;
    background: #FFFFFF;
}

.findings-col {
    padding: 20px 24px;
    border-right: 1px solid #D6D3CB;
}

.finding-item {
    padding: 12px 0;
    border-bottom: 1px solid #E5E2DC;
}

.finding-item:first-child {
    padding-top: 0;
}

.finding-item:last-child {
    border-bottom: none;
    padding-bottom: 0;
}

.finding-num {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.75rem;
    font-weight: 600;
    color: #1B4332;
    margin-right: 8px;
}

.finding-title {
    font-family: 'Newsreader', Georgia, serif;
    font-size: 1.15rem;
    font-weight: 600;
    color: #141413;
}

.finding-desc {
    font-size: 0.88rem;
    color: #4A4843;
    margin-top: 4px;
    line-height: 1.45;
}

.protocol-col {
    padding: 20px 24px;
    background: #EFECE6;
}

.footer-colophon {
    display: grid;
    grid-template-columns: 7fr 5fr;
    gap: 24px;
    border-top: 2px solid #141413;
    padding-top: 18px;
    margin-top: 28px;
    font-size: 0.82rem;
    color: #5C5A55;
    line-height: 1.55;
}

@media (max-width: 820px) {
    .editorial-header, .editorial-split, .footer-colophon {
        grid-template-columns: 1fr;
    }
    .editorial-header-main, .findings-col {
        border-right: none;
        border-bottom: 1px solid #141413;
        padding: 18px 0;
    }
    .editorial-ledger, .protocol-col {
        padding: 16px 0;
    }
}
"""


def reverse_complement(seq: str) -> str:
    return seq.translate(COMPLEMENT_MAP)[::-1]


def compute_seq_stats(raw_seq: str) -> str:
    if not raw_seq or not raw_seq.strip():
        return "`LENGTH: 0 / 32,768 bp` · `GC: —` · `ALPHABET: A, C, G, T, N`"
    cleaned = "".join(raw_seq.split()).upper()
    gc = sum(1 for c in cleaned if c in ("G", "C"))
    gc_pct = (gc / len(cleaned)) * 100.0 if cleaned else 0.0
    invalid = sorted(set(cleaned) - ALLOWED_CHARS)
    warn = f" · `INVALID: {', '.join(invalid)}`" if invalid else ""
    return f"`LENGTH: {len(cleaned):,} / {MAX_SEQ_LEN:,} bp` · `GC: {gc_pct:.1f}%`{warn}"


def validate_sequence(raw_seq: str) -> tuple[str | None, str | None]:
    if not raw_seq or not raw_seq.strip():
        return None, "Please enter a DNA sequence containing A, C, G, T, or N."
    cleaned = "".join(raw_seq.split()).upper()
    invalid = sorted(set(cleaned) - ALLOWED_CHARS)
    if invalid:
        return None, f"Invalid characters detected: {', '.join(invalid)}. Only A, C, G, T, and N are allowed."
    if len(cleaned) > MAX_SEQ_LEN:
        return None, f"Sequence length ({len(cleaned):,} bp) exceeds the {MAX_SEQ_LEN:,} bp demo limit."
    return cleaned, None


def find_local_checkpoint(model_key: str, task_name: str) -> str | None:
    ckpt_dir = os.path.join(ROOT_DIR, "checkpoints")
    if not os.path.exists(ckpt_dir):
        return None
    matches = sorted(glob.glob(os.path.join(ckpt_dir, f"*{model_key}*{task_name}*", "*.pt")))
    return matches[-1] if matches else None


def get_precomputed_metrics(model_key: str, task_name: str) -> dict | None:
    csv_path = os.path.join(ROOT_DIR, "results", "tier1.csv")
    if not os.path.exists(csv_path):
        return None
    df = pd.read_csv(csv_path).drop_duplicates(subset=["model", "task", "seed"])
    sub = df[(df["model"] == model_key) & (df["task"] == task_name)]
    if sub.empty:
        return None
    return {
        "mcc_mean": float(sub["mcc"].mean()),
        "mcc_std": float(sub["mcc"].std()),
        "f1_mean": float(sub["f1"].mean()),
        "acc_mean": float(sub["accuracy"].mean() * 100.0),
        "seeds": int(len(sub)),
    }


class SequenceClassifierWrapper(torch.nn.Module):
    def __init__(self, backbone, hidden_size: int, is_mlm: bool):
        super().__init__()
        self.backbone = backbone
        self.is_mlm = is_mlm
        self.classifier = torch.nn.Linear(hidden_size, 2)

    def forward(self, input_ids, attention_mask=None):
        if self.is_mlm:
            out = self.backbone(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
            hidden = out.hidden_states[-1]
        else:
            out = self.backbone(input_ids=input_ids)
            hidden = out.last_hidden_state

        if attention_mask is not None:
            mask = attention_mask.unsqueeze(-1).float()
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        else:
            pooled = hidden.mean(dim=1)
        return self.classifier(pooled)


def load_model_cached(model_key: str, task_name: str, allow_download: bool = False):
    cache_key = (model_key, task_name)
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key], None

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if model_key == "caduceus_ps" and device == "cpu":
        return None, (
            "Caduceus-PS requires CUDA Mamba selective-scan kernels (`mamba-ssm`) and cannot execute live on "
            "CPU-only hardware. Precomputed 3-seed benchmark metrics are shown below; select HyenaDNA 32k or "
            "NT v2 100M for live CPU inference."
        )

    spec = MODEL_SPECS[model_key]
    try:
        try:
            tokenizer = AutoTokenizer.from_pretrained(spec["ckpt"], trust_remote_code=True, local_files_only=True)
            backbone = spec["cls"].from_pretrained(spec["ckpt"], trust_remote_code=True, local_files_only=True)
        except Exception:
            if not allow_download:
                return None, (
                    f"{spec['short']} weights are not cached locally yet (requires downloading from Hugging Face Hub). "
                    "Showing precomputed 3-seed metrics below. Enable 'Download uncached HF weights' to fetch them."
                )
            tokenizer = AutoTokenizer.from_pretrained(spec["ckpt"], trust_remote_code=True)
            backbone = spec["cls"].from_pretrained(spec["ckpt"], trust_remote_code=True)

        hidden_size = getattr(backbone.config, "hidden_size", None) or getattr(backbone.config, "d_model", 256)
        model = SequenceClassifierWrapper(backbone, hidden_size, is_mlm=(spec["cls"] is AutoModelForMaskedLM))

        ckpt_path = find_local_checkpoint(model_key, task_name)
        if ckpt_path:
            state = torch.load(ckpt_path, map_location="cpu")
            model.load_state_dict(state.get("model_state_dict", state), strict=False)
            status = f"Fine-tuned checkpoint active ({os.path.basename(ckpt_path)})"
        else:
            status = "Pretrained backbone active (no local .pt head in checkpoints/; live forward + RC check)"

        model = model.to(device).eval()
        _MODEL_CACHE[cache_key] = (model, tokenizer, device, status, spec["max_tokens"])
        return _MODEL_CACHE[cache_key], None
    except Exception as exc:
        return None, f"Model loading failed for {model_key}: {exc}"


@torch.no_grad()
def infer_one(model, tokenizer, device: str, seq: str, max_tokens: int) -> tuple[int, float]:
    enc = tokenizer(seq, return_tensors="pt", truncation=True, max_length=max_tokens)
    input_ids = enc["input_ids"].to(device)
    attn_mask = enc.get("attention_mask")
    if attn_mask is not None:
        attn_mask = attn_mask.to(device)

    logits = model(input_ids=input_ids, attention_mask=attn_mask)
    probs = torch.softmax(logits.float(), dim=-1)[0]
    pred_cls = int(torch.argmax(probs).item())
    pos_prob = float(probs[1].item())
    return pred_cls, pos_prob


def render_empty_cards() -> tuple[str, str]:
    left = """
    <div class="panel-card-muted">
        <div class="card-index">01 / Forward-Strand Prediction</div>
        <div class="metric-headline" style="color:#5C5A55;">Awaiting DNA sequence...</div>
        <div class="metric-meta">Enter a sequence or select a preset example to compute class probabilities.</div>
    </div>
    """
    right = """
    <div class="panel-card-muted">
        <div class="card-index">02 / Reverse-Complement Consistency</div>
        <div class="metric-headline" style="color:#5C5A55;">—</div>
        <div class="metric-meta">Measures strand agreement, probability delta |ΔP|, and inference latency.</div>
    </div>
    """
    return left, right


def predict_sequence(raw_seq: str, task_label: str, model_label: str, progress=gr.Progress()):
    seq, err = validate_sequence(raw_seq)
    if err:
        err_html = f'<div class="alert-error"><strong>Input Validation Error:</strong> {html.escape(err)}</div>'
        empty_l, empty_r = render_empty_cards()
        return err_html, empty_l, empty_r

    model_key = LABEL_TO_MODEL[model_label]
    task_name = TASK_LABELS[task_label]
    spec = MODEL_SPECS[model_key]

    if progress is not None:
        progress(0.2, desc=f"Loading {spec['short']} (cached after first download)...")

    loaded, load_err = load_model_cached(model_key, task_name)
    if load_err:
        pre = get_precomputed_metrics(model_key, task_name)
        pre_html = (
            f"MCC: <strong>{pre['mcc_mean']:.4f} ± {pre['mcc_std']:.4f}</strong> · "
            f"Macro F1: <strong>{pre['f1_mean']:.4f}</strong> · "
            f"Accuracy: <strong>{pre['acc_mean']:.2f}%</strong> ({pre['seeds']} seeds)"
            if pre
            else "See Benchmark Results tab for precomputed metrics."
        )
        pred_card = f"""
        <div class="panel-card">
            <div class="card-index">01 / Hardware Notice · {html.escape(spec['short'])}</div>
            <div class="metric-headline status-warn">CPU Fallback: Precomputed Results Displayed</div>
            <div class="metric-meta" style="margin-bottom:10px;">{html.escape(load_err)}</div>
            <div class="metric-meta" style="border-top:1px solid #D6D3CB; padding-top:8px;">{pre_html}</div>
        </div>
        """
        rc_card = f"""
        <div class="panel-card-muted">
            <div class="card-index">02 / Architecture Metadata</div>
            <div class="metric-headline">{len(seq):,} bp · {html.escape(spec['short'])}</div>
            <div class="metric-meta">{html.escape(spec['arch'])}<br>Caduceus-PS is reverse-complement equivariant by parameter sharing.</div>
        </div>
        """
        return "", pred_card, rc_card

    model, tokenizer, device, status, max_tokens = loaded
    rc_seq = reverse_complement(seq)

    if progress is not None:
        progress(0.7, desc="Running forward & reverse-complement inference...")

    t0 = time.perf_counter()
    fwd_cls, fwd_prob = infer_one(model, tokenizer, device, seq, max_tokens)
    rc_cls, rc_prob = infer_one(model, tokenizer, device, rc_seq, max_tokens)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    names = {1: "Positive (Active Regulatory Element)", 0: "Negative (Background)"}
    pct = max(0.0, min(100.0, fwd_prob * 100.0))
    delta_p = abs(fwd_prob - rc_prob)
    agree = fwd_cls == rc_cls
    rc_cls_css = "status-ok" if agree else "status-warn"
    rc_txt = "CONSISTENT (Strand-Invariant Match)" if agree else "MISMATCH (Strand-Sensitive Flip)"
    trunc_note = (
        '<div class="metric-meta status-warn" style="margin-top:8px;">Note: NT v2 truncates sequences beyond ~12,000 bp (2,048 6-mer tokens).</div>'
        if (model_key == "nt_v2_100m" and len(seq) > 12000)
        else ""
    )

    pred_card = f"""
    <div class="panel-card">
        <div class="card-index">01 / Forward-Strand Prediction · {html.escape(task_name)}</div>
        <div class="metric-headline">{html.escape(names[fwd_cls])}</div>
        <div class="metric-meta">P(Positive) = <strong>{fwd_prob:.4f}</strong> · P(Negative) = <strong>{1.0 - fwd_prob:.4f}</strong></div>
        <div class="prob-track"><div class="prob-fill" style="width:{pct:.1f}%;"></div></div>
        <div class="metric-meta">{html.escape(status)}</div>
        {trunc_note}
    </div>
    """

    rc_card = f"""
    <div class="panel-card">
        <div class="card-index">02 / Reverse-Complement Consistency &amp; Latency</div>
        <div class="metric-headline {rc_cls_css}">{rc_txt}</div>
        <div class="metric-meta">RC Prediction: <strong>{html.escape(names[rc_cls])}</strong> (P = {rc_prob:.4f}) · |ΔP| = <strong>{delta_p:.4f}</strong></div>
        <div class="metric-meta" style="margin-top:8px; border-top:1px solid #E5E2DC; padding-top:8px;">
            Length: <strong>{len(seq):,} bp</strong> · Device: <strong>{device.upper()}</strong> · Latency: <strong>{elapsed_ms:.1f} ms</strong>
        </div>
    </div>
    """
    return "", pred_card, rc_card


def compare_models_side_by_side(
    raw_seq: str,
    task_label: str,
    selected_models: list[str],
    allow_download: bool = False,
    progress=gr.Progress(),
):
    seq, err = validate_sequence(raw_seq)
    if err:
        err_html = f'<div class="alert-error"><strong>Input Validation Error:</strong> {html.escape(err)}</div>'
        return err_html, render_empty_cards()[0]
    if not selected_models:
        err_html = '<div class="alert-error"><strong>Selection Error:</strong> Select at least one model to compare.</div>'
        return err_html, render_empty_cards()[0]

    task_name = TASK_LABELS[task_label]
    rc_seq = reverse_complement(seq)
    names = {1: "Positive (Active Regulatory Element)", 0: "Negative (Background)"}

    cards_html = []
    total = len(selected_models)
    for idx, model_label in enumerate(selected_models, start=1):
        model_key = LABEL_TO_MODEL[model_label]
        spec = MODEL_SPECS[model_key]
        if progress is not None:
            progress((idx - 0.5) / total, desc=f"Evaluating {spec['short']} ({idx}/{total})...")

        loaded, load_err = load_model_cached(model_key, task_name, allow_download=allow_download)

        if load_err:
            pre = get_precomputed_metrics(model_key, task_name)
            pre_line = (
                f"Precomputed ({task_name}, {pre['seeds']} seeds): <strong>{pre['mcc_mean']:.4f} ± {pre['mcc_std']:.4f} MCC</strong> · "
                f"<strong>{pre['acc_mean']:.2f}% Acc</strong>"
                if pre
                else "See Benchmark Results tab for precomputed metrics."
            )
            title_status = "CPU Fallback (Precomputed Benchmark)" if model_key == "caduceus_ps" else "Weights Not Cached Locally (Precomputed)"
            cards_html.append(
                f"""
                <div class="panel-card-muted">
                    <div class="card-index">{idx:02d} / {html.escape(spec['short'])} · {html.escape(spec['arch'])}</div>
                    <div class="metric-headline status-warn">{title_status}</div>
                    <div class="metric-meta" style="margin-bottom:8px;">{html.escape(load_err)}</div>
                    <div class="metric-meta" style="border-top:1px solid #D6D3CB; padding-top:8px;">{pre_line}</div>
                </div>
                """
            )
            continue

        model, tokenizer, device, status, max_tokens = loaded
        t0 = time.perf_counter()
        fwd_cls, fwd_prob = infer_one(model, tokenizer, device, seq, max_tokens)
        rc_cls, rc_prob = infer_one(model, tokenizer, device, rc_seq, max_tokens)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        pct = max(0.0, min(100.0, fwd_prob * 100.0))
        delta_p = abs(fwd_prob - rc_prob)
        agree = fwd_cls == rc_cls
        rc_cls_css = "status-ok" if agree else "status-warn"
        rc_txt = "MATCH (Strand-Invariant)" if agree else "MISMATCH (Strand Flip)"
        trunc_warn = (
            '<div class="metric-meta status-warn" style="margin-top:6px;">Truncated at ~12,000 bp (2,048 6-mer token limit).</div>'
            if (model_key == "nt_v2_100m" and len(seq) > 12000)
            else ""
        )

        cards_html.append(
            f"""
            <div class="panel-card">
                <div class="card-index">{idx:02d} / {html.escape(spec['short'])} · {html.escape(spec['arch'])}</div>
                <div class="metric-headline">{html.escape(names[fwd_cls])} · P(Pos) = {fwd_prob:.4f}</div>
                <div class="prob-track"><div class="prob-fill" style="width:{pct:.1f}%;"></div></div>
                <div class="metric-meta">
                    RC Check: <strong class="{rc_cls_css}">{rc_txt}</strong> (RC P = {rc_prob:.4f} · |ΔP| = {delta_p:.4f})
                </div>
                <div class="metric-meta" style="margin-top:6px; border-top:1px solid #E5E2DC; padding-top:6px;">
                    Latency: <strong>{elapsed_ms:.1f} ms</strong> · Device: <strong>{device.upper()}</strong> · {html.escape(status)}
                </div>
                {trunc_warn}
            </div>
            """
        )

    grid_html = f'<div style="display:grid; grid-template-columns:1fr; gap:10px;">{"".join(cards_html)}</div>'
    return "", grid_html


def get_results_dataframe() -> pd.DataFrame:
    csv_path = os.path.join(ROOT_DIR, "results", "tier1.csv")
    if not os.path.exists(csv_path):
        return pd.DataFrame({"Notice": ["results/tier1.csv not found."]})
    df = pd.read_csv(csv_path).drop_duplicates(subset=["model", "task", "seed"])
    agg = (
        df.groupby(["task", "model"])
        .agg(
            mcc_mean=("mcc", "mean"),
            mcc_std=("mcc", "std"),
            f1_mean=("f1", "mean"),
            f1_std=("f1", "std"),
            acc_mean=("accuracy", "mean"),
            acc_std=("accuracy", "std"),
            seeds=("seed", "count"),
        )
        .reset_index()
    )
    agg["MCC (Mean ± Std)"] = agg.apply(lambda r: f"{r['mcc_mean']:.4f} ± {r['mcc_std']:.4f}", axis=1)
    agg["Macro F1 (Mean ± Std)"] = agg.apply(lambda r: f"{r['f1_mean']:.4f} ± {r['f1_std']:.4f}", axis=1)
    agg["Accuracy"] = agg.apply(lambda r: f"{r['acc_mean'] * 100:.2f}% ± {r['acc_std'] * 100:.2f}%", axis=1)
    return agg[["task", "model", "MCC (Mean ± Std)", "Macro F1 (Mean ± Std)", "Accuracy", "seeds"]].rename(
        columns={"task": "Task", "model": "Model", "seeds": "Seeds"}
    )


def get_comparison_plot_path() -> str | None:
    fig_path = os.path.join(ROOT_DIR, "figures", "tier1_comparison.png")
    return fig_path if os.path.exists(fig_path) else None


def list_parquet_files() -> list[str]:
    pattern = os.path.join(ROOT_DIR, "results", "predictions", "*.parquet")
    return sorted(os.path.basename(p) for p in glob.glob(pattern))


def inspect_parquet_predictions(filename: str, filter_mode: str):
    if not filename:
        return "No Parquet files found in results/predictions/.", pd.DataFrame()
    path = os.path.join(ROOT_DIR, "results", "predictions", filename)
    if not os.path.exists(path):
        return f"File not found: {filename}", pd.DataFrame()

    df = pd.read_parquet(path)
    df["sample_idx"] = df.index
    df["correct"] = df["pred"] == df["label"]
    df["confidence"] = df["prob_1"].apply(lambda p: max(p, 1.0 - p))

    acc = df["correct"].mean() * 100.0
    pos_rate = df["pred"].mean() * 100.0
    summary = (
        f"`ARTIFACT: {filename}` · `SAMPLES: {len(df):,}` · `Test Accuracy: {acc:.2f}%` · "
        f"`Positive Rate: {pos_rate:.1f}%`"
    )

    if filter_mode == "Misclassified Only":
        view = df[~df["correct"]]
    elif filter_mode == "Highest Confidence":
        view = df.sort_values("confidence", ascending=False)
    else:
        view = df

    cols = ["sample_idx", "label", "pred", "prob_1", "confidence", "correct"]
    return summary, view[cols].head(50)


EXAMPLE_PROMOTER = (
    "GGCGGAGCGCTATAAAAGGGCCGGGCGCGGTGGCTCACGCCTGTAATCCCAGCACTTTGGGAGGCCGAGGCGGGCGGATCACGAGGTCAGGAGATCGAGACC"
    "ATCCTGGCTAACACGGTGAAACCCCGTCTCTACTAAAAATACAAAAAATTAGCCGGGCGTGGTGGCGGGCGCCTGTAGTCCCAGCTACTCGGGAGGCTGAGG"
    "CAGGAGAATGGCGTGAACCCGGGAGGCGGAGCTTGCAGTGAGCCGAGATCGCGCCACTGCACTCCAGCCTGGGCGACAGAGCGAGACTCCGTCTCAAAAAAA"
)
EXAMPLE_NON_PROMOTER = (
    "TGCATGCATGCATGCATCGATCGATCGATCGATCGATCGATCGATCGTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCATCGATCGATCGATCGATCGATC"
    "GCTAGCTAGCTAGCTAGCTAGCATCGATCGATCGATCGATCGATCGATCGTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCATCGATCGATCGATCGATCG"
    "ATCGATCGATCGATCGTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCATCGATCGATCGATCGATCGATCGATCGTAGCTAGCTAGCTAGCTAGCTAGCTA"
)
EXAMPLE_LONG_2K = ("ACGTACGTAGCTAGCTAGCATCGATCGATCGTAGCTAGCTAGCATCGATCGATC" * 40)[:2000]


def build_demo() -> gr.Blocks:
    hw_status = (
        f"GPU: {torch.cuda.get_device_name(0)}"
        if torch.cuda.is_available()
        else "CPU (HyenaDNA & NT v2 Live · Caduceus Precomputed)"
    )
    init_left, init_right = render_empty_cards()
    parquet_choices = list_parquet_files()

    with gr.Blocks(title="DNA Long-Context Model Benchmark") as demo:
        gr.HTML(
            f"""
            <div class="editorial-header">
                <div class="editorial-header-main">
                    <div class="editorial-kicker">BENCHMARK REPORT · SERIES 01</div>
                    <h1 class="editorial-title">Do sub-quadratic DNA models use long context?</h1>
                    <p class="editorial-lead">
                        An empirical comparison of <strong>Caduceus-PS</strong> (BiMamba) and <strong>HyenaDNA</strong> (long convolutions)
                        against <strong>Nucleotide Transformer v2</strong> under matched compute budgets, fixed splits, and reverse-complement checks.
                    </p>
                </div>
                <div class="editorial-ledger">
                    <div class="ledger-row">
                        <span class="ledger-key">Runtime</span>
                        <span class="ledger-val">{html.escape(hw_status)}</span>
                    </div>
                    <div class="ledger-row">
                        <span class="ledger-key">Context Limit</span>
                        <span class="ledger-val">32,768 bp (Demo)</span>
                    </div>
                    <div class="ledger-row">
                        <span class="ledger-key">Verified Runs</span>
                        <span class="ledger-val">18 Checkpoints · 3 Seeds</span>
                    </div>
                    <div class="ledger-row">
                        <span class="ledger-key">Tasks</span>
                        <span class="ledger-val">promoter_all · enhancers</span>
                    </div>
                </div>
            </div>
            """
        )

        with gr.Tabs():
            with gr.Tab("01 / Side-by-Side Comparison & RC Check"):
                err_banner = gr.HTML("", elem_classes=["no-spinner"])
                with gr.Row():
                    with gr.Column(scale=6):
                        seq_box = gr.Textbox(
                            label=f"DNA Sequence (A / C / G / T / N · max {MAX_SEQ_LEN:,} bp)",
                            placeholder="Paste a DNA sequence here or load a sample sequence below...",
                            lines=7,
                            elem_classes=["dna-input"],
                        )
                        seq_stats = gr.Markdown(compute_seq_stats(""))
                        task_dropdown = gr.Dropdown(
                            choices=list(TASK_LABELS.keys()),
                            value="Promoter Detection (promoter_all)",
                            label="Genomic Task",
                        )
                        model_checks = gr.CheckboxGroup(
                            choices=[v["label"] for v in MODEL_SPECS.values()],
                            value=[v["label"] for v in MODEL_SPECS.values()],
                            label="Models to Compare Simultaneously",
                        )
                        allow_dl_check = gr.Checkbox(
                            value=False,
                            label="Download uncached HF weights if missing (NT v2 is ~392 MB)",
                        )
                        with gr.Row():
                            submit_btn = gr.Button("Compare All Selected Models", variant="primary", scale=3)
                            clear_btn = gr.Button("Clear", variant="secondary", scale=1)

                    with gr.Column(scale=6):
                        comparison_html = gr.HTML(init_left)

                all_models = [v["label"] for v in MODEL_SPECS.values()]
                gr.Examples(
                    examples=[
                        [EXAMPLE_PROMOTER, "Promoter Detection (promoter_all)", all_models],
                        [EXAMPLE_NON_PROMOTER, "Promoter Detection (promoter_all)", all_models],
                        [EXAMPLE_LONG_2K, "Enhancer Detection (enhancers)", all_models],
                    ],
                    inputs=[seq_box, task_dropdown, model_checks],
                    label="Sample Sequences (Promoter, Background Repeat, 2,000 bp Sequence)",
                )

                seq_box.change(fn=compute_seq_stats, inputs=seq_box, outputs=seq_stats)
                submit_btn.click(
                    fn=compare_models_side_by_side,
                    inputs=[seq_box, task_dropdown, model_checks, allow_dl_check],
                    outputs=[err_banner, comparison_html],
                    show_progress="minimal",
                )
                clear_btn.click(
                    fn=lambda: ("", compute_seq_stats(""), "", init_left),
                    outputs=[seq_box, seq_stats, err_banner, comparison_html],
                )

            with gr.Tab("02 / Empirical Benchmarks"):
                gr.HTML(
                    """
                    <div class="editorial-split">
                        <div class="findings-col">
                            <div class="finding-item">
                                <span class="finding-num">01 /</span>
                                <span class="finding-title">Short-Context Parity (Hypothesis H1 Supported)</span>
                                <div class="finding-desc">All three architectures stay within 0.044 MCC on localized 1k-bp regulatory tasks under equal step budgets.</div>
                            </div>
                            <div class="finding-item">
                                <span class="finding-num">02 /</span>
                                <span class="finding-title">Promoters: NT v2 leads at 0.9380 ± 0.0034 MCC</span>
                                <div class="finding-desc">Achieves 96.90% accuracy across 5,920 held-out test sequences, with Caduceus-PS close at 0.9116 MCC.</div>
                            </div>
                            <div class="finding-item">
                                <span class="finding-num">03 /</span>
                                <span class="finding-title">Enhancers: Caduceus-PS leads at 0.4821 ± 0.0129 MCC</span>
                                <div class="finding-desc">Outperforms NT v2 (0.4417 MCC) by +4.04 points via reverse-complement equivariant BiMamba layers.</div>
                            </div>
                        </div>
                        <div class="protocol-col">
                            <div class="card-index">Frozen Experimental Protocol</div>
                            <div class="ledger-row"><span class="ledger-key">Splits</span><span class="ledger-val">Deterministic · Hash Verified</span></div>
                            <div class="ledger-row"><span class="ledger-key">Seeds</span><span class="ledger-val">0, 1, 2 (Mean ± Std)</span></div>
                            <div class="ledger-row"><span class="ledger-key">Tuning</span><span class="ledger-val">Validation-Only (3-LR Grid)</span></div>
                            <div class="ledger-row"><span class="ledger-key">Budget</span><span class="ledger-val">Matched Optimizer Steps</span></div>
                            <div class="ledger-row"><span class="ledger-key">Tokenisation</span><span class="ledger-val">1-nt vs 6-mer Documented</span></div>
                        </div>
                    </div>
                    """
                )
                gr.Markdown("#### Tier 1 Summary Table (`results/tier1.csv`)")
                table_out = gr.Dataframe(value=get_results_dataframe(), interactive=False)
                refresh_btn = gr.Button("Refresh Table", variant="secondary")

                gr.Markdown("#### Comparison Figure (`figures/tier1_comparison.png`)")
                plot_out = gr.Image(value=get_comparison_plot_path(), label="Tier 1 MCC Comparison (300 DPI)", type="filepath")
                refresh_btn.click(fn=get_results_dataframe, outputs=table_out)

            with gr.Tab("03 / Parquet Prediction Audit"):
                gr.Markdown(
                    "Inspect raw held-out test predictions (`prob_1`, `pred`, `label`) saved across all 18 Tier-1 runs in `results/predictions/`."
                )
                with gr.Row():
                    pq_dropdown = gr.Dropdown(
                        choices=parquet_choices,
                        value=parquet_choices[0] if parquet_choices else None,
                        label="Prediction Artifact (.parquet)",
                        scale=3,
                    )
                    pq_filter = gr.Radio(
                        choices=["All Samples (Top 50)", "Misclassified Only", "Highest Confidence"],
                        value="All Samples (Top 50)",
                        label="Filter",
                        scale=2,
                    )
                init_pq_summary, init_pq_df = (
                    inspect_parquet_predictions(parquet_choices[0], "All Samples (Top 50)")
                    if parquet_choices
                    else ("No Parquet files found in results/predictions/.", pd.DataFrame())
                )
                pq_summary = gr.Markdown(init_pq_summary)
                pq_table = gr.Dataframe(value=init_pq_df, interactive=False)

                pq_dropdown.change(fn=inspect_parquet_predictions, inputs=[pq_dropdown, pq_filter], outputs=[pq_summary, pq_table])
                pq_filter.change(fn=inspect_parquet_predictions, inputs=[pq_dropdown, pq_filter], outputs=[pq_summary, pq_table])

        gr.HTML(
            """
            <div class="footer-colophon">
                <div>
                    <strong>Disclaimer:</strong> This demo is a research and education tool. It is not a medical device and must not be used for diagnosis or clinical decisions.<br>
                    <strong>Privacy:</strong> User DNA sequences are processed strictly in memory and are never stored or logged.
                </div>
                <div>
                    <strong>Upstream Models &amp; Licenses:</strong><br>
                    Nucleotide Transformer v2 (InstaDeepAI, CC-BY-NC-SA-4.0) · HyenaDNA (LongSafari, Apache-2.0) · Caduceus-PS (Kuleshov Group, Apache-2.0).
                </div>
            </div>
            """
        )

    return demo


if __name__ == "__main__":
    app = build_demo()
    app.launch(theme=CUSTOM_THEME, css=CUSTOM_CSS)
