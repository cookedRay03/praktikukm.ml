"""
Backend Flask untuk Aplikasi Web AI:
Klasifikasi Domain Akademik Teks Materi Pembelajaran
(BiLSTM-Attention, DistilBERT, Soft-Voting Ensemble + XAI LIME).

Menjalankan secara lokal:
    python web/app.py
Lalu buka: http://127.0.0.1:5000
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
from flask import Flask, jsonify, render_template, request, send_from_directory

# Import torch / transformers secara aman agar halaman tetap bisa dibuka
# meskipun environment hanya memasang dependensi ringan untuk preview UI.
try:
    import torch
    import torch.nn as nn

    TORCH_AVAILABLE = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False

try:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    TRANSFORMERS_AVAILABLE = True
except ImportError:
    AutoModelForSequenceClassification = None  # type: ignore[assignment]
    AutoTokenizer = None  # type: ignore[assignment]
    TRANSFORMERS_AVAILABLE = False

try:
    from lime.lime_text import LimeTextExplainer

    LIME_AVAILABLE = True
except ImportError:
    LimeTextExplainer = None  # type: ignore[assignment]
    LIME_AVAILABLE = False


# ---------------------------------------------------------------------------
# Path konfigurasi (relatif terhadap root workspace)
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "Outputs" / "models"
EVAL_DIR = ROOT_DIR / "Outputs" / "eval"
EDA_DIR = ROOT_DIR / "Outputs" / "eda"
DATA_DIR = ROOT_DIR / "Outputs" / "data"

TOKEN_RE = re.compile(r"[a-zA-Z0-9']+")
RE_LEADING_HEADER = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:\*{1,2})?\d+(?:\.\d+)*\.?\s+[^\n]{3,160}(?:\*{1,2})?\s*$"
)
RE_MULTI_SPACE = re.compile(r"[ \t]+")
RE_MULTI_NEWLINE = re.compile(r"\n{3,}")

DEFAULT_LABELS = [
    "Computer Science & Engineering",
    "Mathematics & Statistics",
    "Natural Sciences",
    "Health & Medicine",
    "Social Sciences & Business",
    "Humanities & Arts",
]

# Preset contoh cepat (1 per domain akademik) untuk kemudahan demo
PRESET_EXAMPLES = [
    {
        "label": "Computer Science & Engineering",
        "title": "Binary Search Trees & Complexity",
        "text": (
            "A binary search tree is a fundamental data structure in computer science where each node "
            "stores a key greater than all keys in its left subtree and smaller than all keys in its right subtree. "
            "When balanced using algorithms such as AVL or red-black trees, lookup, insertion, and deletion "
            "operations run in logarithmic time complexity O(log n). Modern software systems, databases, "
            "and compilers frequently combine tree structures with hash tables and caching strategies to "
            "optimize memory efficiency and runtime performance."
        ),
    },
    {
        "label": "Mathematics & Statistics",
        "title": "Eigenvalues & Bayes' Theorem",
        "text": (
            "In linear algebra, an eigenvector of a square matrix A is a nonzero vector whose direction "
            "remains unchanged when transformed by A, scaled only by its corresponding eigenvalue lambda. "
            "Solving the characteristic polynomial det(A - lambda I) = 0 yields the eigenvalues needed for "
            "diagonalization and principal component analysis. Alongside algebraic proofs, probability theory "
            "uses Bayes' theorem and conditional expectation to update statistical estimates from observed "
            "samples, enabling rigorous hypothesis testing and regression inference."
        ),
    },
    {
        "label": "Natural Sciences",
        "title": "Photosynthesis & Cellular Energy",
        "text": (
            "Photosynthesis converts solar radiation into chemical energy inside the chloroplasts of plants "
            "and algae. During the light-dependent reactions along the thylakoid membrane, photons excite "
            "chlorophyll molecules, splitting water into oxygen gas, protons, and electrons while synthesizing "
            "ATP and NADPH. The Calvin cycle then fixes atmospheric carbon dioxide into glucose molecules. "
            "This biochemical pathway drives primary productivity across terrestrial ecosystems and regulates "
            "global carbon and oxygen cycles on Earth."
        ),
    },
    {
        "label": "Health & Medicine",
        "title": "Vaccination & Immune Response",
        "text": (
            "Vaccination trains the human adaptive immune system to recognize specific pathogens before an "
            "actual clinical infection occurs. When a vaccine introduces an inactivated virus, subunit protein, "
            "or mRNA antigen, dendritic cells present it to helper T cells and stimulate B lymphocytes to "
            "produce neutralizing antibodies. Memory cells remain in circulation for years, reducing severe "
            "disease, hospitalization, and mortality during outbreaks. Public health programs monitor vaccine "
            "efficacy and adverse events through randomized clinical trials and epidemiological surveillance."
        ),
    },
    {
        "label": "Social Sciences & Business",
        "title": "Supply, Demand & Monetary Policy",
        "text": (
            "In macroeconomics, central banks adjust interest rates and money supply to balance inflation "
            "against unemployment over the business cycle. When aggregate demand expands faster than economic "
            "output, consumer prices rise and households experience reduced purchasing power. Conversely, "
            "recessions weaken corporate investment and labor markets, prompting fiscal stimulus and regulatory "
            "interventions. Policymakers analyze consumer behavior, income inequality, and international trade "
            "balances to design sustainable public policies and competitive market institutions."
        ),
    },
    {
        "label": "Humanities & Arts",
        "title": "Renaissance Literature & Aesthetics",
        "text": (
            "The European Renaissance marked a profound cultural revival in literature, philosophy, painting, "
            "and architecture during the fifteenth and sixteenth centuries. Inspired by classical Greek and "
            "Roman manuscripts, humanist writers explored individual identity, moral virtue, and civic duty "
            "through poetry, essays, and theatrical drama. Visual artists perfected linear perspective and "
            "chiaroscuro shading to create lifelike compositions, while patronage from merchants and religious "
            "institutions reshaped museums, music, and historical memory for centuries."
        ),
    },
]


def clean_input_text(raw_text: str) -> str:
    """Preprocessing ringan identik dengan Programs/prepare_data.py."""
    text = str(raw_text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return ""
    lines = text.split("\n", 1)
    if len(lines) == 2 and len(lines[0].strip()) <= 180 and RE_LEADING_HEADER.match(lines[0].strip()):
        text = lines[1].strip()
    text = "\n".join(RE_MULTI_SPACE.sub(" ", ln).strip() for ln in text.split("\n"))
    return RE_MULTI_NEWLINE.sub("\n\n", text).strip()


# ---------------------------------------------------------------------------
# Arsitektur BiLSTM-Attention (identik dengan Programs/01_train_bilstm.ipynb)
# ---------------------------------------------------------------------------
if TORCH_AVAILABLE:

    class BiLSTMAttentionClassifier(nn.Module):
        def __init__(
            self,
            vocab_size: int,
            embed_dim: int = 192,
            hidden_size: int = 128,
            num_layers: int = 2,
            num_classes: int = 6,
            dropout: float = 0.3,
            use_attention: bool = True,
            pad_idx: int = 0,
        ):
            super().__init__()
            self.use_attention = use_attention
            self.pad_idx = pad_idx
            self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
            self.embed_drop = nn.Dropout(dropout * 0.6)
            self.lstm = nn.LSTM(
                input_size=embed_dim,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                bidirectional=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )
            feat_dim = hidden_size * 2
            if use_attention:
                self.attn = nn.Sequential(
                    nn.Linear(feat_dim, feat_dim // 2),
                    nn.Tanh(),
                    nn.Linear(feat_dim // 2, 1),
                )
            self.norm = nn.LayerNorm(feat_dim)
            self.fc_drop = nn.Dropout(dropout)
            self.classifier = nn.Linear(feat_dim, num_classes)

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            mask = input_ids != self.pad_idx
            emb = self.embed_drop(self.embedding(input_ids))
            out, _ = self.lstm(emb)
            if self.use_attention:
                scores = self.attn(out).squeeze(-1).masked_fill(~mask, -1e4)
                weights = torch.softmax(scores, dim=1)
                pooled = torch.bmm(weights.unsqueeze(1), out).squeeze(1)
            else:
                denom = mask.sum(dim=1, keepdim=True).clamp(min=1)
                pooled = (out * mask.unsqueeze(-1)).sum(dim=1) / denom
            return self.classifier(self.fc_drop(self.norm(pooled)))


# ---------------------------------------------------------------------------
# Model Manager (memuat model yang tersedia secara aman tanpa crash)
# ---------------------------------------------------------------------------
class ModelManager:
    def __init__(self) -> None:
        self.device = torch.device("cuda" if (TORCH_AVAILABLE and torch.cuda.is_available()) else "cpu") if TORCH_AVAILABLE else None
        self.label_names: list[str] = list(DEFAULT_LABELS)
        self.bilstm_model: Any = None
        self.bilstm_vocab: dict[str, int] = {}
        self.bilstm_cfg: dict[str, Any] = {}
        self.bert_model: Any = None
        self.bert_tokenizer: Any = None
        self.ensemble_weight_bert: float = 0.7
        self.load_errors: dict[str, str] = {}
        self.load_all()

    def load_all(self) -> None:
        # Label map
        lm_path = MODELS_DIR / "label_map.json"
        if lm_path.exists():
            lm = json.loads(lm_path.read_text(encoding="utf-8"))
            self.label_names = [lm["id2label"][str(i)] for i in range(len(lm["id2label"]))]

        # Ensemble config
        ens_cfg_path = EVAL_DIR / "ensemble_config.json"
        if ens_cfg_path.exists():
            ec = json.loads(ens_cfg_path.read_text(encoding="utf-8"))
            self.ensemble_weight_bert = float(ec.get("weight_distilbert", 0.7))

        # Muat BiLSTM-Attention
        bi_dir = MODELS_DIR / "bilstm"
        bi_ckpt = bi_dir / "best_bilstm.pt"
        bi_vocab_p = bi_dir / "vocab.json"
        bi_cfg_p = bi_dir / "config.json"
        if TORCH_AVAILABLE and bi_ckpt.exists() and bi_vocab_p.exists() and bi_cfg_p.exists():
            try:
                cfg = json.loads(bi_cfg_p.read_text(encoding="utf-8"))
                vocab = json.loads(bi_vocab_p.read_text(encoding="utf-8"))
                model = BiLSTMAttentionClassifier(
                    vocab_size=cfg["vocab_size"],
                    embed_dim=cfg["embed_dim"],
                    hidden_size=cfg["hidden_size"],
                    num_layers=cfg["num_layers"],
                    num_classes=cfg.get("num_classes", len(self.label_names)),
                    dropout=cfg["dropout"],
                    use_attention=cfg.get("use_attention", True),
                    pad_idx=cfg.get("pad_idx", 0),
                ).to(self.device)
                state = torch.load(bi_ckpt, map_location=self.device, weights_only=True)
                model.load_state_dict(state)
                model.eval()
                self.bilstm_model = model
                self.bilstm_vocab = vocab
                self.bilstm_cfg = cfg
            except Exception as exc:  # pragma: no cover
                self.load_errors["bilstm"] = str(exc)
        elif not bi_ckpt.exists():
            self.load_errors["bilstm"] = "File Outputs/models/bilstm/best_bilstm.pt belum tersedia (download dari Google Drive)."

        # Muat DistilBERT
        bert_dir = MODELS_DIR / "distilbert"
        if TORCH_AVAILABLE and TRANSFORMERS_AVAILABLE and (bert_dir / "config.json").exists():
            try:
                self.bert_tokenizer = AutoTokenizer.from_pretrained(str(bert_dir))
                self.bert_model = AutoModelForSequenceClassification.from_pretrained(str(bert_dir)).to(self.device)
                self.bert_model.eval()
            except Exception as exc:  # pragma: no cover
                self.load_errors["distilbert"] = str(exc)
        elif not (bert_dir / "config.json").exists():
            self.load_errors["distilbert"] = "Folder Outputs/models/distilbert/ belum tersedia (download dari Google Drive)."

    def available_models(self) -> dict[str, bool]:
        has_bi = self.bilstm_model is not None
        has_be = self.bert_model is not None
        return {
            "bilstm": has_bi,
            "distilbert": has_be,
            "ensemble": has_bi and has_be,
        }

    def predict_bilstm_batch(self, texts: list[str]) -> np.ndarray:
        max_len = int(self.bilstm_cfg.get("max_len", 256))
        pad_idx = int(self.bilstm_cfg.get("pad_idx", 0))
        unk_idx = int(self.bilstm_cfg.get("unk_idx", 1))
        arr = np.full((len(texts), max_len), pad_idx, dtype=np.int64)
        for i, t in enumerate(texts):
            for j, tok in enumerate(TOKEN_RE.findall(str(t).lower())[:max_len]):
                arr[i, j] = self.bilstm_vocab.get(tok, unk_idx)
        out_probs: list[np.ndarray] = []
        with torch.no_grad():
            for s in range(0, len(arr), 64):
                x = torch.from_numpy(arr[s : s + 64]).to(self.device)
                logits = self.bilstm_model(x)
                out_probs.append(torch.softmax(logits, dim=1).cpu().numpy())
        return np.vstack(out_probs)

    def predict_bert_batch(self, texts: list[str]) -> np.ndarray:
        out_probs: list[np.ndarray] = []
        with torch.no_grad():
            for s in range(0, len(texts), 32):
                enc = self.bert_tokenizer(
                    texts[s : s + 32],
                    truncation=True,
                    max_length=256,
                    padding=True,
                    return_tensors="pt",
                ).to(self.device)
                logits = self.bert_model(**enc).logits
                out_probs.append(torch.softmax(logits, dim=1).cpu().numpy())
        return np.vstack(out_probs)

    def format_prediction(self, probs: np.ndarray, display_name: str, model_key: str, latency_ms: float) -> dict[str, Any]:
        top_idx = int(np.argmax(probs))
        ranking = [
            {"label_id": i, "label": self.label_names[i], "probability": round(float(probs[i]), 4)}
            for i in range(len(self.label_names))
        ]
        ranking.sort(key=lambda r: r["probability"], reverse=True)
        return {
            "model_key": model_key,
            "model_name": display_name,
            "predicted_id": top_idx,
            "predicted_label": self.label_names[top_idx],
            "confidence": round(float(probs[top_idx]), 4),
            "latency_ms": round(float(latency_ms), 2),
            "probabilities": ranking,
        }

    def predict(self, text: str, mode: str = "compare") -> dict[str, Any]:
        avail = self.available_models()
        results: list[dict[str, Any]] = []
        probs_bi = None
        probs_be = None
        lat_bi = 0.0
        lat_be = 0.0

        want_bi = mode in ("bilstm", "ensemble", "compare") and avail["bilstm"]
        want_be = mode in ("distilbert", "ensemble", "compare") and avail["distilbert"]

        if want_bi:
            t0 = time.perf_counter()
            probs_bi = self.predict_bilstm_batch([text])[0]
            lat_bi = (time.perf_counter() - t0) * 1000
            if mode in ("bilstm", "compare"):
                results.append(self.format_prediction(probs_bi, "BiLSTM-Attention", "bilstm", lat_bi))

        if want_be:
            t0 = time.perf_counter()
            probs_be = self.predict_bert_batch([text])[0]
            lat_be = (time.perf_counter() - t0) * 1000
            if mode in ("distilbert", "compare"):
                results.append(self.format_prediction(probs_be, "DistilBERT", "distilbert", lat_be))

        if mode in ("ensemble", "compare") and probs_bi is not None and probs_be is not None:
            w = self.ensemble_weight_bert
            probs_ens = w * probs_be + (1.0 - w) * probs_bi
            results.append(
                self.format_prediction(
                    probs_ens,
                    f"Soft-Voting Ensemble (BERT {w:.2f} / BiLSTM {1 - w:.2f})",
                    "ensemble",
                    lat_bi + lat_be,
                )
            )

        return {"results": results, "available": avail}


def load_json_safe(path: Path) -> Any:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def list_existing_charts(folder: Path, filenames: list[str], prefix: str) -> list[dict[str, str]]:
    items = []
    for fname, title in filenames:
        if (folder / fname).exists():
            items.append({"title": title, "url": f"/{prefix}/{fname}"})
    return items


# ---------------------------------------------------------------------------
# Inisialisasi Flask
# ---------------------------------------------------------------------------
app = Flask(__name__)
manager = ModelManager()


@app.route("/")
def index():
    return render_template("index.html", presets=PRESET_EXAMPLES)


@app.route("/outputs/eval/<path:filename>")
def serve_eval_asset(filename: str):
    return send_from_directory(EVAL_DIR, filename)


@app.route("/outputs/eda/<path:filename>")
def serve_eda_asset(filename: str):
    return send_from_directory(EDA_DIR, filename)


@app.route("/api/status")
def api_status():
    comparison = load_json_safe(EVAL_DIR / "comparison.json") or []
    split_summary = load_json_safe(DATA_DIR / "split_summary.json")
    eda_summary = load_json_safe(EDA_DIR / "eda_summary.json")
    labeling_summary = load_json_safe(EDA_DIR / "labeling_summary.json")
    ensemble_cfg = load_json_safe(EVAL_DIR / "ensemble_config.json")

    eval_charts = list_existing_charts(
        EVAL_DIR,
        [
            ("01_model_comparison_bar.png", "Perbandingan Metrik Model"),
            ("02_confusion_matrices.png", "Confusion Matrix (Normalized)"),
            ("03_per_class_f1.png", "F1-Score per Domain Akademik"),
            ("04_roc_curves.png", "Kurva ROC One-vs-Rest"),
            ("05_efficiency_vs_accuracy.png", "Trade-off Efisiensi vs Macro-F1"),
            ("bilstm_learning_curve.png", "Kurva Training BiLSTM-Attention"),
            ("distilbert_learning_curve.png", "Kurva Training DistilBERT"),
        ],
        "outputs/eval",
    )
    eda_charts = list_existing_charts(
        EDA_DIR,
        [
            ("07_split_distribution_75k.png", "Distribusi Split 75k Baris (Group Split)"),
            ("label_distribution.png", "Distribusi Hasil Labeling 255k Baris"),
            ("02_token_length_distribution.png", "Distribusi Panjang Token"),
            ("04_top_courses.png", "Top 20 Judul Kursus"),
        ],
        "outputs/eda",
    )

    return jsonify(
        {
            "available_models": manager.available_models(),
            "device": str(manager.device) if manager.device else "unavailable",
            "lime_available": LIME_AVAILABLE,
            "load_errors": manager.load_errors,
            "label_names": manager.label_names,
            "ensemble_config": ensemble_cfg,
            "comparison": comparison,
            "split_summary": split_summary,
            "eda_summary": eda_summary,
            "labeling_summary": labeling_summary,
            "eval_charts": eval_charts,
            "eda_charts": eda_charts,
        }
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(silent=True) or {}
    raw_text = payload.get("text", "")
    mode = str(payload.get("model", "compare")).lower()
    if mode not in ("compare", "bilstm", "distilbert", "ensemble"):
        mode = "compare"

    cleaned = clean_input_text(raw_text)
    word_count = len(cleaned.split())
    if not cleaned:
        return jsonify({"error": "Teks tidak boleh kosong. Masukkan paragraf materi berbahasa Inggris."}), 400
    if word_count < 5:
        return jsonify({"error": "Teks terlalu pendek (minimal 5 kata) agar prediksi bermakna."}), 400

    avail = manager.available_models()
    if not (avail["bilstm"] or avail["distilbert"]):
        return (
            jsonify(
                {
                    "error": (
                        "Model terlatih belum ditemukan di folder Outputs/models/. "
                        "Jalankan notebook Colab T4, lalu download folder Outputs/models/ dari Google Drive."
                    ),
                    "load_errors": manager.load_errors,
                }
            ),
            503,
        )

    res = manager.predict(cleaned, mode=mode)
    if not res["results"]:
        return jsonify({"error": f"Model '{mode}' belum tersedia.", "available": avail}), 400

    return jsonify(
        {
            "word_count": word_count,
            "mode": mode,
            "results": res["results"],
            "cleaned_preview": cleaned[:220] + ("..." if len(cleaned) > 220 else ""),
        }
    )


@app.route("/api/explain", methods=["POST"])
def api_explain():
    if not LIME_AVAILABLE:
        return jsonify({"error": "Library 'lime' belum terpasang. Jalankan: pip install lime"}), 503

    payload = request.get_json(silent=True) or {}
    raw_text = payload.get("text", "")
    model_key = str(payload.get("model", "distilbert")).lower()

    cleaned = clean_input_text(raw_text)
    if len(cleaned.split()) < 5:
        return jsonify({"error": "Masukkan minimal 5 kata untuk menjalankan penjelasan LIME."}), 400

    avail = manager.available_models()
    if model_key == "distilbert" and not avail["distilbert"]:
        model_key = "bilstm" if avail["bilstm"] else ""
    elif model_key == "bilstm" and not avail["bilstm"]:
        model_key = "distilbert" if avail["distilbert"] else ""
    elif model_key not in ("bilstm", "distilbert"):
        model_key = "distilbert" if avail["distilbert"] else ("bilstm" if avail["bilstm"] else "")

    if not model_key:
        return jsonify({"error": "Belum ada model terlatih yang tersedia untuk dijelaskan LIME."}), 503

    predict_fn = manager.predict_bert_batch if model_key == "distilbert" else manager.predict_bilstm_batch
    snippet = cleaned[:1000]
    t0 = time.perf_counter()
    explainer = LimeTextExplainer(class_names=manager.label_names, random_state=42)
    exp = explainer.explain_instance(
        snippet,
        predict_fn,
        num_features=12,
        num_samples=120,
        top_labels=1,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000

    top_id = int(exp.top_labels[0])
    features = [{"word": w, "weight": round(float(wt), 4)} for w, wt in exp.as_list(label=top_id)]
    probs = predict_fn([snippet])[0]

    return jsonify(
        {
            "model_key": model_key,
            "model_name": "DistilBERT" if model_key == "distilbert" else "BiLSTM-Attention",
            "predicted_label": manager.label_names[top_id],
            "confidence": round(float(probs[top_id]), 4),
            "elapsed_ms": round(float(elapsed_ms), 1),
            "snippet": snippet,
            "features": features,
        }
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    print(f"Menjalankan EduDomain AI Web di http://127.0.0.1:{port} ...")
    app.run(host="0.0.0.0", port=port, debug=debug)
