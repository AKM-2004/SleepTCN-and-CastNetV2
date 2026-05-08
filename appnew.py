"""
NeuroSense — Stress & Sleep Stage Detection Dashboard
======================================================
Upload a 60-sec epoch for stress detection and/or a 30-sec epoch for
sleep stage classification. Both models run locally using your saved weights.

Requirements:
    pip install streamlit torch numpy scipy scikit-learn matplotlib seaborn pandas
Run:
    streamlit run app.py
"""

import os
import warnings
import collections
warnings.filterwarnings("ignore")

import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from scipy.signal import butter, filtfilt
from scipy.signal import iirnotch

import torch
import torch.nn as nn
import torch.nn.functional as F

# ─────────────────────────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Slepp and Stress detection",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────
#  GLOBAL STYLING
# ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* Dark background */
.stApp {
    background: #0b0e1a;
    color: #e8eaf0;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #0f1320 !important;
    border-right: 1px solid #1e2540;
}

/* Headers */
h1, h2, h3 {
    font-family: 'Space Mono', monospace !important;
    letter-spacing: -0.02em;
}

/* Cards */
.card {
    background: #131929;
    border: 1px solid #1e2a40;
    border-radius: 12px;
    padding: 24px;
    margin-bottom: 16px;
}

.metric-card {
    background: linear-gradient(135deg, #131929 0%, #0f1e35 100%);
    border: 1px solid #1e3a5f;
    border-radius: 12px;
    padding: 20px 24px;
    text-align: center;
}

.result-stress {
    background: linear-gradient(135deg, #2a0f0f 0%, #1a0808 100%);
    border: 1px solid #ff4b4b55;
    border-radius: 12px;
    padding: 24px;
}

.result-no-stress {
    background: linear-gradient(135deg, #0f2a1a 0%, #081a0f 100%);
    border: 1px solid #00c08b44;
    border-radius: 12px;
    padding: 24px;
}

.result-sleep {
    background: linear-gradient(135deg, #0f1a2a 0%, #0a1020 100%);
    border: 1px solid #4facfe44;
    border-radius: 12px;
    padding: 24px;
}

.big-label {
    font-family: 'Space Mono', monospace;
    font-size: 2.8rem;
    font-weight: 700;
    line-height: 1;
}

.sub-label {
    font-size: 0.85rem;
    color: #7a8299;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    margin-bottom: 4px;
}

.badge {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 0.78rem;
    font-family: 'Space Mono', monospace;
    font-weight: 700;
    letter-spacing: 0.08em;
}

.badge-stress   { background: #ff4b4b22; color: #ff6b6b; border: 1px solid #ff4b4b55; }
.badge-calm     { background: #00c08b22; color: #00c08b; border: 1px solid #00c08b55; }
.badge-wake     { background: #FF6B6B22; color: #FF6B6B; border: 1px solid #FF6B6B55; }
.badge-n1       { background: #FFA07A22; color: #FFA07A; border: 1px solid #FFA07A55; }
.badge-n2       { background: #4ECDC422; color: #4ECDC4; border: 1px solid #4ECDC455; }
.badge-n3       { background: #45B7D122; color: #45B7D1; border: 1px solid #45B7D155; }
.badge-rem      { background: #96CEB422; color: #96CEB4; border: 1px solid #96CEB455; }

.prob-bar-bg {
    background: #1e2540;
    border-radius: 4px;
    height: 8px;
    width: 100%;
}

.section-title {
    font-family: 'Space Mono', monospace;
    font-size: 1.05rem;
    color: #7a8299;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    border-bottom: 1px solid #1e2540;
    padding-bottom: 8px;
    margin-bottom: 16px;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: #131929;
    border: 1px dashed #1e3a5f;
    border-radius: 8px;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #1a3a6e, #0f2a50);
    color: #e8eaf0;
    border: 1px solid #2a5090;
    border-radius: 8px;
    font-family: 'Space Mono', monospace;
    font-size: 0.85rem;
    padding: 10px 24px;
    letter-spacing: 0.05em;
    transition: all 0.2s;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #2a4a8e, #1f3a70);
    border-color: #4a80d0;
}

/* Tabs */
[data-testid="stTabs"] button {
    font-family: 'Space Mono', monospace !important;
    font-size: 0.82rem !important;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────
#  CONSTANTS
# ─────────────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Stress model config
STRESS_FS          = 64
STRESS_WIN_SEC     = 60
STRESS_WIN_SAMPLES = STRESS_FS * STRESS_WIN_SEC   # 3840
STRESS_IN_CH       = 5
STRESS_DROPOUT     = 0.3
STRESS_CH_NAMES    = ["BVP", "EDA", "ACC_x", "ACC_y", "TEMP"] # ACC Z

# Sleep model config
SLEEP_FS        = 100
SLEEP_EPOCH_SEC = 30
SLEEP_EPOCH_LEN = SLEEP_FS * SLEEP_EPOCH_SEC      # 3000
SLEEP_CLASSES   = 5

STAGE_NAMES  = {0: "Wake", 1: "N1", 2: "N2", 3: "N3", 4: "REM"}
STAGE_COLORS = {0: "#FF6B6B", 1: "#FFA07A", 2: "#4ECDC4", 3: "#45B7D1", 4: "#96CEB4"}
STAGE_BADGE  = {0: "badge-wake", 1: "badge-n1", 2: "badge-n2", 3: "badge-n3", 4: "badge-rem"}
STAGE_DESC   = {
    0: "Conscious wakefulness — eyes open or closed.",
    1: "Light sleep transition. Easy to wake; slow eye movements.",
    2: "Established light sleep. Sleep spindles & K-complexes appear.",
    3: "Deep / slow-wave sleep. Hard to wake; restorative stage.",
    4: "Rapid Eye Movement. Vivid dreaming; memory consolidation.",
}

# ─────────────────────────────────────────────────────────────────
#  MODEL DEFINITIONS  (must mirror training code exactly)
# ─────────────────────────────────────────────────────────────────

# ── Stress ────────────────────────────────────────────────────────
class TemporalAttention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(hidden_dim, 64), nn.Tanh(), nn.Linear(64, 1)
        )

    def forward(self, lstm_out):
        scores  = self.attn(lstm_out)
        weights = torch.softmax(scores, dim=1)
        context = (lstm_out * weights).sum(1)
        return context, weights.squeeze(-1)


class StressDetector(nn.Module):
    def __init__(self, in_channels=STRESS_IN_CH, dropout=STRESS_DROPOUT):
        super().__init__()
        self.cnn3  = self._cnn_block(in_channels, 64, 3,  dropout)
        self.cnn7  = self._cnn_block(in_channels, 64, 7,  dropout)
        self.cnn15 = self._cnn_block(in_channels, 64, 15, dropout)
        self.fusion = nn.Sequential(
            nn.Conv1d(192, 128, 1), nn.BatchNorm1d(128), nn.GELU(), nn.Dropout(dropout)
        )
        self.bilstm    = nn.LSTM(128, 128, num_layers=2, batch_first=True,
                                 bidirectional=True, dropout=dropout)
        self.attention = TemporalAttention(256)
        self.classifier = nn.Sequential(
            nn.Linear(256, 128), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(128, 64),  nn.GELU(), nn.Dropout(0.2),
            nn.Linear(64,  1)
        )

    def _cnn_block(self, in_ch, out_ch, k, dropout):
        p = k // 2
        return nn.Sequential(
            nn.Conv1d(in_ch, out_ch, k, padding=p), nn.BatchNorm1d(out_ch), nn.GELU(),
            nn.Conv1d(out_ch, out_ch, k, padding=p), nn.BatchNorm1d(out_ch), nn.GELU(),
            nn.MaxPool1d(2), nn.Dropout(dropout)
        )

    def forward(self, x):
        f1, f2, f3 = self.cnn3(x), self.cnn7(x), self.cnn15(x)
        L = min(f1.shape[-1], f2.shape[-1], f3.shape[-1])
        fused       = self.fusion(torch.cat([f1[..., :L], f2[..., :L], f3[..., :L]], dim=1))
        lstm_out, _ = self.bilstm(fused.transpose(1, 2))
        context, attn_w = self.attention(lstm_out)
        logits      = self.classifier(context).squeeze(-1)
        return logits, attn_w


# ── Sleep ─────────────────────────────────────────────────────────
class CNNBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel, pool, dropout=0.25):
        super().__init__()
        pad = kernel // 2
        self.net = nn.Sequential(
            nn.Conv1d(in_ch,  out_ch, kernel, padding=pad), nn.BatchNorm1d(out_ch), nn.ReLU(),
            nn.Conv1d(out_ch, out_ch, kernel, padding=pad), nn.BatchNorm1d(out_ch), nn.ReLU(),
            nn.MaxPool1d(pool),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class SleepNet(nn.Module):
    def __init__(self, n_channels, num_classes=5):
        super().__init__()
        self.cnn = nn.Sequential(
            CNNBlock(n_channels, 64,  kernel=3,  pool=4, dropout=0.25),
            CNNBlock(64,        128,  kernel=7,  pool=5, dropout=0.25),
            CNNBlock(128,       256,  kernel=11, pool=5, dropout=0.25),
        )
        self.bilstm1 = nn.LSTM(input_size=256, hidden_size=128,
                                batch_first=True, bidirectional=True, dropout=0.3)
        self.bilstm2 = nn.LSTM(input_size=256, hidden_size=64,
                                batch_first=True, bidirectional=True, dropout=0.3)
        self.attn    = nn.MultiheadAttention(embed_dim=128, num_heads=4,
                                              dropout=0.1, batch_first=True)
        self.ln      = nn.LayerNorm(128)
        self.classifier = nn.Sequential(
            nn.Linear(128, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.cnn(x)
        x = x.permute(0, 2, 1)
        x, _ = self.bilstm1(x)
        x, _ = self.bilstm2(x)
        attn_out, _ = self.attn(x, x, x)
        x = self.ln(x + attn_out)
        x = x.mean(dim=1)
        return self.classifier(x)


# ─────────────────────────────────────────────────────────────────
#  MODEL LOADERS  (cached)
# ─────────────────────────────────────────────────────────────────
@st.cache_resource
def load_stress_model(path: str):
    model = StressDetector().to(DEVICE)
    state = torch.load(path, map_location=DEVICE, weights_only=False)
    if isinstance(state, dict) and "model_state_dict" in state:
        model.load_state_dict(state["model_state_dict"])
    elif isinstance(state, dict):
        model.load_state_dict(state)
    model.eval()
    return model


@st.cache_resource
def load_sleep_model(path: str):
    """
    Auto-detects n_channels from the checkpoint weights (same approach as notebook:
    N_CH = X_raw.shape[2]). Reads the first Conv1d weight shape to get in_channels.
    """
    state = torch.load(path, map_location=DEVICE, weights_only=False)
    sd = state["model_state_dict"] if (isinstance(state, dict) and "model_state_dict" in state) else state

    # Auto-detect n_channels from first CNN layer weight: shape (out_ch, in_ch, kernel)
    n_channels = sd["cnn.0.net.0.weight"].shape[1]

    model = SleepNet(n_channels=n_channels).to(DEVICE)
    model.load_state_dict(sd)

    if isinstance(state, dict) and "model_state_dict" in state:
        import streamlit as _st
        _st.session_state["sleep_n_ch"]          = n_channels
        _st.session_state["sleep_ckpt_epoch"]    = state.get("epoch",        "N/A")
        _st.session_state["sleep_ckpt_val_acc"]  = state.get("best_val_acc", "N/A")
    else:
        import streamlit as _st
        _st.session_state["sleep_n_ch"] = n_channels

    model.eval()
    return model


# ─────────────────────────────────────────────────────────────────
#  PREPROCESSING
# ─────────────────────────────────────────────────────────────────
def zscore(arr):
    mu  = arr.mean(axis=0, keepdims=True)
    std = arr.std(axis=0,  keepdims=True) + 1e-8
    return (arr - mu) / std


def bandpass(sig, lo, hi, fs, order=4):
    nyq  = 0.5 * fs
    b, a = butter(order, [lo / nyq, min(hi / nyq, 0.99)], btype="band")
    return filtfilt(b, a, sig)


def notch(sig, freq, fs, Q=30):
    b, a = iirnotch(freq, Q, fs)
    return filtfilt(b, a, sig)


def preprocess_stress(epoch: np.ndarray) -> np.ndarray:
    """
    epoch : (WIN_SAMPLES, 5)  float32
    Apply bandpass on BVP (col-0) then z-score all channels.
    """
    out = epoch.copy().astype(np.float32)
    if out[:, 0].std() > 0.01:
        try:
            out[:, 0] = bandpass(out[:, 0], 0.5, 5.0, STRESS_FS)
        except Exception:
            pass
    return zscore(out).astype(np.float32)


def preprocess_sleep(epoch: np.ndarray) -> np.ndarray:
    """
    Full preprocessing matching the training/inference notebook exactly:
      bandpass 0.5-45 Hz  →  50 Hz notch  →  z-score per channel
    epoch : (SLEEP_EPOCH_LEN, n_ch)  float32
    Returns: (SLEEP_EPOCH_LEN, n_ch) float32  normalised
    """
    out = epoch.copy().astype(np.float32)
    for c in range(out.shape[1]):
        out[:, c] = bandpass(out[:, c], 0.5, 45, SLEEP_FS)   # bandpass 0.5–45 Hz
        out[:, c] = notch(out[:, c], 50.0, SLEEP_FS)          # remove 50 Hz noise
    # z-score per channel (same as normalize_epoch in notebook)
    mu  = out.mean(axis=0, keepdims=True)
    std = out.std(axis=0,  keepdims=True) + 1e-8
    return ((out - mu) / std).astype(np.float32)


# ─────────────────────────────────────────────────────────────────
#  INFERENCE
# ─────────────────────────────────────────────────────────────────
def run_stress_inference(model, epoch_np: np.ndarray):
    """epoch_np: (WIN_SAMPLES, 5)  → returns (label, prob_stress, prob_calm, attn_w)"""
    x = torch.from_numpy(epoch_np.T[np.newaxis]).float().to(DEVICE)  # (1, 5, T)
    with torch.no_grad():
        logit, attn_w = model(x)
        prob_stress   = torch.sigmoid(logit).item()
    prob_calm = 1.0 - prob_stress
    label     = 1 if prob_stress >= 0.5 else 0
    attn_w_np = attn_w.cpu().numpy()[0]
    return label, prob_stress, prob_calm, attn_w_np


def run_sleep_inference(model, epoch_np: np.ndarray):
    """
    epoch_np : (SLEEP_EPOCH_LEN, n_ch)
    Mirrors notebook exactly:
      X_samples.transpose(0, 2, 1) → for single epoch: (3000,n_ch) → (n_ch,3000) → unsqueeze
    Returns  : (stage_idx, probs ndarray shape (5,))
    """
    # (3000, n_ch) → (1, n_ch, 3000)  — same as notebook's transpose(0,2,1)
    x = torch.from_numpy(
        epoch_np.transpose(1, 0)[np.newaxis]
    ).float().to(DEVICE)
    with torch.no_grad():
        logits = model(x)                                    # (1, 5)
        probs  = F.softmax(logits, dim=1).cpu().numpy()[0]   # (5,)
    stage = int(logits.argmax(dim=1).cpu().numpy()[0])       # match notebook: argmax on logits
    return stage, probs


# ─────────────────────────────────────────────────────────────────
#  PLOT HELPERS
# ─────────────────────────────────────────────────────────────────
PLOT_STYLE = {
    "figure.facecolor":  "#0b0e1a",
    "axes.facecolor":    "#131929",
    "axes.edgecolor":    "#1e2540",
    "axes.labelcolor":   "#9aa5b8",
    "text.color":        "#e8eaf0",
    "xtick.color":       "#7a8299",
    "ytick.color":       "#7a8299",
    "grid.color":        "#1e2540",
    "grid.linestyle":    "--",
    "grid.alpha":        0.5,
}


def plot_waveforms(epoch_np: np.ndarray, ch_names, title, fs):
    t   = np.linspace(0, epoch_np.shape[0] / fs, epoch_np.shape[0])
    n_ch = epoch_np.shape[1]
    colors = ["#4facfe", "#00f2fe", "#a8edea", "#fed6e3", "#f093fb"]

    with plt.rc_context(PLOT_STYLE):
        fig, axes = plt.subplots(n_ch, 1, figsize=(10, 1.6 * n_ch),
                                 sharex=True, facecolor="#0b0e1a")
        if n_ch == 1:
            axes = [axes]
        fig.suptitle(title, color="#e8eaf0", fontsize=11,
                     fontname="monospace", y=1.01)
        for i, ax in enumerate(axes):
            col = colors[i % len(colors)]
            ax.plot(t, epoch_np[:, i], color=col, linewidth=0.7, alpha=0.9)
            ax.set_ylabel(ch_names[i] if i < len(ch_names) else f"Ch{i}",
                          fontsize=8, color=col)
            ax.grid(True)
            ax.set_facecolor("#131929")
            for spine in ax.spines.values():
                spine.set_edgecolor("#1e2540")
        axes[-1].set_xlabel("Time (s)", fontsize=9)
        plt.tight_layout()
    return fig


def plot_stress_attention(attn_w: np.ndarray, epoch_np: np.ndarray, fs: int):
    n_samples = epoch_np.shape[0]
    t_signal  = np.linspace(0, n_samples / fs, n_samples)

    # attn_w is over LSTM timesteps (downsampled) — interpolate back to signal length
    t_attn    = np.linspace(0, n_samples / fs, len(attn_w))
    attn_interp = np.interp(t_signal, t_attn, attn_w)

    with plt.rc_context(PLOT_STYLE):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 3.5),
                                        sharex=True, facecolor="#0b0e1a")
        ax1.plot(t_signal, epoch_np[:, 0], color="#4facfe", linewidth=0.7, alpha=0.85)
        ax1.set_ylabel("BVP", fontsize=8, color="#4facfe")
        ax1.grid(True); ax1.set_facecolor("#131929")

        ax2.fill_between(t_signal, attn_interp, color="#f093fb", alpha=0.7)
        ax2.plot(t_signal, attn_interp, color="#c561ea", linewidth=0.8)
        ax2.set_ylabel("Attention", fontsize=8, color="#f093fb")
        ax2.set_xlabel("Time (s)", fontsize=9)
        ax2.grid(True); ax2.set_facecolor("#131929")

        fig.suptitle("Temporal Attention Weights (interpolated to signal length)",
                     color="#e8eaf0", fontsize=10, fontname="monospace")
        plt.tight_layout()
    return fig


def plot_sleep_probs(probs: np.ndarray):
    stages = [STAGE_NAMES[i] for i in range(5)]
    colors = [STAGE_COLORS[i] for i in range(5)]
    with plt.rc_context(PLOT_STYLE):
        fig, ax = plt.subplots(figsize=(6, 3.2), facecolor="#0b0e1a")
        bars = ax.barh(stages, probs, color=colors, edgecolor="#0b0e1a", linewidth=0.5)
        ax.set_xlim(0, 1)
        ax.set_xlabel("Probability", fontsize=9)
        ax.set_title("Stage Probabilities", fontsize=10,
                     color="#e8eaf0", fontname="monospace")
        ax.grid(axis="x", alpha=0.4)
        ax.set_facecolor("#131929")
        for bar, p in zip(bars, probs):
            ax.text(min(p + 0.02, 0.95), bar.get_y() + bar.get_height() / 2,
                    f"{p:.1%}", va="center", fontsize=8, color="#e8eaf0")
        plt.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='padding: 8px 0 20px 0;'>
        <div style='font-family: Space Mono, monospace; font-size: 1.3rem; font-weight: 700; color: #e8eaf0;'>🧠 SLEEP + STRESS </div>
        <div style='font-size: 0.78rem; color: #7a8299; margin-top: 4px;'>Stress & Sleep Analysis</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-title">Model Weights</div>', unsafe_allow_html=True)

    stress_weights = st.text_input(
        "Stress model (.pt / .pth)",
        value="best_stress_model.pt",
        help="Path to StressDetector weights",
    )
    sleep_weights = st.text_input(
        "Sleep model (.pt / .pth)",
        value="sleep_stage_model_full.pth",
        help="Path to SleepNet weights",
    )
    st.markdown("---")
    st.markdown('<div class="section-title">Device</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div style='font-family: Space Mono, monospace; font-size: 0.8rem; color: #4facfe;'>
        {'🟢 CUDA available' if torch.cuda.is_available() else '🔵 CPU mode'}
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
    <div style='font-size: 0.74rem; color: #4a5568; line-height: 1.6;'>
    <b style='color:#7a8299;'>Stress epoch</b><br>
    • <code>.pkl</code> — dict with <code>data</code> key (from extraction script)<br>
    • <code>.npy</code> — raw array shape (3840, 5)<br>
    &nbsp;&nbsp;[BVP, EDA, ACC_x, ACC_y, TEMP] · 60 s @ 64 Hz<br><br>
    <b style='color:#7a8299;'>Sleep epoch</b><br>
    • <code>.npy</code> — shape (3000, n_ch)<br>
    &nbsp;&nbsp;30 sec @ 100 Hz<br>
    &nbsp;&nbsp;n_ch auto-detected from weights
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────
#  MAIN CONTENT
# ─────────────────────────────────────────────────────────────────
st.markdown("""
<div style='padding: 12px 0 4px 0;'>
    <h1 style='font-size: 1.9rem; margin-bottom: 4px;'>CASTNET + SLEEPTCN Dashboard</h1>
    <p style='color: #7a8299; font-size: 0.9rem; margin: 0;'>
        Upload a physiological epoch to detect stress level and classify sleep stage in real-time.
    </p>
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# ── Two-column upload ─────────────────────────────────────────────
col_stress, col_sleep = st.columns(2, gap="large")

with col_stress:
    st.markdown('<div class="section-title">🔴 Stress Detection</div>', unsafe_allow_html=True)
    st.markdown("""
    <div style='font-size: 0.82rem; color: #7a8299; margin-bottom: 12px;'>
        Upload a <b>.pkl</b> (from extraction script) or <b>.npy</b> file<br>
        Channels: BVP · EDA · ACC_x · ACC_y · TEMP &nbsp;|&nbsp; 60 s @ 64 Hz
    </div>
    """, unsafe_allow_html=True)
    stress_file = st.file_uploader("Stress epoch (.pkl / .npy)", type=["pkl", "npy"], key="stress_up",
                                   label_visibility="collapsed")

with col_sleep:
    st.markdown('<div class="section-title">🔵 Sleep Stage Detection</div>', unsafe_allow_html=True)
    st.markdown("""
    <div style='font-size: 0.82rem; color: #7a8299; margin-bottom: 12px;'>
        Upload a <b>.npy</b> file — shape <code>(3000, n_ch)</code> or <code>(n_ch, 3000)</code><br>
        EEG channels auto-detected from weights &nbsp;|&nbsp; 30 s @ 100 Hz
    </div>
    """, unsafe_allow_html=True)
    sleep_file = st.file_uploader("Sleep epoch (.npy)", type=["npy"], key="sleep_up",
                                  label_visibility="collapsed")

st.markdown("---")

# ── Run Button ───────────────────────────────────────────────────
run_col, _ = st.columns([1, 3])
with run_col:
    run_btn = st.button("⚡ Run Analysis", use_container_width=True)

# ─────────────────────────────────────────────────────────────────
#  RESULTS
# ─────────────────────────────────────────────────────────────────
if run_btn:
    has_stress = stress_file is not None
    has_sleep  = sleep_file  is not None

    if not has_stress and not has_sleep:
        st.warning("Please upload at least one epoch file to run analysis.")
        st.stop()

    # ── Stress pipeline ──────────────────────────────────────────
    stress_result = None
    if has_stress:
        with st.spinner("Loading stress model…"):
            if not os.path.exists(stress_weights):
                st.error(f"Stress model weights not found: `{stress_weights}`\n\n"
                         f"Check the path in the sidebar.")
                has_stress = False
            else:
                try:
                    s_model = load_stress_model(stress_weights)
                except Exception as e:
                    st.error(f"Failed to load stress model: {e}")
                    has_stress = False

        if has_stress:
            # ── Load epoch: support both .pkl and .npy ──────────
            fname = stress_file.name
            raw_s = None
            pkl_meta = {}

            if fname.endswith(".pkl"):
                import pickle, io
                ep = pickle.load(io.BytesIO(stress_file.read()), encoding="latin1")
                raw_s    = ep["data"].astype(np.float32)   # (WIN_SAMPLES, 5)
                pkl_meta = {
                    "subject": ep.get("subject", "unknown"),
                    "start_sec": ep.get("window_start_sec", "?"),
                    "fs": ep.get("fs", STRESS_FS),
                }
                # Warn if stored fs/win_samples don't match expectations
                stored_fs  = ep.get("fs", STRESS_FS)
                stored_win = ep.get("win_samples", STRESS_WIN_SAMPLES)
                if stored_fs != STRESS_FS or stored_win != STRESS_WIN_SAMPLES:
                    st.warning(
                        f"PKL metadata mismatch — stored fs={stored_fs}, "
                        f"win_samples={stored_win} vs expected {STRESS_FS}/{STRESS_WIN_SAMPLES}. "
                        f"Proceeding anyway."
                    )
            else:
                raw_s = np.load(stress_file)

            # auto-transpose if channels-first
            if raw_s.ndim == 2 and raw_s.shape[0] == STRESS_IN_CH:
                raw_s = raw_s.T
            if raw_s.shape != (STRESS_WIN_SAMPLES, STRESS_IN_CH):
                st.error(
                    f"Unexpected stress epoch shape: {raw_s.shape}. "
                    f"Expected ({STRESS_WIN_SAMPLES}, {STRESS_IN_CH}) or "
                    f"({STRESS_IN_CH}, {STRESS_WIN_SAMPLES})."
                )
                has_stress = False
            else:
                if pkl_meta:
                    st.caption(f"📦 PKL — subject: `{pkl_meta['subject']}` · "
                               f"window start: `{pkl_meta['start_sec']}s`")
                proc_s = preprocess_stress(raw_s)
                label_s, prob_stress, prob_calm, attn_w = run_stress_inference(s_model, proc_s)
                stress_result = {
                    "label": label_s, "prob_stress": prob_stress,
                    "prob_calm": prob_calm, "attn_w": attn_w,
                    "epoch": proc_s, "raw": raw_s,
                }

    # ── Sleep pipeline ───────────────────────────────────────────
    sleep_result = None
    if has_sleep:
        with st.spinner("Loading sleep model…"):
            if not os.path.exists(sleep_weights):
                st.error(f"Sleep model weights not found: `{sleep_weights}`\n\n"
                         f"Check the path in the sidebar.")
                has_sleep = False
            else:
                try:
                    sl_model = load_sleep_model(sleep_weights)
                except Exception as e:
                    st.error(f"Failed to load sleep model: {e}")
                    has_sleep = False

        if has_sleep:
            raw_sl = np.load(sleep_file)
            # auto-transpose if channels-first
            detected_n_ch = st.session_state.get('sleep_n_ch', raw_sl.shape[-1])
            if raw_sl.ndim == 2 and raw_sl.shape[0] == detected_n_ch and raw_sl.shape[1] != detected_n_ch:
                raw_sl = raw_sl.T
            if raw_sl.shape[0] != SLEEP_EPOCH_LEN:
                st.error(
                    f"Unexpected sleep epoch length: {raw_sl.shape[0]} samples. "
                    f"Expected {SLEEP_EPOCH_LEN} (30 s × 100 Hz)."
                )
                has_sleep = False
            else:
                proc_sl = preprocess_sleep(raw_sl)
                stage, probs_sl = run_sleep_inference(sl_model, proc_sl)
                sleep_result = {
                    "stage": stage, "probs": probs_sl,
                    "epoch": proc_sl, "raw": raw_sl,
                }

    # ── Display results ──────────────────────────────────────────
    st.markdown("## Results")
    res_col1, res_col2 = st.columns(2, gap="large")

    # Stress result card
    with res_col1:
        if stress_result:
            r       = stress_result
            is_stress = r["label"] == 1
            card_cls  = "result-stress" if is_stress else "result-no-stress"
            icon      = "🔴" if is_stress else "🟢"
            verdict   = "STRESS DETECTED" if is_stress else "NO STRESS"
            verdict_col = "#ff6b6b" if is_stress else "#00c08b"
            badge_cls   = "badge-stress" if is_stress else "badge-calm"
            conf_pct  = max(r["prob_stress"], r["prob_calm"]) * 100

            st.markdown(f"""
            <div class="{card_cls}">
                <div class="sub-label">Stress Analysis</div>
                <div class="big-label" style="color:{verdict_col};">{icon} {verdict}</div>
                <div style="margin: 12px 0 6px 0;">
                    <span class="badge {badge_cls}">{'STRESS' if is_stress else 'CALM'}</span>
                    <span style="color:#7a8299; font-size:0.82rem; margin-left:10px;">
                        {conf_pct:.1f}% confidence
                    </span>
                </div>
                <div style="margin-top: 18px;">
                    <div class="sub-label" style="font-size:0.72rem;">Stress probability</div>
                    <div style="display:flex; align-items:center; gap:10px;">
                        <div style="flex:1; background:#1e2540; border-radius:4px; height:8px;">
                            <div style="width:{r['prob_stress']*100:.1f}%; height:8px; border-radius:4px;
                                        background: linear-gradient(90deg,#ff6b6b,#ff4b4b);"></div>
                        </div>
                        <span style="font-family:monospace; font-size:0.82rem; color:#ff6b6b; min-width:42px;">
                            {r['prob_stress']*100:.1f}%
                        </span>
                    </div>
                    <div class="sub-label" style="font-size:0.72rem; margin-top:8px;">Calm probability</div>
                    <div style="display:flex; align-items:center; gap:10px;">
                        <div style="flex:1; background:#1e2540; border-radius:4px; height:8px;">
                            <div style="width:{r['prob_calm']*100:.1f}%; height:8px; border-radius:4px;
                                        background: linear-gradient(90deg,#00c08b,#00a07a);"></div>
                        </div>
                        <span style="font-family:monospace; font-size:0.82rem; color:#00c08b; min-width:42px;">
                            {r['prob_calm']*100:.1f}%
                        </span>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            tab_w, tab_a = st.tabs(["📈 Waveforms", "🎯 Attention"])
            with tab_w:
                epoch_no_eda   = np.delete(r["epoch"], 1, axis=1)
                chnames_no_eda = [ch for ch in STRESS_CH_NAMES if ch != "EDA"]
                fig_w = plot_waveforms(epoch_no_eda, chnames_no_eda,
                                       "Preprocessed Stress Epoch (z-scored)", STRESS_FS)
                st.pyplot(fig_w, use_container_width=False)
                plt.close(fig_w)
            with tab_a:
                fig_a = plot_stress_attention(r["attn_w"], r["epoch"], STRESS_FS)
                st.pyplot(fig_a, use_container_width=False)
                plt.close(fig_a)

        elif has_stress is False:
            pass  # error already shown
        else:
            st.markdown("""
            <div class="card" style="text-align:center; color:#4a5568; padding:40px;">
                <div style="font-size:2rem;">🔴</div>
                <div style="margin-top:8px; font-size:0.85rem;">Upload a stress epoch to see results</div>
            </div>
            """, unsafe_allow_html=True)

    # Sleep result card
    with res_col2:
        if sleep_result:
            r     = sleep_result
            s_idx = r["stage"]
            s_name = STAGE_NAMES[s_idx]
            s_col  = STAGE_COLORS[s_idx]
            s_badge = STAGE_BADGE[s_idx]
            confidence_sl = r["probs"][s_idx] * 100

            # checkpoint info if available
            ckpt_epoch   = st.session_state.get("sleep_ckpt_epoch",   None)
            ckpt_val_acc = st.session_state.get("sleep_ckpt_val_acc", None)
            ckpt_html = ""
            if ckpt_epoch not in (None, "N/A"):
                ckpt_html = (
                    f'<div style="margin-top:8px; font-size:0.75rem; color:#4a6080;">'
                    f'Checkpoint: epoch <b style="color:#6a90b0">{ckpt_epoch}</b> &nbsp;|&nbsp; '
                    f'val acc <b style="color:#6a90b0">{ckpt_val_acc}</b></div>'
                )

            st.markdown(f"""
            <div class="result-sleep">
                <div class="sub-label">Sleep Stage</div>
                <div class="big-label" style="color:{s_col};">💤 {s_name}</div>
                <div style="margin: 12px 0 6px 0;">
                    <span class="badge {s_badge}">{s_name}</span>
                    <span style="color:#7a8299; font-size:0.82rem; margin-left:10px;">
                        {confidence_sl:.1f}% confidence
                    </span>
                </div>
                <div style="margin-top:12px; font-size:0.83rem; color:#9aa5b8; line-height:1.5;">
                    {STAGE_DESC[s_idx]}
                </div>
                {ckpt_html}
                <div style="margin-top: 18px;">
            """, unsafe_allow_html=True)
            for i in range(5):
                p   = r["probs"][i]
                col = STAGE_COLORS[i]
                st.markdown(f"""
                    <div class="sub-label" style="font-size:0.72rem; margin-top:8px;">{STAGE_NAMES[i]}</div>
                    <div style="display:flex; align-items:center; gap:10px;">
                        <div style="flex:1; background:#1e2540; border-radius:4px; height:6px;">
                            <div style="width:{p*100:.1f}%; height:6px; border-radius:4px;
                                        background:{col};"></div>
                        </div>
                        <span style="font-family:monospace; font-size:0.78rem; color:{col}; min-width:42px;">
                            {p*100:.1f}%
                        </span>
                    </div>
                """, unsafe_allow_html=True)
            st.markdown("</div></div>", unsafe_allow_html=True)

            tab_sw, tab_sp = st.tabs(["📈 EEG Waveforms", "📊 Stage Probabilities"])
            with tab_sw:
                n_ch_actual  = r["epoch"].shape[1]
                sleep_ch_map = {0: "PPG", 1: "R1", 2: "R2"}
                ch_names_sl  = [sleep_ch_map.get(i, f"Ch{i+1}") for i in range(n_ch_actual)]
                fig_sl = plot_waveforms(r["epoch"], ch_names_sl,
                                        "Preprocessed Sleep Epoch (z-scored)", SLEEP_FS)
                st.pyplot(fig_sl, use_container_width=False)
                plt.close(fig_sl)
            with tab_sp:
                fig_sp = plot_sleep_probs(r["probs"])
                st.pyplot(fig_sp, use_container_width=False)
                plt.close(fig_sp)

        elif has_sleep is False:
            pass
        else:
            st.markdown("""
            <div class="card" style="text-align:center; color:#4a5568; padding:40px;">
                <div style="font-size:2rem;">🔵</div>
                <div style="margin-top:8px; font-size:0.85rem;">Upload a sleep epoch to see results</div>
            </div>
            """, unsafe_allow_html=True)

    # ── Combined insight banner ──────────────────────────────────
    if stress_result and sleep_result:
        st.markdown("---")
        sr  = stress_result
        slr = sleep_result
        is_stress = sr["label"] == 1
        sleep_stage = STAGE_NAMES[slr["stage"]]

        insight_parts = []
        if is_stress and slr["stage"] in [2, 3]:
            insight_parts.append("Stress markers detected despite restorative sleep — consider reviewing pre-sleep stressors.")
        elif is_stress and slr["stage"] == 4:
            insight_parts.append("Stress co-occurring with REM may impact dream quality and memory consolidation.")
        elif is_stress and slr["stage"] in [0, 1]:
            insight_parts.append("Elevated stress with light or wake-stage signals — relaxation techniques may help sleep onset.")
        elif not is_stress and slr["stage"] == 3:
            insight_parts.append("Low stress during deep (N3) sleep — optimal recovery conditions detected.")
        elif not is_stress and slr["stage"] == 4:
            insight_parts.append("Calm physiological state during REM — ideal for memory consolidation and emotional processing.")
        else:
            insight_parts.append(f"Physiological state: {'stressed' if is_stress else 'calm'} · Sleep stage: {sleep_stage}.")

        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #131929, #0f1e2e);
                    border: 1px solid #2a3a5e; border-radius: 12px; padding: 20px 24px;">
            <div class="sub-label">💡 Combined Insight</div>
            <div style="font-size: 0.92rem; color: #c8d0e0; line-height: 1.6;">
                {insight_parts[0]}
            </div>
            <div style="margin-top:12px; display:flex; gap:16px; flex-wrap:wrap;">
                <div style="font-size:0.8rem;">
                    <span style="color:#7a8299;">Stress:</span>
                    <span style="font-family:monospace; color:{'#ff6b6b' if is_stress else '#00c08b'}; margin-left:6px;">
                        {'STRESS' if is_stress else 'CALM'} ({sr['prob_stress']*100:.0f}%)
                    </span>
                </div>
                <div style="font-size:0.8rem;">
                    <span style="color:#7a8299;">Sleep Stage:</span>
                    <span style="font-family:monospace; color:{STAGE_COLORS[slr['stage']]}; margin-left:6px;">
                        {sleep_stage} ({slr['probs'][slr['stage']]*100:.0f}%)
                    </span>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style='text-align:center; color:#2e3a50; font-size:0.75rem; padding: 8px 0;'>
    NeuroSense · CNN + BiLSTM + Attention · Stress &amp; Sleep Stage Detection
</div>
""", unsafe_allow_html=True)
