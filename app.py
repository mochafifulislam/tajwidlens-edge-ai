import io
import time
import numpy as np
import onnxruntime as ort
import soundfile as sf
import streamlit as st
from scipy.signal import butter, lfilter

st.set_page_config(
    page_title="TajwidLens — On-Device Qur'anic Recitation & Madd Analyzer",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; }
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 1.4rem; padding-bottom: 2.5rem; max-width: 1220px; }

.hero-banner {
    background: linear-gradient(135deg, #064e3b 0%, #0f172a 100%);
    color: #f8fafc; padding: 1.45rem 1.75rem; border-radius: 16px; margin-bottom: 1.2rem;
    border: 1px solid rgba(52, 211, 153, 0.25);
}
.hero-title { font-size: 1.6rem; font-weight: 800; letter-spacing: -0.02em; margin: 0; color: #ffffff; }
.hero-sub { font-size: 0.92rem; color: #a7f3d0; margin-top: 0.35rem; }
.badge-edge {
    display: inline-block; background: rgba(16, 185, 129, 0.2); color: #34d399;
    padding: 0.22rem 0.7rem; border-radius: 999px; font-size: 0.73rem; font-weight: 700;
    border: 1px solid rgba(52, 211, 153, 0.35); margin-bottom: 0.5rem;
}
.empty-state {
    background: #1e293b; border: 2px dashed #475569; border-radius: 16px;
    padding: 2.5rem 1.6rem; text-align: center; color: #e2e8f0; margin-top: 0.4rem;
}
.score-card {
    background: #ffffff; border-radius: 14px; padding: 1.25rem 1.45rem;
    border: 1px solid #cbd5e1; box-shadow: 0 4px 14px rgba(0,0,0,0.08); margin-bottom: 1rem;
}
.seg-card {
    background: #ffffff; border-radius: 12px; padding: 1.05rem 1.25rem;
    border-left: 6px solid #10b981; margin-bottom: 0.85rem;
    box-shadow: 0 2px 8px rgba(0,0,0,0.06);
}
.seg-ok   { border-left-color: #10b981; background: #f0fdf4; }
.seg-mad4 { border-left-color: #0284c7; background: #eff6ff; }
.seg-warn { border-left-color: #ef4444; background: #fef2f2; }
.card-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.4rem; gap: 8px; }
.card-title { font-weight: 700; font-size: 0.98rem; color: #0f172a; }
.pill { padding: 0.2rem 0.65rem; border-radius: 999px; font-size: 0.73rem; font-weight: 800; white-space: nowrap; }
.pill-ok   { background: #d1fae5; color: #047857; }
.pill-mad4 { background: #dbeafe; color: #1d4ed8; }
.pill-warn { background: #fee2e2; color: #b91c1c; }
.action-box {
    background: #ffffff; border-radius: 8px; padding: 0.6rem 0.85rem;
    margin-top: 0.6rem; font-size: 0.86rem; color: #0f172a; border: 1px solid #cbd5e1;
}
</style>""", unsafe_allow_html=True)

@st.cache_resource
def load_acoustic_model():
    return ort.InferenceSession("outputs/tajwidlens_int8.onnx", providers=["CPUExecutionProvider"])

sess = load_acoustic_model()

if "audio_bytes" not in st.session_state:
    st.session_state.audio_bytes = None
if "audio_label" not in st.session_state:
    st.session_state.audio_label = ""

TEMPO_MAP = {
    "🐢 Tahqiq (Lambat & Mendalam — 0.30 dtk/harakat)": 0.30,
    "🕌 Tadwir (Sedang / Tartil Standar — 0.24 dtk/harakat)": 0.24,
    "⚡ Hadr (Cepat / Murojaah — 0.18 dtk/harakat)": 0.18
}

SAMPLES = {
    "1️⃣ Bacaan Tartil Tepat — Mad Thabi'i 2 Harakat (Al-Fatihah / Qaf)": "samples/01_tartil_mad_thabii_tepat.wav",
    "2️⃣ Bacaan Tergesa-gesa — Mad Terpotong (< 2 Harakat)": "samples/02_tergesa_mad_kurang_panjang.wav",
    "3️⃣ Bacaan Mad Wajib Muttashil — Panjang 4–5 Harakat": "samples/03_mad_wajib_4_harakat.wav"
}

CLASS_INFO = {
    0: {
        "label": "HARAKAT PENDEK (1 HARAKAT)",
        "style": ("seg-ok", "pill-ok"),
        "advice": "Durasi vokal pendek proporsional (1 harakat). Tidak terjadi pemanjangan vokal yang mengubah makna kata."
    },
    1: {
        "label": "⚠️ MAD TERPOTONG / KURANG PANJANG",
        "style": ("seg-warn", "pill-warn"),
        "advice": "Vokal berhenti di tengah (~1.2–1.6 harakat)—terlalu panjang untuk harakat biasa namun belum mencapai 2 harakat penuh untuk Mad Thabi'i. Tahan napas dan ayunkan suara hingga genap 2 ketukan."
    },
    2: {
        "label": "✅ MAD THABI'I TEPAT (2 HARAKAT)",
        "style": ("seg-ok", "pill-ok"),
        "advice": "Durasi pemanjangan vokal stabil pada 2 harakat penuh dengan kestabilan energi suara yang terjaga."
    },
    3: {
        "label": "🔵 MAD FAR'I / WAJIB (4–5 HARAKAT)",
        "style": ("seg-mad4", "pill-mad4"),
        "advice": "Pemanjangan penuh (4–5 harakat) terdeteksi konsisten. Sesuai untuk Mad Wajib Muttashil, Mad Jaiz Munfashil, atau Mad 'Aridh Lissukun."
    }
}

def extract_and_classify_audio(raw_bytes: bytes, harakat_unit_sec: float):
    t0 = time.perf_counter()
    data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
    if data.ndim > 1:
        data = np.mean(data, axis=1)

    # Normalisasi amplitudo & band-pass filter suara vokal manusia (85 Hz - 3800 Hz)
    data = data / (np.max(np.abs(data)) + 1e-8)
    nyq = 0.5 * sr
    b, a = butter(3, [85.0 / nyq, min(3800.0, nyq - 100) / nyq], btype="band")
    filtered = lfilter(b, a, data)

    # Hitung amplop energi RMS per frame 20ms (hop 10ms)
    win = int(0.020 * sr)
    hop = int(0.010 * sr)
    frames = [filtered[i:i+win] for i in range(0, len(filtered) - win, hop)]
    rms = np.array([np.sqrt(np.mean(fr**2)) for fr in frames])
    thresh = max(0.08, float(np.percentile(rms, 65)) * 0.38)
    active = rms > thresh

    # Deteksi segmen suku kata bervokal (Voice Activity Detection)
    segments = []
    in_seg = False
    start_idx = 0
    min_frames = int(0.09 / 0.010)  # minimal 90ms

    for idx, flag in enumerate(active):
        if flag and not in_seg:
            in_seg = True
            start_idx = idx
        elif not flag and in_seg:
            in_seg = False
            if idx - start_idx >= min_frames:
                segments.append((start_idx, idx))
    if in_seg and len(active) - start_idx >= min_frames:
        segments.append((start_idx, len(active)))

    # Ekstrak 5 fitur akustik per segmen & jalankan inferensi ONNX INT8
    analyzed_segments = []
    for seg_no, (s_f, e_f) in enumerate(segments, start=1):
        dur_sec = (e_f - s_f) * 0.010
        harakat_ratio = dur_sec / harakat_unit_sec
        seg_rms = rms[s_f:e_f]
        energy_stability = float(np.clip(1.0 - (np.std(seg_rms) / (np.mean(seg_rms) + 1e-8)), 0.3, 0.99))

        s_samp, e_samp = s_f * hop, min(len(filtered), e_f * hop)
        chunk = filtered[s_samp:e_samp]
        zcr = float(np.mean(np.abs(np.diff(np.sign(chunk)))) * 0.5)
        spec = np.abs(np.fft.rfft(chunk)) + 1e-8
        spec_flat = float(np.exp(np.mean(np.log(spec))) / np.mean(spec))
        pitch_drift = float(np.clip(np.std(np.diff(seg_rms)) * 2.5, 0.01, 0.15))

        feat = np.array([[harakat_ratio, energy_stability, pitch_drift, zcr, spec_flat]], dtype=np.float32)
        logits = sess.run(None, {"float_input": feat})[0][0]
        pred_cls = int(np.argmax(logits))

        analyzed_segments.append({
            "no": seg_no,
            "start_sec": s_f * 0.010,
            "end_sec": e_f * 0.010,
            "dur_sec": dur_sec,
            "harakat": harakat_ratio,
            "stability": energy_stability * 100.0,
            "cls": pred_cls
        })

    latency_ms = (time.perf_counter() - t0) * 1000.0
    return filtered, sr, analyzed_segments, latency_ms

st.markdown('<div class="hero-banner"><div class="badge-edge">● 100% ON-DEVICE ACOUSTIC AI • ONNX INT8 (4.78 KB)</div><div class="hero-title">TajwidLens — Pelatih Durasi Mad & Kestabilan Harakat Al-Qur\'an</div><div class="hero-sub">Analisis ketepatan panjang bacaan (1, 2, hingga 4–5 harakat) secara lokal di perangkat tanpa mengunggah suara ke server.</div></div>', unsafe_allow_html=True)

tempo_label = st.selectbox("⏱️ Kalibrasi Tempo Bacaan (Kecepatan Standar 1 Harakat):", list(TEMPO_MAP.keys()), index=1)
harakat_unit = TEMPO_MAP[tempo_label]

col_left, col_right = st.columns([1, 1.25], gap="large")

with col_left:
    st.markdown("#### 1. Pilih Sampel Audio atau Rekam Bacaan")
    tab_sample, tab_mic, tab_up = st.tabs(["🎧 Sampel Bacaan", "🎙️ Rekam Mikrofon", "📁 Unggah Audio (WAV)"])

    with tab_sample:
        chosen_sample = st.radio("Pilih contoh rekaman tilawah untuk diuji:", list(SAMPLES.keys()))
        sample_path = SAMPLES[chosen_sample]
        st.audio(sample_path)
        if st.button("⚡ Analisis Sampel Tilawah Ini", type="primary", use_container_width=True):
            with open(sample_path, "rb") as f:
                st.session_state.audio_bytes = f.read()
            st.session_state.audio_label = chosen_sample

    with tab_mic:
        st.caption("Bacalah potongan ayat yang mengandung bacaan Mad (misal: *Qaala*, *Fiihaa*, *As-Samaa'*) dengan jelas:")
        mic_audio = st.audio_input("Tekan ikon mikrofon untuk mulai merekam")
        if mic_audio is not None:
            st.session_state.audio_bytes = mic_audio.read()
            st.session_state.audio_label = "Rekaman Mikrofon Langsung"

    with tab_up:
        up_wav = st.file_uploader("Unggah rekaman suara bacaan (.wav / .flac / .ogg)", type=["wav", "flac", "ogg"])
        if up_wav is not None:
            st.session_state.audio_bytes = up_wav.read()
            st.session_state.audio_label = f"File Unggahan ({up_wav.name})"

with col_right:
    st.markdown("#### 2. Hasil Evaluasi Akustik & Panjang Harakat")
    if st.session_state.audio_bytes is None:
        st.markdown('<div class="empty-state"><div style="font-size:2.2rem; margin-bottom:0.5rem;">🎙️</div><div style="font-size:1.1rem; font-weight:700; color:#ffffff;">Belum Ada Audio Tilawah yang Dianalisis</div><div style="font-size:0.9rem; margin-top:0.4rem; color:#cbd5e1;">Putar salah satu contoh di tab <b>Sampel Bacaan</b> lalu klik <b>Analisis Sampel Tilawah Ini</b>, atau rekam langsung suara bacaan Anda melalui tab <b>Rekam Mikrofon</b>.</div></div>', unsafe_allow_html=True)
    else:
        wav_arr, sr, segs, lat_ms = extract_and_classify_audio(st.session_state.audio_bytes, harakat_unit)
        if not segs:
            st.warning("⚠️ Tidak terdeteksi suku kata vokal yang cukup jelas. Pastikan suara cukup dekat dengan mikrofon dan ulangi.")
        else:
            warn_count = sum(1 for s in segs if s["cls"] == 1)
            accuracy_score = max(10, int(100 - (warn_count / len(segs)) * 45))
            score_color = "#059669" if accuracy_score >= 85 else "#dc2626"
            verdict = "PRESISI TARTIL SANGAT BAIK" if accuracy_score >= 85 else "TERDETEKSI MAD TERPOTONG / TERGESA-GESA"

            score_html = (
                f'<div class="score-card">'
                f'<div style="display:flex; justify-content:space-between; align-items:center; gap:12px;">'
                f'<div><div style="font-size:0.76rem; color:#475569; font-weight:700; text-transform:uppercase;">Skor Presisi Harakat ({st.session_state.audio_label})</div>'
                f'<div style="font-size:1.15rem; font-weight:800; color:{score_color}; margin-top:2px;">{verdict}</div></div>'
                f'<div style="text-align:right;"><span style="font-size:2.1rem; font-weight:800; color:{score_color};">{accuracy_score}</span>'
                f'<span style="font-size:0.95rem; color:#64748b;">/100</span></div></div>'
                f'<div style="font-size:0.78rem; color:#475569; margin-top:8px;">⚡ Terdeteksi <b>{len(segs)} segmen vokal</b> • Diproses lokal oleh <b>TajwidNet ONNX INT8</b> dalam <b>{lat_ms:.2f} ms</b>.</div>'
                f'</div>'
            )
            st.markdown(score_html, unsafe_allow_html=True)

            # Visualisasi bentuk gelombang suara (Downsampled Waveform)
            step = max(1, len(wav_arr) // 400)
            st.caption("📈 Visualisasi Amplop Gelombang Suara Bacaan:")
            st.line_chart(wav_arr[::step], height=130)

            for s in segs:
                info = CLASS_INFO[s["cls"]]
                card_cls, pill_cls = info["style"]
                seg_html = (
                    f'<div class="seg-card {card_cls}">'
                    f'<div class="card-header"><span class="card-title">Suku Kata #{s["no"]} ({s["start_sec"]:.2f}s – {s["end_sec"]:.2f}s)</span><span class="pill {pill_cls}">{info["label"]}</span></div>'
                    f'<div style="font-size:0.86rem; color:#334155;"><b>Durasi Terukur:</b> {s["dur_sec"]:.2f} detik (<b>≈ {s["harakat"]:.1f} harakat</b>) • <b>Kestabilan Vokal:</b> {s["stability"]:.0f}%</div>'
                    f'<div class="action-box"><b>Evaluasi Tajwid:</b> {info["advice"]}</div>'
                    f'</div>'
                )
                st.markdown(seg_html, unsafe_allow_html=True)
