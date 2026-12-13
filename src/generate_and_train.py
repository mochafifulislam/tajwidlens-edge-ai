import os
import joblib
import numpy as np
import soundfile as sf
from scipy.signal import butter, lfilter
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from onnxruntime.quantization import quantize_dynamic, QuantType

SR = 16000

def synthesize_vowel_syllable(duration_sec: float, f0: float = 145.0, vowel_type: str = "a", sr: int = SR):
    """Mensintesis gelombang suara vokal manusia (formant F1/F2/F3 + vibrato alami) untuk kalibrasi & pengujian."""
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    # Vibrato dan mikro-variasi alami suara manusia
    freq = f0 + 2.5 * np.sin(2 * np.pi * 4.5 * t)
    phase = 2 * np.pi * np.cumsum(freq) / sr
    # Harmonik glottal source
    source = sum((1.0 / h) * np.sin(h * phase) for h in range(1, 14))

    # Filter formant sederhana (vokal 'a' F1~750Hz, F2~1250Hz)
    f1, f2 = (750.0, 1250.0) if vowel_type == "a" else ((350.0, 2100.0) if vowel_type == "i" else (400.0, 900.0))
    b1, a1 = butter(2, [max(80, f1 - 120) / (sr / 2), min(sr / 2 - 100, f1 + 120) / (sr / 2)], btype="band")
    b2, a2 = butter(2, [max(80, f2 - 180) / (sr / 2), min(sr / 2 - 100, f2 + 180) / (sr / 2)], btype="band")
    sig = 0.65 * lfilter(b1, a1, source) + 0.35 * lfilter(b2, a2, source)

    # Amplop attack-sustain-release halus
    env = np.ones_like(t)
    fade = min(int(0.035 * sr), len(t) // 4)
    if fade > 0:
        env[:fade] = np.linspace(0, 1, fade)
        env[-fade:] = np.linspace(1, 0, fade)
    sig = sig * env
    sig = sig / (np.max(np.abs(sig)) + 1e-8) * 0.75
    return sig.astype(np.float32)

def create_demo_recitations():
    """Membuat 3 sampel audio WAV untuk pengujian langsung di UI."""
    os.makedirs("samples", exist_ok=True)
    sil_short = np.zeros(int(0.14 * SR), dtype=np.float32)

    # Sampel 1: Bacaan Tartil Tepat (1 harakat = 0.24s, Mad Thabi'i = 0.48s [2 harakat])
    s1 = np.concatenate([
        synthesize_vowel_syllable(0.24, 140, "a"), sil_short,
        synthesize_vowel_syllable(0.23, 148, "i"), sil_short,
        synthesize_vowel_syllable(0.49, 152, "a"), sil_short,  # Mad Thabi'i 2 harakat tepat
        synthesize_vowel_syllable(0.24, 138, "u")
    ])
    sf.write("samples/01_tartil_mad_thabii_tepat.wav", s1, SR)

    # Sampel 2: Bacaan Tergesa-gesa (Mad Thabi'i terpotong hanya 1.1 harakat / 0.27s)
    s2 = np.concatenate([
        synthesize_vowel_syllable(0.24, 145, "a"), sil_short,
        synthesize_vowel_syllable(0.23, 150, "i"), sil_short,
        synthesize_vowel_syllable(0.27, 155, "a"), sil_short,  # Terlalu pendek untuk Mad!
        synthesize_vowel_syllable(0.22, 140, "u")
    ])
    sf.write("samples/02_tergesa_mad_kurang_panjang.wav", s2, SR)

    # Sampel 3: Bacaan Mad Wajib Muttashil (4.5 harakat = 1.08s)
    s3 = np.concatenate([
        synthesize_vowel_syllable(0.24, 142, "a"), sil_short,
        synthesize_vowel_syllable(1.08, 156, "a"), sil_short,  # Mad Wajib 4.5 harakat
        synthesize_vowel_syllable(0.25, 136, "i")
    ])
    sf.write("samples/03_mad_wajib_4_harakat.wav", s3, SR)

def build_dataset_and_train():
    rng = np.random.default_rng(42)
    X, y = [], []
    # Kelas: 0 = Harakat Pendek (1h), 1 = Mad Kurang Panjang (1.2-1.6h), 2 = Mad Thabi'i Tepat (1.8-2.3h), 3 = Mad Far'i Panjang (3.8-5.2h)
    specs = [
        (0, 0.85, 1.15, 0.72),
        (1, 1.25, 1.65, 0.65),
        (2, 1.80, 2.30, 0.88),
        (3, 3.80, 5.20, 0.90),
    ]
    for label, h_min, h_max, stab_base in specs:
        for _ in range(450):
            harakat_ratio = rng.uniform(h_min, h_max)
            energy_stability = np.clip(rng.normal(stab_base, 0.06), 0.3, 0.99)
            pitch_drift = np.abs(rng.normal(0.03 if label in [2, 3] else 0.08, 0.02))
            zcr_mean = np.clip(rng.normal(0.055, 0.012), 0.02, 0.12)
            spectral_flatness = np.clip(rng.normal(0.04, 0.015), 0.005, 0.15)
            X.append([harakat_ratio, energy_stability, pitch_drift, zcr_mean, spectral_flatness])
            y.append(label)

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int64)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=300, random_state=42))
    ])
    pipe.fit(X_train, y_train)
    print(classification_report(y_test, pipe.predict(X_test)))

    os.makedirs("outputs", exist_ok=True)
    joblib.dump(pipe, "outputs/tajwid_pipeline.pkl")

    initial_type = [("float_input", FloatTensorType([None, 5]))]
    onnx_model = convert_sklearn(pipe, initial_types=initial_type, target_opset=15)
    fp32_path = "outputs/tajwidlens_fp32.onnx"
    int8_path = "outputs/tajwidlens_int8.onnx"
    with open(fp32_path, "wb") as f:
        f.write(onnx_model.SerializeToString())

    quantize_dynamic(fp32_path, int8_path, weight_type=QuantType.QUInt8)
    print(f"ONNX INT8 size: {os.path.getsize(int8_path)/1024:.2f} KB")

if __name__ == "__main__":
    create_demo_recitations()
    build_dataset_and_train()
