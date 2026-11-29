"""
AI-Integrated Signal Analysis for Distributed Fibre Optic Sensing (DAS)
=======================================================================
Mini project code (software-only, uses SIMULATED DAS-like vibration data)

Pipeline
    1. Simulate DAS vibration signals for 5 event classes
    2. Pre-process (band-pass filter + normalisation)
    3. Feature extraction (time, frequency) and spectrograms
    4. Train models: Random Forest, SVM (features) and CNN (spectrograms)
    5. Evaluate: accuracy, confusion matrix, SNR robustness,
       comparison with a conventional threshold detector

Run in Google Colab or locally:  python das_ai_signal_analysis.py
Needs: numpy scipy scikit-learn matplotlib seaborn (tensorflow for the CNN)
"""

import os
import warnings
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import signal, stats
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)

warnings.filterwarnings("ignore")
SEED = 42
rng = np.random.default_rng(SEED)
np.random.seed(SEED)

OUT_DIR = "results"
os.makedirs(OUT_DIR, exist_ok=True)

# ----------------------------------------------------------------------
# 0. PARAMETERS
# ----------------------------------------------------------------------
FS = 1000                 # sampling rate (Hz) -> max usable frequency 500 Hz
DURATION = 2.0            # seconds per sample window
N_SAMPLES = int(FS * DURATION)
SAMPLES_PER_CLASS = 300
CLASSES = ["Background", "Walking", "Vehicle", "Digging", "Fence shaking"]
SNR_RANGE_DB = (0, 20)    # random SNR used for the training/test data


# ----------------------------------------------------------------------
# 1. SIGNAL SIMULATION  (stand-in for real DAS channel data)
# ----------------------------------------------------------------------
def time_axis():
    return np.arange(N_SAMPLES) / FS


def damped_pulse(t, t0, f0, decay):
    """A single impact: decaying sinusoid starting at time t0."""
    x = np.zeros_like(t)
    m = t >= t0
    x[m] = np.exp(-decay * (t[m] - t0)) * np.sin(2 * np.pi * f0 * (t[m] - t0))
    return x


def gen_background(t):
    """Slow wind/ambient vibration (low frequency only)."""
    f = rng.uniform(1, 8)
    return 0.3 * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))


def gen_walking(t):
    """Periodic footsteps ~1.5-2.2 Hz, each a 20-60 Hz damped pulse."""
    step_rate = rng.uniform(1.5, 2.2)
    x = np.zeros_like(t)
    t0 = rng.uniform(0, 1 / step_rate)
    while t0 < DURATION:
        x += damped_pulse(t, t0, rng.uniform(20, 60), rng.uniform(15, 30))
        t0 += 1 / step_rate + rng.normal(0, 0.03)
    return x


def gen_vehicle(t):
    """Continuous low-frequency engine/rolling hum with harmonics."""
    f0 = rng.uniform(12, 35)
    x = sum((1 / k) * np.sin(2 * np.pi * k * f0 * t + rng.uniform(0, 6.28))
            for k in range(1, 5))
    am = 1 + 0.3 * np.sin(2 * np.pi * rng.uniform(0.3, 1.2) * t)
    return 0.8 * x * am


def gen_digging(t):
    """Irregular broadband impacts (pickaxe/shovel), 50-300 Hz."""
    x = np.zeros_like(t)
    t0 = rng.uniform(0, 0.5)
    while t0 < DURATION:
        x += rng.uniform(0.8, 1.5) * damped_pulse(
            t, t0, rng.uniform(50, 300), rng.uniform(25, 60))
        t0 += rng.uniform(0.35, 0.9)
    return x


def gen_fence(t):
    """High-frequency rattling bursts (100-250 Hz) with random on/off."""
    f0 = rng.uniform(100, 250)
    carrier = np.sin(2 * np.pi * (f0 + 20 * np.sin(2 * np.pi * 2 * t)) * t)
    envelope = (np.sin(2 * np.pi * rng.uniform(1, 3) * t) > 0).astype(float)
    envelope = np.convolve(envelope, np.ones(50) / 50, mode="same")
    return 0.9 * carrier * envelope


GENERATORS = [gen_background, gen_walking, gen_vehicle, gen_digging, gen_fence]


def add_noise(x, snr_db):
    """Add white Gaussian noise so that signal power / noise power = SNR."""
    p_sig = np.mean(x ** 2) + 1e-12
    p_noise = p_sig / (10 ** (snr_db / 10))
    return x + rng.normal(0, np.sqrt(p_noise), size=x.shape)


def make_dataset(samples_per_class, snr_range=SNR_RANGE_DB, fixed_snr=None):
    t = time_axis()
    X, y = [], []
    for label, gen in enumerate(GENERATORS):
        for _ in range(samples_per_class):
            s = gen(t)
            snr = fixed_snr if fixed_snr is not None else rng.uniform(*snr_range)
            if label == 0:           # background: noise-floor dominated
                s = add_noise(s, snr_db=snr + 5)
            else:
                s = add_noise(s, snr_db=snr)
            X.append(s)
            y.append(label)
    return np.array(X), np.array(y)


# ----------------------------------------------------------------------
# 2. PRE-PROCESSING
# ----------------------------------------------------------------------
def bandpass(x, low=2, high=400, order=4):
    """Zero-phase Butterworth band-pass filter (removes drift/out-of-band noise)."""
    sos = signal.butter(order, [low, high], btype="band", fs=FS, output="sos")
    return signal.sosfiltfilt(sos, x, axis=-1)


def preprocess(X):
    Xf = bandpass(X)
    Xf = Xf - Xf.mean(axis=1, keepdims=True)           # remove DC offset
    return Xf


# ----------------------------------------------------------------------
# 3. FEATURE EXTRACTION
# ----------------------------------------------------------------------
BANDS = [(2, 20), (20, 60), (60, 150), (150, 400)]


def extract_features(x):
    """Return a feature vector (time + frequency domain) for one window."""
    # --- time domain ---
    rms = np.sqrt(np.mean(x ** 2))
    peak = np.max(np.abs(x))
    feats = [
        rms,
        peak,
        peak / (rms + 1e-12),                          # crest factor
        stats.kurtosis(x),
        stats.skew(x),
        np.mean(np.abs(np.diff(np.sign(x))) > 0),      # zero-crossing rate
    ]
    # --- frequency domain (Welch PSD) ---
    f, pxx = signal.welch(x, fs=FS, nperseg=256)
    pxx_n = pxx / (pxx.sum() + 1e-12)
    centroid = np.sum(f * pxx_n)
    bandwidth = np.sqrt(np.sum(((f - centroid) ** 2) * pxx_n))
    entropy = -np.sum(pxx_n * np.log2(pxx_n + 1e-12))
    dom_freq = f[np.argmax(pxx)]
    feats += [centroid, bandwidth, entropy, dom_freq]
    for lo, hi in BANDS:                               # band energy ratios
        m = (f >= lo) & (f < hi)
        feats.append(pxx[m].sum() / (pxx.sum() + 1e-12))
    return np.array(feats)


FEATURE_NAMES = (["RMS", "Peak", "Crest factor", "Kurtosis", "Skewness", "ZCR",
                  "Spectral centroid", "Bandwidth", "Spectral entropy",
                  "Dominant freq"] + [f"Band {lo}-{hi} Hz" for lo, hi in BANDS])


def feature_matrix(X):
    return np.array([extract_features(x) for x in X])


def to_spectrogram(x):
    """Log-magnitude spectrogram (image) used as CNN input."""
    f, tt, sxx = signal.spectrogram(x, fs=FS, nperseg=128, noverlap=96)
    sxx = np.log10(sxx + 1e-10)
    sxx = (sxx - sxx.mean()) / (sxx.std() + 1e-9)      # per-image normalisation
    return sxx


def spectrogram_tensor(X):
    S = np.array([to_spectrogram(x) for x in X])
    return S[..., np.newaxis].astype("float32")        # (N, freq, time, 1)


# ----------------------------------------------------------------------
# 4. MODELS
# ----------------------------------------------------------------------
def build_cnn(input_shape, n_classes):
    from tensorflow import keras
    from tensorflow.keras import layers
    model = keras.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv2D(16, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.3),
        layers.Dense(64, activation="relu"),
        layers.Dense(n_classes, activation="softmax"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


# ----------------------------------------------------------------------
# 5. CONVENTIONAL BASELINE (threshold detector)
# ----------------------------------------------------------------------
def threshold_detector(X_proc, thr):
    """Flag 'event' (1) if the RMS energy exceeds a fixed threshold."""
    rms = np.sqrt(np.mean(X_proc ** 2, axis=1))
    return (rms > thr).astype(int)


# ----------------------------------------------------------------------
# 6. PLOTTING HELPERS
# ----------------------------------------------------------------------
def plot_examples(X_raw, y):
    t = time_axis()
    fig, axes = plt.subplots(len(CLASSES), 2, figsize=(12, 10))
    for i, name in enumerate(CLASSES):
        idx = np.where(y == i)[0][0]
        x = bandpass(X_raw[idx])
        axes[i, 0].plot(t, x, lw=0.7)
        axes[i, 0].set_ylabel(name, fontsize=9)
        f, tt, sxx = signal.spectrogram(x, fs=FS, nperseg=128, noverlap=96)
        axes[i, 1].pcolormesh(tt, f, 10 * np.log10(sxx + 1e-12), shading="auto")
        axes[i, 1].set_ylabel("Hz")
    axes[0, 0].set_title("Time-domain signal")
    axes[0, 1].set_title("Spectrogram")
    axes[-1, 0].set_xlabel("Time (s)")
    axes[-1, 1].set_xlabel("Time (s)")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/fig1_example_signals.png", dpi=150)
    plt.show()


def plot_cm(y_true, y_pred, title, fname):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASSES, yticklabels=CLASSES)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(title)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/{fname}", dpi=150)
    plt.show()


# ----------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------
def main():
    print("=== 1. Generating simulated DAS dataset ===")
    X_raw, y = make_dataset(SAMPLES_PER_CLASS)
    print("Dataset shape:", X_raw.shape, "| classes:", CLASSES)
    plot_examples(X_raw, y)

    print("\n=== 2. Pre-processing ===")
    X_proc = preprocess(X_raw)

    print("\n=== 3. Feature extraction ===")
    F = feature_matrix(X_proc)
    print("Feature matrix:", F.shape)

    idx = np.arange(len(y))
    idx_tr, idx_te = train_test_split(idx, test_size=0.2, stratify=y,
                                      random_state=SEED)
    idx_tr, idx_va = train_test_split(idx_tr, test_size=0.15,
                                      stratify=y[idx_tr], random_state=SEED)

    scaler = StandardScaler().fit(F[idx_tr])
    F_tr, F_va, F_te = (scaler.transform(F[i]) for i in (idx_tr, idx_va, idx_te))
    y_tr, y_va, y_te = y[idx_tr], y[idx_va], y[idx_te]

    results = {}

    # ---------------- Random Forest ----------------
    print("\n=== 4a. Random Forest ===")
    rf = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1)
    rf.fit(F_tr, y_tr)
    p_rf = rf.predict(F_te)
    results["Random Forest"] = accuracy_score(y_te, p_rf)
    print(classification_report(y_te, p_rf, target_names=CLASSES))
    plot_cm(y_te, p_rf, "Random Forest - Confusion Matrix", "fig2_cm_rf.png")

    imp = rf.feature_importances_
    order = np.argsort(imp)[::-1]
    plt.figure(figsize=(8, 5))
    plt.barh(np.array(FEATURE_NAMES)[order][::-1], imp[order][::-1])
    plt.title("Random Forest - Feature Importance")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/fig3_feature_importance.png", dpi=150)
    plt.show()

    # ---------------- SVM ----------------
    print("\n=== 4b. SVM (RBF) ===")
    svm = SVC(kernel="rbf", C=10, gamma="scale")
    svm.fit(F_tr, y_tr)
    p_svm = svm.predict(F_te)
    results["SVM"] = accuracy_score(y_te, p_svm)
    print(classification_report(y_te, p_svm, target_names=CLASSES))
    plot_cm(y_te, p_svm, "SVM - Confusion Matrix", "fig4_cm_svm.png")

    # ---------------- CNN ----------------
    cnn = None
    try:
        import tensorflow as tf
        tf.random.set_seed(SEED)
        print("\n=== 4c. CNN on spectrograms ===")
        S = spectrogram_tensor(X_proc)
        S_tr, S_va, S_te = S[idx_tr], S[idx_va], S[idx_te]
        cnn = build_cnn(S.shape[1:], len(CLASSES))
        cnn.summary()
        hist = cnn.fit(S_tr, y_tr, validation_data=(S_va, y_va),
                       epochs=30, batch_size=32, verbose=2)
        p_cnn = np.argmax(cnn.predict(S_te, verbose=0), axis=1)
        results["CNN"] = accuracy_score(y_te, p_cnn)
        print(classification_report(y_te, p_cnn, target_names=CLASSES))
        plot_cm(y_te, p_cnn, "CNN - Confusion Matrix", "fig5_cm_cnn.png")

        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        ax[0].plot(hist.history["accuracy"], label="train")
        ax[0].plot(hist.history["val_accuracy"], label="validation")
        ax[0].set_title("CNN accuracy"); ax[0].set_xlabel("Epoch"); ax[0].legend()
        ax[1].plot(hist.history["loss"], label="train")
        ax[1].plot(hist.history["val_loss"], label="validation")
        ax[1].set_title("CNN loss"); ax[1].set_xlabel("Epoch"); ax[1].legend()
        plt.tight_layout()
        plt.savefig(f"{OUT_DIR}/fig6_cnn_training.png", dpi=150)
        plt.show()
    except ImportError:
        print("\nTensorFlow not installed -> CNN skipped "
              "(pip install tensorflow, or run in Google Colab).")

    # ---------------- Baseline: threshold detector ----------------
    print("\n=== 5. Conventional threshold detector (event vs no event) ===")
    rms_all = np.sqrt(np.mean(X_proc ** 2, axis=1))
    thr = np.median(rms_all[y == 0]) * 1.5            # fixed hand-set threshold
    y_bin_te = (y_te != 0).astype(int)
    p_thr = threshold_detector(X_proc[idx_te], thr)
    tn = np.sum((p_thr == 0) & (y_bin_te == 0))
    fp = np.sum((p_thr == 1) & (y_bin_te == 0))
    thr_far = fp / max(fp + tn, 1)
    thr_acc = accuracy_score(y_bin_te, p_thr)
    p_rf_bin = (p_rf != 0).astype(int)
    fp_rf = np.sum((p_rf_bin == 1) & (y_bin_te == 0))
    tn_rf = np.sum((p_rf_bin == 0) & (y_bin_te == 0))
    rf_far = fp_rf / max(fp_rf + tn_rf, 1)
    rf_bin_acc = accuracy_score(y_bin_te, p_rf_bin)
    print(f"Threshold detector : accuracy={thr_acc:.3f}  false-alarm rate={thr_far:.3f}")
    print(f"Random Forest      : accuracy={rf_bin_acc:.3f}  false-alarm rate={rf_far:.3f}")
    print("(Threshold detector can only say event / no event; "
          "AI models also identify WHICH event.)")

    # ---------------- Robustness vs SNR ----------------
    print("\n=== 6. Robustness to noise (accuracy vs SNR) ===")
    snr_levels = [-5, 0, 5, 10, 15, 20]
    acc_rf_snr, acc_svm_snr, acc_cnn_snr = [], [], []
    for snr in snr_levels:
        Xn_raw, yn = make_dataset(60, fixed_snr=snr)
        Xn = preprocess(Xn_raw)
        Fn = scaler.transform(feature_matrix(Xn))
        acc_rf_snr.append(accuracy_score(yn, rf.predict(Fn)))
        acc_svm_snr.append(accuracy_score(yn, svm.predict(Fn)))
        if cnn is not None:
            pn = np.argmax(cnn.predict(spectrogram_tensor(Xn), verbose=0), axis=1)
            acc_cnn_snr.append(accuracy_score(yn, pn))
        print(f"SNR {snr:>3} dB | RF={acc_rf_snr[-1]:.3f} | SVM={acc_svm_snr[-1]:.3f}"
              + (f" | CNN={acc_cnn_snr[-1]:.3f}" if cnn is not None else ""))

    plt.figure(figsize=(7, 4.5))
    plt.plot(snr_levels, acc_rf_snr, "o-", label="Random Forest")
    plt.plot(snr_levels, acc_svm_snr, "s-", label="SVM")
    if cnn is not None:
        plt.plot(snr_levels, acc_cnn_snr, "^-", label="CNN")
    plt.xlabel("SNR (dB)"); plt.ylabel("Accuracy")
    plt.title("Classification accuracy vs noise level")
    plt.grid(alpha=0.3); plt.legend()
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/fig7_accuracy_vs_snr.png", dpi=150)
    plt.show()

    # ---------------- Summary ----------------
    print("\n=== FINAL COMPARISON (test set) ===")
    print(f"{'Model':<16}{'Accuracy':>10}")
    for k, v in results.items():
        print(f"{k:<16}{v:>10.3f}")
    print(f"\nAll figures saved in the '{OUT_DIR}/' folder.")


if __name__ == "__main__":
    main()
