"""
Musical Emotion Recognition & Transformation - Demo Script
Demonstrates the complete pipeline: emotion detection → audio transformation
"""

import os
import sys
import numpy as np
import librosa
import soundfile as sf
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt
from pathlib import Path

# Configuration
SR = 22050
N_MFCC = 13
HOP_LENGTH = 512
SEGMENT_LENGTH = 10  # seconds

# Get the project root directory
PROJECT_ROOT = Path(__file__).parent

def load_model():
    """Load the trained Random Forest model"""
    model_path = PROJECT_ROOT / "models" / "random_forest_model.pkl"
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}")
    model = joblib.load(model_path)
    print(f"✓ Loaded model from {model_path}")
    return model

def extract_features(y_segment, sr=SR, n_mfcc=N_MFCC, hop_length=HOP_LENGTH):
    """Extract audio features (MFCCs + spectral contrast)"""
    mfccs = librosa.feature.mfcc(y=y_segment, sr=sr, n_mfcc=n_mfcc, hop_length=hop_length)
    mfccs_mean = mfccs.mean(axis=1)
    spectral_contrast = librosa.feature.spectral_contrast(y=y_segment, sr=sr)
    spectral_contrast_mean = spectral_contrast.mean(axis=1)
    features_vector = np.concatenate([mfccs_mean, spectral_contrast_mean])
    return features_vector

def predict_emotions(features, model):
    """Predict arousal and valence from audio features"""
    # Preserve training feature order/names when available to avoid schema drift.
    if hasattr(model, "feature_names_in_"):
        input_df = pd.DataFrame([features], columns=model.feature_names_in_)
        prediction = model.predict(input_df)
    else:
        prediction = model.predict(features.reshape(1, -1))
    arousal, valence = prediction[0]
    # DEAM labels are centered around 0 and typically lie in [-1, 1].
    arousal = np.clip(arousal, -1, 1)
    valence = np.clip(valence, -1, 1)
    return arousal, valence

def get_emotion_label(arousal, valence):
    """Convert arousal/valence to human-readable emotion"""
    emotions = {
        (True, True): "Excited/Happy 😊",
        (True, False): "Angry/Frustrated 😠",
        (False, True): "Content/Calm 😌",
        (False, False): "Sad/Depressed 😢"
    }
    # Zero is the natural split between low/high for [-1, 1] labels.
    high_arousal = arousal > 0
    high_valence = valence > 0
    return emotions[(high_arousal, high_valence)]

def continuous_mapping(arousal, valence):
    """Map emotions to audio transformations (normal)"""
    # Emotion scale is centered at 0 and roughly bounded in [-1, 1].
    pitch_shift = 3.0 * valence           # [-3, +3] semitones
    time_stretch = 1.0 + 0.2 * arousal    # [0.8, 1.2]
    time_stretch = float(np.clip(time_stretch, 0.8, 1.2))
    return pitch_shift, time_stretch

def opposite_mapping(arousal, valence):
    """Map emotions to opposite transformations"""
    pitch_shift = -3.0 * valence
    time_stretch = 1.0 - 0.2 * arousal
    time_stretch = float(np.clip(time_stretch, 0.8, 1.2))
    return pitch_shift, time_stretch

def transform_audio_segment(y_segment, sr, pitch_shift, time_stretch):
    """Apply pitch shift and time stretch to audio"""
    # Pitch shift (in semitones)
    y_shifted = librosa.effects.pitch_shift(y_segment, sr=sr, n_steps=pitch_shift)
    # Time stretch
    y_transformed = librosa.effects.time_stretch(y_shifted, rate=time_stretch)
    return y_transformed


def apply_strength_to_mapping(pitch_shift, time_stretch, strength):
    """Scale transformation intensity while keeping tempo in a safe range."""
    scaled_pitch = pitch_shift * strength
    scaled_tempo = 1.0 + (time_stretch - 1.0) * strength
    scaled_tempo = float(np.clip(scaled_tempo, 0.6, 1.4))
    return float(scaled_pitch), scaled_tempo


def _butter_filter(y_audio, sr, cutoff_hz, btype):
    nyquist = 0.5 * sr
    norm_cutoff = max(1e-5, min(0.999, cutoff_hz / nyquist))
    b, a = butter(4, norm_cutoff, btype=btype)
    return filtfilt(b, a, y_audio)


def apply_tonal_coloring(y_audio, sr, target_arousal, target_valence, strength):
    """Color timbre to reinforce target emotion direction (brighter/softer or darker/heavier)."""
    colored = np.asarray(y_audio, dtype=np.float32)
    intensity = float(np.clip((strength - 1.0) / 4.0, 0.0, 1.0))

    if target_valence < 0:
        # Sadder tone: reduce brightness with stronger low-pass.
        cutoff = 3600 - 2400 * intensity
        colored = _butter_filter(colored, sr, cutoff_hz=cutoff, btype="low")
    else:
        # Happier tone: increase brightness via high-pass + preemphasis.
        cutoff = 140 + 180 * intensity
        colored = _butter_filter(colored, sr, cutoff_hz=cutoff, btype="high")
        colored = librosa.effects.preemphasis(colored, coef=0.90 + 0.06 * intensity)

    if target_arousal < 0:
        colored = colored * (0.94 - 0.22 * intensity)
    else:
        colored = colored * (1.02 + 0.12 * intensity)

    peak = np.max(np.abs(colored))
    if peak > 0:
        colored = 0.98 * colored / peak
    return colored.astype(np.float32)


def predict_track_emotion(y_audio, sr, model):
    """Predict average arousal and valence across 10-second segments for an audio array."""
    duration = librosa.get_duration(y=y_audio, sr=sr)
    num_segments = max(1, int(np.ceil(duration / SEGMENT_LENGTH)))
    arousal_values = []
    valence_values = []

    for i in range(num_segments):
        start_time = i * SEGMENT_LENGTH
        end_time = min((i + 1) * SEGMENT_LENGTH, duration)
        start_sample = int(start_time * sr)
        end_sample = int(end_time * sr)
        y_segment = y_audio[start_sample:end_sample]
        features = extract_features(y_segment, sr, N_MFCC, HOP_LENGTH)
        arousal, valence = predict_emotions(features, model)
        arousal_values.append(float(arousal))
        valence_values.append(float(valence))

    return float(np.mean(arousal_values)), float(np.mean(valence_values))


def build_transformed_track(y_audio, sr, arousal_list, valence_list, mode="amplified", strength=1.0, overall_avg=None):
    """Transform audio segment-wise using detected emotions and a selected strength."""
    duration = librosa.get_duration(y=y_audio, sr=sr)
    num_segments = max(1, int(np.ceil(duration / SEGMENT_LENGTH)))
    transformed_segments = []

    if overall_avg is None:
        overall_avg = (float(np.mean(arousal_list)), float(np.mean(valence_list)))

    if mode == "inverted":
        target_arousal = -float(overall_avg[0])
        target_valence = -float(overall_avg[1])
        global_pitch, global_tempo = continuous_mapping(target_arousal, target_valence)
        global_pitch, global_tempo = apply_strength_to_mapping(global_pitch, global_tempo, strength)
    else:
        target_arousal = float(overall_avg[0])
        target_valence = float(overall_avg[1])

    for i in range(num_segments):
        start_time = i * SEGMENT_LENGTH
        end_time = min((i + 1) * SEGMENT_LENGTH, duration)
        start_sample = int(start_time * sr)
        end_sample = int(end_time * sr)
        y_segment = y_audio[start_sample:end_sample]
        if mode == "inverted":
            pitch_shift, time_stretch = global_pitch, global_tempo
        else:
            # For amplification, keep local emotional contour per segment.
            seg_pitch, seg_tempo = continuous_mapping(float(arousal_list[i]), float(valence_list[i]))
            pitch_shift, time_stretch = apply_strength_to_mapping(seg_pitch, seg_tempo, strength)

        transformed_segments.append(transform_audio_segment(y_segment, sr, pitch_shift, time_stretch))

    y_full = np.concatenate(transformed_segments)
    if mode == "inverted":
        y_full = apply_tonal_coloring(
            y_audio=y_full,
            sr=sr,
            target_arousal=target_arousal,
            target_valence=target_valence,
            strength=strength,
        )
    return y_full


def choose_best_strength(y_audio, sr, arousal_list, valence_list, model, original_avg, mode):
    """Select transformation strength based on model-predicted emotional shift."""
    if mode == "inverted":
        strengths = [1.0, 1.8, 2.6, 3.4, 4.2, 5.0]
    else:
        strengths = [1.0, 1.4, 1.8, 2.2, 2.6]
    orig_a, orig_v = original_avg
    best = None

    for strength in strengths:
        y_candidate = build_transformed_track(
            y_audio=y_audio,
            sr=sr,
            arousal_list=arousal_list,
            valence_list=valence_list,
            mode=mode,
            strength=strength,
            overall_avg=original_avg,
        )
        cand_a, cand_v = predict_track_emotion(y_candidate, sr, model)

        # Project candidate onto original emotion direction.
        projection = cand_a * orig_a + cand_v * orig_v

        if mode == "inverted":
            # Better inversion = stronger opposite projection and sign flips.
            sign_flip_bonus = 0.0
            if abs(orig_a) > 0.05 and np.sign(cand_a) == -np.sign(orig_a):
                sign_flip_bonus += 0.5
            if abs(orig_v) > 0.05 and np.sign(cand_v) == -np.sign(orig_v):
                sign_flip_bonus += 0.5
            score = (-projection) + sign_flip_bonus
        else:
            # Better amplification = larger projection in same direction.
            score = projection

        if best is None or score > best["score"]:
            best = {
                "strength": strength,
                "score": float(score),
                "avg_arousal": float(cand_a),
                "avg_valence": float(cand_v),
                "audio": y_candidate,
            }

    return best


def save_emotion_analysis_outputs(segment_rows, avg_arousal, avg_valence, output_dir, input_audio_path):
    """Save segment-level calculations and visualization plots."""
    output_dir = Path(output_dir)
    base_name = Path(input_audio_path).stem

    # Save segment-level calculations as CSV
    analysis_df = pd.DataFrame(segment_rows)
    csv_path = output_dir / f"emotion_segment_analysis_{base_name}.csv"
    analysis_df.to_csv(csv_path, index=False)

    # Save human-readable summary with explicit averaging calculation
    sum_arousal = float(analysis_df["arousal"].sum())
    sum_valence = float(analysis_df["valence"].sum())
    n_segments = int(len(analysis_df))
    txt_path = output_dir / f"emotion_calculations_{base_name}.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("EMOTION CALCULATION SUMMARY\n")
        f.write("=" * 40 + "\n\n")
        f.write(f"Input file: {input_audio_path}\n")
        f.write(f"Number of segments: {n_segments}\n\n")
        f.write("Arousal average computation:\n")
        f.write(f"  sum(arousal_i) = {sum_arousal:.6f}\n")
        f.write(f"  avg_arousal = sum(arousal_i) / N = {sum_arousal:.6f} / {n_segments} = {avg_arousal:.6f}\n\n")
        f.write("Valence average computation:\n")
        f.write(f"  sum(valence_i) = {sum_valence:.6f}\n")
        f.write(f"  avg_valence = sum(valence_i) / N = {sum_valence:.6f} / {n_segments} = {avg_valence:.6f}\n\n")
        f.write("Per-segment predictions:\n")
        f.write("segment,start_time_s,end_time_s,arousal,valence,emotion\n")
        for row in segment_rows:
            f.write(
                f"{row['segment']},{row['start_time_s']:.2f},{row['end_time_s']:.2f},"
                f"{row['arousal']:.6f},{row['valence']:.6f},{row['emotion']}\n"
            )

    # Plot 1: Segment-wise arousal and valence with overall means
    fig1_path = output_dir / f"emotion_timeseries_{base_name}.png"
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(13, 7))
    x = analysis_df["segment"].to_numpy()
    arousal_values = analysis_df["arousal"].to_numpy()
    valence_values = analysis_df["valence"].to_numpy()

    ax.plot(x, arousal_values, color="#e63946", linewidth=2.6, marker="o", markersize=6, label="Arousal")
    ax.plot(x, valence_values, color="#457b9d", linewidth=2.6, marker="s", markersize=6, label="Valence")

    ax.fill_between(x, arousal_values, avg_arousal, color="#e63946", alpha=0.10)
    ax.fill_between(x, valence_values, avg_valence, color="#457b9d", alpha=0.10)

    ax.axhline(avg_arousal, linestyle="--", linewidth=2, color="#d62828", label=f"Avg Arousal = {avg_arousal:.3f}")
    ax.axhline(avg_valence, linestyle="--", linewidth=2, color="#1d3557", label=f"Avg Valence = {avg_valence:.3f}")

    max_arousal_idx = int(np.argmax(arousal_values))
    max_valence_idx = int(np.argmax(valence_values))
    ax.scatter([x[max_arousal_idx]], [arousal_values[max_arousal_idx]], s=130, color="#d62828", edgecolor="white", linewidth=1.2, zorder=5)
    ax.scatter([x[max_valence_idx]], [valence_values[max_valence_idx]], s=130, color="#1d3557", edgecolor="white", linewidth=1.2, zorder=5)
    ax.annotate(
        f"Peak Arousal\nS{x[max_arousal_idx]}: {arousal_values[max_arousal_idx]:.2f}",
        xy=(x[max_arousal_idx], arousal_values[max_arousal_idx]),
        xytext=(10, 16),
        textcoords="offset points",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", alpha=0.8),
        arrowprops=dict(arrowstyle="->", alpha=0.6),
    )
    ax.annotate(
        f"Peak Valence\nS{x[max_valence_idx]}: {valence_values[max_valence_idx]:.2f}",
        xy=(x[max_valence_idx], valence_values[max_valence_idx]),
        xytext=(10, -30),
        textcoords="offset points",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", alpha=0.8),
        arrowprops=dict(arrowstyle="->", alpha=0.6),
    )

    ax.set_title("Segment-wise Emotion Predictions", fontsize=15, pad=12, weight="bold")
    ax.set_xlabel("Segment Number", fontsize=11)
    ax.set_ylabel("Predicted Value (-1 to 1)", fontsize=11)
    ax.set_ylim(-1, 1)
    ax.set_xlim(1, max(1, n_segments))
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", frameon=True)
    plt.tight_layout()
    plt.savefig(fig1_path, dpi=260)
    plt.close()

    # Plot 2: Arousal-Valence scatter with centroid and quadrants
    fig2_path = output_dir / f"arousal_valence_scatter_{base_name}.png"
    fig, ax = plt.subplots(figsize=(9, 9))

    ax.axvspan(0.0, 1.0, ymin=0.5, ymax=1.0, facecolor="#ffd6a5", alpha=0.25)   # Happy/Excited
    ax.axvspan(0.0, 1.0, ymin=0.0, ymax=0.5, facecolor="#ffadad", alpha=0.25)   # Angry/Frustrated
    ax.axvspan(-1.0, 0.0, ymin=0.5, ymax=1.0, facecolor="#caffbf", alpha=0.25)  # Calm/Content
    ax.axvspan(-1.0, 0.0, ymin=0.0, ymax=0.5, facecolor="#bde0fe", alpha=0.25)  # Sad/Depressed

    ax.scatter(
        analysis_df["arousal"],
        analysis_df["valence"],
        s=75,
        color="#2a9d8f",
        edgecolors="white",
        linewidth=0.9,
        alpha=0.9,
        label="Segments",
    )
    ax.plot(analysis_df["arousal"], analysis_df["valence"], color="#2a9d8f", alpha=0.35, linewidth=1.5)
    ax.scatter([avg_arousal], [avg_valence], marker="*", s=380, color="#e76f51", edgecolors="black", linewidth=1.0, label="Song Average")
    ax.axvline(0.0, linestyle="--", linewidth=1.5, color="#6c757d")
    ax.axhline(0.0, linestyle="--", linewidth=1.5, color="#6c757d")
    ax.text(0.5, 0.9, "Excited/Happy", ha="center", va="center", fontsize=10, weight="bold")
    ax.text(0.5, -0.9, "Angry/Frustrated", ha="center", va="center", fontsize=10, weight="bold")
    ax.text(-0.5, 0.9, "Content/Calm", ha="center", va="center", fontsize=10, weight="bold")
    ax.text(-0.5, -0.9, "Sad/Depressed", ha="center", va="center", fontsize=10, weight="bold")

    ax.annotate(
        f"Average\n({avg_arousal:.2f}, {avg_valence:.2f})",
        xy=(avg_arousal, avg_valence),
        xytext=(12, 12),
        textcoords="offset points",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", alpha=0.85),
    )

    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_xlabel("Arousal", fontsize=11)
    ax.set_ylabel("Valence", fontsize=11)
    ax.set_title("Arousal-Valence Space", fontsize=15, pad=12, weight="bold")
    ax.grid(alpha=0.2)
    ax.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    plt.savefig(fig2_path, dpi=260)
    plt.close()

    return csv_path, txt_path, fig1_path, fig2_path

def demo(audio_file, output_dir=None):
    """Run the complete emotion recognition and transformation pipeline"""
    
    if output_dir is None:
        output_dir = PROJECT_ROOT / "demo_output"
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    
    # Load audio file
    if not os.path.exists(audio_file):
        raise FileNotFoundError(f"Audio file not found: {audio_file}")
    
    print(f"\n{'='*60}")
    print("🎵 MUSICAL EMOTION RECOGNITION & TRANSFORMATION DEMO")
    print(f"{'='*60}\n")
    
    print(f"📂 Input audio: {audio_file}")
    y, sr = librosa.load(audio_file, sr=SR)
    duration = librosa.get_duration(y=y, sr=sr)
    print(f"⏱️  Duration: {duration:.2f}s | Sample Rate: {sr}Hz")
    
    # Load model
    model = load_model()
    
    # Process in segments and collect emotions
    num_segments = max(1, int(np.ceil(duration / SEGMENT_LENGTH)))
    print(f"\n📊 Processing {num_segments} segment(s)...\n")
    
    arousal_list = []
    valence_list = []
    segment_rows = []
    normal_segments = []
    opposite_segments = []
    
    for i in range(num_segments):
        start_time = i * SEGMENT_LENGTH
        end_time = min((i + 1) * SEGMENT_LENGTH, duration)
        start_sample = int(start_time * sr)
        end_sample = int(end_time * sr)
        y_segment = y[start_sample:end_sample]
        
        # Extract and predict
        features = extract_features(y_segment, sr, N_MFCC, HOP_LENGTH)
        arousal, valence = predict_emotions(features, model)
        arousal_list.append(arousal)
        valence_list.append(valence)
        
        emotion_label = get_emotion_label(arousal, valence)
        print(f"Segment {i+1}/{num_segments} [{start_time:.1f}s-{end_time:.1f}s]")
        print(f"  Arousal: {arousal:.3f} (Energy level)")
        print(f"  Valence: {valence:.3f} (Positivity level)")
        print(f"  Emotion: {emotion_label}\n")

        segment_rows.append({
            "segment": i + 1,
            "start_time_s": float(start_time),
            "end_time_s": float(end_time),
            "arousal": float(arousal),
            "valence": float(valence),
            "emotion": emotion_label,
        })
        
        # Initial transforms (will be replaced by tuned transforms after analysis)
        pitch_n, tempo_n = continuous_mapping(arousal, valence)
        pitch_o, tempo_o = opposite_mapping(arousal, valence)
        normal_segments.append(transform_audio_segment(y_segment, sr, pitch_n, tempo_n))
        opposite_segments.append(transform_audio_segment(y_segment, sr, pitch_o, tempo_o))
    
    # Concatenate baseline transformed segments
    y_normal_full = np.concatenate(normal_segments)
    y_opposite_full = np.concatenate(opposite_segments)
    
    # Save outputs
    output_original = output_dir / "01_original.wav"
    output_normal = output_dir / "02_emotion_amplified.wav"
    output_opposite = output_dir / "03_emotion_inverted.wav"
    
    sf.write(output_original, y, sr)
    sf.write(output_normal, y_normal_full, sr)
    sf.write(output_opposite, y_opposite_full, sr)
    
    print(f"{'='*60}")
    print("✅ DEMO COMPLETE - FILES SAVED:")
    print(f"{'='*60}")
    print(f"📁 Output directory: {output_dir}\n")
    print(f"1️⃣  {output_original.name} - Original audio")
    print(f"2️⃣  {output_normal.name} - Emotion amplified (enhance detected feeling)")
    print(f"3️⃣  {output_opposite.name} - Emotion inverted (opposite feeling)\n")
    
    # Summary statistics
    avg_arousal = np.mean(arousal_list)
    avg_valence = np.mean(valence_list)
    overall_emotion = get_emotion_label(avg_arousal, avg_valence)

    # Closed-loop tuning: choose strength that maximizes amplification/inversion objective.
    amplified_best = choose_best_strength(
        y_audio=y,
        sr=sr,
        arousal_list=arousal_list,
        valence_list=valence_list,
        model=model,
        original_avg=(float(avg_arousal), float(avg_valence)),
        mode="amplified",
    )
    inverted_best = choose_best_strength(
        y_audio=y,
        sr=sr,
        arousal_list=arousal_list,
        valence_list=valence_list,
        model=model,
        original_avg=(float(avg_arousal), float(avg_valence)),
        mode="inverted",
    )

    # Replace output files with tuned versions.
    y_normal_full = amplified_best["audio"]
    y_opposite_full = inverted_best["audio"]
    sf.write(output_normal, y_normal_full, sr)
    sf.write(output_opposite, y_opposite_full, sr)

    csv_path, txt_path, fig1_path, fig2_path = save_emotion_analysis_outputs(
        segment_rows=segment_rows,
        avg_arousal=float(avg_arousal),
        avg_valence=float(avg_valence),
        output_dir=output_dir,
        input_audio_path=audio_file,
    )
    
    print(f"📈 OVERALL ANALYSIS:")
    print(f"   Average Arousal: {avg_arousal:.3f}")
    print(f"   Average Valence: {avg_valence:.3f}")
    print(f"   Overall Emotion: {overall_emotion}\n")

    print("🎛️  TRANSFORMATION CALIBRATION:")
    print(
        f"   Amplified strength: {amplified_best['strength']:.1f} -> "
        f"Arousal {amplified_best['avg_arousal']:.3f}, Valence {amplified_best['avg_valence']:.3f} "
        f"({get_emotion_label(amplified_best['avg_arousal'], amplified_best['avg_valence'])})"
    )
    print(
        f"   Inverted strength:  {inverted_best['strength']:.1f} -> "
        f"Arousal {inverted_best['avg_arousal']:.3f}, Valence {inverted_best['avg_valence']:.3f} "
        f"({get_emotion_label(inverted_best['avg_arousal'], inverted_best['avg_valence'])})\n"
    )

    print("📊 CALCULATION + GRAPH OUTPUTS:")
    print(f"   Segment CSV: {csv_path.name}")
    print(f"   Calculation summary: {txt_path.name}")
    print(f"   Segment time-series plot: {fig1_path.name}")
    print(f"   Arousal-valence scatter: {fig2_path.name}\n")
    
    print("Try playing all three files to hear the difference! 🎧\n")

    return {
        "base_name": Path(audio_file).stem,
        "avg_arousal": float(avg_arousal),
        "avg_valence": float(avg_valence),
        "overall_emotion": overall_emotion,
        "amplified_strength": amplified_best['strength'],
        "inverted_strength": inverted_best['strength'],
        "segments": segment_rows,
        "output_dir": str(output_dir)
    }

if __name__ == "__main__":
    # Check if audio file is provided as argument
    if len(sys.argv) > 1:
        audio_file = sys.argv[1]
    else:
        # Look for any audio file in the project
        audio_patterns = ["*.wav", "*.mp3", "*.m4a", "*.flac"]
        audio_files = []
        for pattern in audio_patterns:
            audio_files.extend(PROJECT_ROOT.glob(f"**/{pattern}"))
        
        if audio_files:
            audio_file = audio_files[0]
            print(f"Found audio file: {audio_file}")
        else:
            print("❌ No audio file found!")
            print("\nUsage: python demo.py <audio_file>")
            print("Example: python demo.py my_song.wav")
            sys.exit(1)
    
    try:
        demo(audio_file)
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
