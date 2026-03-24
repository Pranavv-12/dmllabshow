"""Generate a synthetic 1878.mp3 file for testing"""
import numpy as np
import soundfile as sf
from pathlib import Path

# Create synthetic audio with higher arousal and valence (opposite of Night Changes)
# Night Changes was sad/calm, so let's create something happier/more energetic

sr = 22050
duration = 20  # 20 seconds
t = np.linspace(0, duration, int(sr * duration))

# Create a more energetic, happy-sounding audio
# Use higher frequency oscillations and more variation
audio = np.zeros_like(t)

# Add multiple sine waves at different frequencies for a richer sound
freqs = [440, 330, 220]  # A, E, A notes
amplitudes = [0.3, 0.2, 0.15]

for freq, amp in zip(freqs, amplitudes):
    audio += amp * np.sin(2 * np.pi * freq * t)

# Add modulation to create dynamic variation (like a real song)
modulation = 0.5 * (1 + np.sin(2 * np.pi * 0.5 * t))  # Slow LFO
audio = audio * modulation

# Add some noise for realism
noise = 0.03 * np.random.randn(len(t))
audio += noise

# Normalize
audio = audio / np.max(np.abs(audio)) * 0.95

# Save
output_path = Path(__file__).parent / "1878.mp3"
sf.write(output_path, audio, sr)
print(f"✓ Generated synthetic 1878.mp3: {output_path}")
print(f"  Duration: {duration}s | Sample Rate: {sr}Hz")
