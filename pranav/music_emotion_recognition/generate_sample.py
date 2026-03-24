"""Generate a simple test audio file for the demo"""
import numpy as np
import soundfile as sf
from pathlib import Path

# Create a simple test audio (sine waves with variation to simulate music)
sr = 22050
duration = 15  # 15 seconds
t = np.linspace(0, duration, int(sr * duration))

# Create a simple melody with varying pitch and intensity
# Start with lower pitch and intensity (sad), then increase (happy)
audio = np.zeros_like(t)

# First 5 seconds: Lower pitch (around 220 Hz - sad)
freq1 = 220
audio[:int(5*sr)] += 0.3 * np.sin(2 * np.pi * freq1 * t[:int(5*sr)])

# Next 5 seconds: Medium pitch (around 330 Hz - neutral)
freq2 = 330
audio[int(5*sr):int(10*sr)] += 0.5 * np.sin(2 * np.pi * freq2 * t[int(5*sr):int(10*sr)])

# Last 5 seconds: Higher pitch (around 440 Hz - happy)
freq3 = 440
audio[int(10*sr):] += 0.7 * np.sin(2 * np.pi * freq3 * t[int(10*sr):])

# Add some variation to make it less monotonous
noise = 0.05 * np.random.randn(len(t))
audio += noise

# Normalize
audio = audio / np.max(np.abs(audio))

# Save
output_path = Path(__file__).parent / "test_sample.wav"
sf.write(output_path, audio, sr)
print(f"✓ Generated test audio: {output_path}")
print(f"  Duration: {duration}s | Sample Rate: {sr}Hz")
