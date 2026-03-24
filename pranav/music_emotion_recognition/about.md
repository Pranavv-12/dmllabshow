# Musical Emotion Recognition Project - Complete Technical Explanation

## 1. What this project does

This project takes a song as input and performs four core tasks:

1. Predicts **arousal** (energy) and **valence** (positivity) from audio.
2. Converts those continuous values to a human-readable emotion class.
3. Creates two transformed versions of the song:
   - **Emotion amplified** (same direction, stronger)
   - **Emotion inverted** (opposite direction)
4. Produces analysis artifacts (CSV, TXT, plots) for explainability and presentation.

The runtime demo is in `demo.py`.

## 2. Dataset and data files used

### 2.1 Primary emotional dataset source

The project uses **DEAM** (Database for Emotion Analysis in Music) style annotations:

- Dynamic rater-level annotations (arousal/valence over time)
- Track-level metadata/annotations

You have these folders in the workspace:

- `DEAM_Annotations/`
- `DEAM_audio/`
- `features/` (external precomputed feature files)

### 2.2 Processed data used by training/inference scripts

Inside `music_emotion_recognition/data/processed_data/`:

- `audio_features.csv`:
  Track-level acoustic features.
- `dynamic_arousal_valence.csv`:
  Time-wise merged arousal+valence labels.
- `dynamic_arousal_valence_features.csv`:
  Dynamic labels merged with acoustic features.
- `combined_dynamic_audio.csv`:
  Main combined table used by model training and recommender.

### 2.3 Model files

Inside `music_emotion_recognition/models/`:

- `random_forest_model.pkl` (main model used by demo)
- Other trained regressors (linear, tree, MLP variants)

## 3. End-to-end inference pipeline (demo.py)

Given an input audio file:

1. Load audio at sample rate $sr = 22050$ Hz.
2. Split audio into fixed windows of length $L = 10$ seconds.
3. For each segment, extract a 20-dimensional feature vector.
4. Predict $(a_i, v_i)$ = (arousal, valence) for segment $i$.
5. Aggregate segment predictions to song-level values.
6. Build transformed outputs (amplified and inverted), then auto-calibrate strength.
7. Save WAV outputs + analysis CSV/TXT/plots.

## 4. Feature extraction math

For each segment signal $y(t)$:

### 4.1 MFCC features

Compute MFCC matrix:

$$
M \in \mathbb{R}^{13 \times T_f}
$$

where $T_f$ is number of analysis frames.

Time-average each coefficient:

$$
\mu_k = \frac{1}{T_f} \sum_{t=1}^{T_f} M_{k,t}, \quad k=1,\dots,13
$$

### 4.2 Spectral contrast features

Compute spectral contrast matrix:

$$
C \in \mathbb{R}^{7 \times T_f}
$$

Time-average each band:

$$
\gamma_b = \frac{1}{T_f} \sum_{t=1}^{T_f} C_{b,t}, \quad b=1,\dots,7
$$

### 4.3 Final feature vector

Concatenate both parts:

$$
\mathbf{x} = [\mu_1,\dots,\mu_{13},\gamma_1,\dots,\gamma_7] \in \mathbb{R}^{20}
$$

## 5. Emotion prediction and labeling

The trained multi-output regressor predicts:

$$
(\hat{a}_i, \hat{v}_i) = f(\mathbf{x}_i)
$$

Predictions are clipped to DEAM-like bounds:

$$
\hat{a}_i, \hat{v}_i \in [-1,1]
$$

### 5.1 Segment-to-song aggregation

If there are $N$ segments:

$$
\bar{a} = \frac{1}{N}\sum_{i=1}^{N}\hat{a}_i, \qquad
\bar{v} = \frac{1}{N}\sum_{i=1}^{N}\hat{v}_i
$$

### 5.2 Quadrant emotion mapping

Using zero as split point:

- $(\bar{a}>0, \bar{v}>0)$ -> Excited/Happy
- $(\bar{a}>0, \bar{v}\le 0)$ -> Angry/Frustrated
- $(\bar{a}\le 0, \bar{v}>0)$ -> Content/Calm
- $(\bar{a}\le 0, \bar{v}\le 0)$ -> Sad/Depressed

## 6. Audio transformation equations

The project uses pitch shift + time stretch.

### 6.1 Base mapping (same-direction emotional transform)

From arousal $a$ and valence $v$:

$$
\Delta p = 3v
$$

$$
r = 1 + 0.2a
$$

with tempo clip:

$$
r \leftarrow \mathrm{clip}(r, 0.8, 1.2)
$$

where:
- $\Delta p$ is pitch shift in semitones.
- $r$ is time-stretch rate.

### 6.2 Strength scaling

For strength factor $s$:

$$
\Delta p_s = s\,\Delta p
$$

$$
r_s = 1 + s(r-1)
$$

with safe range:

$$
r_s \leftarrow \mathrm{clip}(r_s, 0.6, 1.4)
$$

### 6.3 Amplified output strategy

Amplification is done **segment-wise** to preserve local emotional contour:

- For each segment $i$, compute $(\Delta p_i, r_i)$ from $(\hat{a}_i,\hat{v}_i)$
- Apply strength scaling
- Transform each segment and concatenate

### 6.4 Inverted output strategy

Inversion targets the **overall opposite** of the song:

$$
a^* = -\bar{a}, \qquad v^* = -\bar{v}
$$

Then one global transform is applied across segments using $(a^*, v^*)$, followed by tonal coloring.

### 6.5 Tonal coloring (for stronger inversion)

If target valence is negative, low-pass filtering darkens timbre.
If target valence is positive, high-pass + preemphasis brightens timbre.

Output is normalized:

$$
y \leftarrow 0.98\,\frac{y}{\max |y|}
$$

## 7. Closed-loop calibration (important)

The script does not just apply one fixed strength. It tries multiple strengths and keeps the best one according to model-predicted emotion on transformed audio.

### 7.1 Candidate evaluation

For each strength $s$:

1. Generate transformed track $y_s$.
2. Re-predict average emotion $(a_s, v_s)$.
3. Compute projection on original direction:

$$
P_s = a_s\bar{a} + v_s\bar{v}
$$

### 7.2 Objective for amplification

Maximize same-direction strength:

$$
\text{score}_{\text{amp}}(s) = P_s
$$

### 7.3 Objective for inversion

Maximize opposite direction and reward sign flips:

$$
\text{score}_{\text{inv}}(s) = -P_s + B_s
$$

where $B_s$ gives bonuses when arousal and/or valence sign flips occur.

This is why inversion now reliably moves to the opposite quadrant in many cases.

## 8. Recommender math (recommender.py)

For each database song $j$ with mean emotion $(a_j,v_j)$ and query $(a_q,v_q)$:

Euclidean distance:

$$
d_j = \sqrt{(a_j-a_q)^2 + (v_j-v_q)^2}
$$

Similarity score:

$$
\mathrm{sim}_j = \frac{1}{1 + d_j}
$$

Songs are ranked by descending similarity.

## 9. Training process summary

Training scripts (`src/model_training.py`, `train_on_wider_dataset.py`) do:

1. Select numeric features (excluding identifiers/targets).
2. Targets are `[arousal, valence]`.
3. Train/test split (typically 80/20).
4. Train multiple regressors:
   - Linear Regression
   - Decision Tree Regressor
   - Random Forest Regressor
   - MLP Regressor
5. Evaluate with:

Mean Squared Error:

$$
\mathrm{MSE} = \frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2
$$

Coefficient of determination:

$$
R^2 = 1 - \frac{\sum_i (y_i-\hat{y}_i)^2}{\sum_i (y_i-\bar{y})^2}
$$

The selected model is stored as `.pkl` and used at inference time.

## 10. Files generated by demo

For input `song.mp3`, demo writes:

- `01_original.wav`
- `02_emotion_amplified.wav`
- `03_emotion_inverted.wav`
- `emotion_segment_analysis_<song>.csv`
- `emotion_calculations_<song>.txt`
- `emotion_timeseries_<song>.png`
- `arousal_valence_scatter_<song>.png`

## 11. Why outputs can still vary perceptually

Even with correct inversion:

- Pitch + tempo alone do not fully control perceived emotion.
- Harmony, rhythm, lyrics, instrumentation, and production style still matter.
- The calibration loop optimizes against the project model, not human ratings directly.

So model-level inversion can be correct while human perception may still feel mixed.

## 12. Quick run commands (Windows)

From repository root:

```powershell
c:/Users/PRANAV/Downloads/Musical-Emotion-Recognition-DM-Project/.venv/Scripts/python.exe music_emotion_recognition/demo.py "music_emotion_recognition/demo_output/your_song.mp3"
```

Optional recommender demo:

```powershell
c:/Users/PRANAV/Downloads/Musical-Emotion-Recognition-DM-Project/.venv/Scripts/python.exe music_emotion_recognition/recommender.py
```

---

If you present this to a professor, use:

1. Segment CSV for raw predictions.
2. Calculation TXT for exact averaging math.
3. Time-series/scatter plots for visualization.
4. Original vs amplified vs inverted predicted emotion summary for objective proof.
