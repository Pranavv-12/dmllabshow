Musical Emotion Recognition and Recommendation
=============================================

Overview
--------
This project analyzes a song's emotional profile from audio and recommends
similar songs from a labeled dataset. The system predicts two continuous
values for each song:
- Arousal (energy level)
- Valence (emotional sentiment)

These values are mapped to four broad emotion labels:
- High arousal, high valence: Excited/Happy
- High arousal, low valence: Angry/Frustrated
- Low arousal, high valence: Content/Calm
- Low arousal, low valence: Sad/Depressed

What the pipeline does
----------------------
1) Load an audio file (mp3/wav/m4a/flac).
2) Split the audio into 10-second segments.
3) Extract features per segment:
	 - MFCCs (timbre/tonal texture)
	 - Spectral contrast (peaks vs valleys in the spectrum)
4) Use a trained model to predict arousal and valence for each segment.
5) Average segment predictions into a song-level emotional profile.
6) (Optional) Find the 10 most similar songs from the dataset by comparing
	 arousal/valence distances.
7) Save a recommendation report in demo_output/.

Key scripts
-----------
demo.py
	- Emotion recognition only.
	- Input: audio file path.
	- Output: printed arousal/valence and emotion label.

demo_with_recommender.py
	- Emotion recognition plus recommendations.
	- Input: audio file path.
	- Output: printed analysis and a saved report in demo_output/.

train_on_wider_dataset.py
	- Trains multiple regressors on combined datasets.
	- Saves models in models/.

Data and folders (high-level)
-----------------------------
DEAM_Annotations/
	- Labeled arousal/valence annotations.

features/
	- Pre-extracted audio features for the dataset.

music_emotion_recognition/models/
	- Trained model files (pkl).

music_emotion_recognition/demo_output/
	- Output files created by demos (audio transformations and reports).

How to run (Windows)
--------------------
Use the virtual environment python:

	C:/Users/PRANAV/Downloads/Musical-Emotion-Recognition-DM-Project/.venv/Scripts/python.exe

Emotion recognition only:

	C:/Users/PRANAV/Downloads/Musical-Emotion-Recognition-DM-Project/.venv/Scripts/python.exe \
		music_emotion_recognition/demo.py "music_emotion_recognition/demo_output/your_song.mp3"

Emotion recognition + recommendations:

	C:/Users/PRANAV/Downloads/Musical-Emotion-Recognition-DM-Project/.venv/Scripts/python.exe \
		music_emotion_recognition/demo_with_recommender.py "music_emotion_recognition/demo_output/your_song.mp3"

What the recommendation report contains
---------------------------------------
The report is saved as:

	music_emotion_recognition/demo_output/recommendations_<song_name>.txt

It includes:
- Song name and duration
- Arousal and valence scores
- Overall emotion label
- Top 10 similar songs with arousal/valence and match percentage

Notes
-----
- If the model file is missing, train it first or place the expected model at:
	music_emotion_recognition/models/random_forest_model.pkl
- Audio is processed in 10-second windows to stabilize the predictions.
