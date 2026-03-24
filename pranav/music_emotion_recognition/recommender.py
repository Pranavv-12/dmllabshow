"""
Music Recommender System
Recommends similar songs based on emotion (arousal & valence)
"""

import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from pathlib import Path

class MusicRecommender:
    def __init__(self, data_path=None):
        """
        Initialize recommender with emotional data.
        
        Args:
            data_path: Path to CSV with arousal/valence data
        """
        if data_path is None:
            data_path = Path(__file__).parent / "data/processed_data/combined_dynamic_audio.csv"
        
        # Load data
        self.df = pd.read_csv(data_path)
        
        # Group by track to get average emotion per song
        self.songs = self.df.groupby('track_id').agg({
            'arousal': 'mean',
            'valence': 'mean',
            'filename': 'first'
        }).reset_index()
        
        print(f"✓ Loaded {len(self.songs)} unique songs from database")
    
    def get_emotion_label(self, arousal, valence):
        """Convert arousal/valence to emotion label"""
        emotions = {
            (True, True): "Excited/Happy",
            (True, False): "Angry/Intense",
            (False, True): "Peaceful/Content",
            (False, False): "Sad/Melancholic"
        }
        high_arousal = arousal > 0
        high_valence = valence > 0
        return emotions[(high_arousal, high_valence)]
    
    def recommend(self, query_arousal, query_valence, n=5):
        """
        Find songs with similar emotions by emotion category.
        
        Args:
            query_arousal: Arousal value of input song
            query_valence: Valence value of input song
            n: Number of recommendations to return
        
        Returns:
            DataFrame with recommended songs in same emotion category
        """
        # Get query emotion category
        query_high_arousal = query_arousal > 0.5
        query_high_valence = query_valence > 0.5
        
        # Filter songs with SAME emotion category
        mask = (
            ((self.songs['arousal'] > 0.5) == query_high_arousal) &
            ((self.songs['valence'] > 0.5) == query_high_valence)
        )
        
        similar_songs = self.songs[mask].copy()
        
        # Calculate Euclidean distance for songs in same category
        if len(similar_songs) > 0:
            distances = np.sqrt(
                (similar_songs['arousal'].values - query_arousal)**2 +
                (similar_songs['valence'].values - query_valence)**2
            )
            similar_songs['distance'] = distances
            similar_songs['similarity'] = 1 / (1 + distances)  # Convert distance to similarity
            
            # Sort by similarity
            recommendations = similar_songs.sort_values('similarity', ascending=False).head(n)
        else:
            # Fallback: if no songs in exact category, find closest ones
            distances = np.sqrt(
                (self.songs['arousal'].values - query_arousal)**2 +
                (self.songs['valence'].values - query_valence)**2
            )
            self.songs['distance'] = distances
            self.songs['similarity'] = 1 / (1 + distances)
            recommendations = self.songs.sort_values('similarity', ascending=False).head(n)
        
        # Add emotion labels
        recommendations['emotion'] = recommendations.apply(
            lambda row: self.get_emotion_label(row['arousal'], row['valence']), 
            axis=1
        )
        
        return recommendations.reset_index(drop=True)
    
    def find_by_emotion(self, emotion_label, n=5):
        """Find songs by emotion category"""
        emotion_map = {
            'happy': (True, True),
            'excited': (True, True),
            'angry': (True, False),
            'intense': (True, False),
            'peaceful': (False, True),
            'calm': (False, True),
            'content': (False, True),
            'sad': (False, False),
            'melancholic': (False, False),
            'depressed': (False, False)
        }
        
        emotion_label = emotion_label.lower()
        if emotion_label not in emotion_map:
            return pd.DataFrame()
        
        high_arousal, high_valence = emotion_map[emotion_label]
        
        # Filter songs by emotion category
        filtered = self.songs[
            ((self.songs['arousal'] > 0) == high_arousal) &
            ((self.songs['valence'] > 0) == high_valence)
        ]
        
        return filtered.head(n)


def demo_recommender():
    """Demo the recommender system"""
    print("\n" + "="*60)
    print("🎵 MUSIC RECOMMENDER SYSTEM DEMO")
    print("="*60 + "\n")
    
    # Initialize
    recommender = MusicRecommender()
    
    # Example: Find songs similar to "sad, low-energy"
    print("Example 1: Finding songs similar to 'Sad, Low-Energy'")
    print("-" * 60)
    query_arousal, query_valence = 0.1, -0.2
    emotion = recommender.get_emotion_label(query_arousal, query_valence)
    print(f"Query Emotion: {emotion}")
    print(f"Arousal: {query_arousal:.3f}, Valence: {query_valence:.3f}\n")
    
    recommendations = recommender.recommend(query_arousal, query_valence, n=5)
    print("Top 5 Similar Songs:")
    for idx, row in recommendations.iterrows():
        print(f"  {idx+1}. {row['filename']} (Arousal: {row['arousal']:.3f}, "
              f"Valence: {row['valence']:.3f}) - {row['emotion']} - Similarity: {row['similarity']:.2%}")
    
    # Example 2: Find happy songs
    print(f"\n\nExample 2: Finding 'Happy/Excited' Songs")
    print("-" * 60)
    happy_songs = recommender.find_by_emotion('happy', n=5)
    print(f"Found {len(happy_songs)} happy songs:\n")
    for idx, row in happy_songs.iterrows():
        print(f"  {row['filename']} (Arousal: {row['arousal']:.3f}, Valence: {row['valence']:.3f})")


if __name__ == "__main__":
    demo_recommender()
