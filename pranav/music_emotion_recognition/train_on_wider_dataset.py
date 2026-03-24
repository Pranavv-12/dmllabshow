"""
Train models on a wider combined dataset
Loads and combines all available emotion annotation datasets
"""

import pandas as pd
import numpy as np
import os
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import joblib

PROJECT_ROOT = Path(__file__).parent

def load_and_combine_datasets():
    """Load and combine all available datasets"""
    all_data = []
    
    # Load current DEAM data (already processed)
    current_path = PROJECT_ROOT / "data/processed_data/combined_dynamic_audio.csv"
    if current_path.exists():
        df_current = pd.read_csv(current_path)
        all_data.append(df_current)
        print(f"✅ Loaded current processed data: {len(df_current)} rows")
    
    # Look for other annotation files
    annotation_paths = [
        PROJECT_ROOT / "DEAM_Annotations/annotations.csv",
        PROJECT_ROOT.parent / "DEAM_Annotations/annotations.csv",
    ]
    
    for path in annotation_paths:
        if path.exists():
            try:
                df = pd.read_csv(path)
                # Check if it has arousal/valence columns
                if 'arousal' in df.columns or 'valence' in df.columns:
                    all_data.append(df)
                    print(f"✅ Loaded DEAM annotations: {len(df)} songs")
                    break
            except Exception as e:
                print(f"⚠️ Could not load {path}: {e}")
    
    # Combine all datasets
    if all_data:
        combined_df = pd.concat(all_data, ignore_index=True)
        print(f"\n📊 Total combined dataset: {len(combined_df)} rows")
        print(f"📋 Columns: {combined_df.columns.tolist()}")
        return combined_df
    else:
        print("❌ No datasets found!")
        return None

def train_on_wider_dataset():
    """Train models on combined wider dataset"""
    
    print("\n" + "="*70)
    print("🎵 TRAINING MODELS ON WIDER DATASET")
    print("="*70 + "\n")
    
    # Load combined data
    df = load_and_combine_datasets()
    if df is None:
        return
    
    # Prepare features and labels
    # Get numeric columns for features (exclude target and ID columns)
    skip_cols = {'arousal', 'valence', 'song_id', 'track_id', 'filename', 'time_ms'}
    feature_cols = [col for col in df.columns 
                    if col not in skip_cols and df[col].dtype in ['float64', 'int64']]
    
    if not feature_cols:
        print("❌ No feature columns found!")
        return
    
    print(f"🎯 Using {len(feature_cols)} features")
    
    # Prepare data
    X = df[feature_cols].fillna(0).astype(np.float32)
    
    # Handle arousal and valence separately
    y = df[['arousal', 'valence']].fillna(0).astype(np.float32)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print(f"\n📦 Training set: {len(X_train)} samples")
    print(f"📦 Test set: {len(X_test)} samples\n")
    
    # Train models
    models = {
        'MLP Regressor': MLPRegressor(hidden_layer_sizes=(100, 50, 25), 
                                      activation='relu', solver='adam',
                                      max_iter=500, random_state=42),
        'Linear Regression': LinearRegression(),
        'Decision Tree': DecisionTreeRegressor(random_state=42),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42)
    }
    
    results = {}
    
    print("="*70)
    print("🤖 TRAINING MODELS")
    print("="*70 + "\n")
    
    for model_name, model in models.items():
        print(f"📍 Training {model_name}...")
        
        # Train on combined arousal+valence
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        results[model_name] = {
            'MSE': mse,
            'R2': r2
        }
        
        print(f"  ✅ Test MSE: {mse:.4f}")
        print(f"  ✅ Test R² Score: {r2:.4f} ({r2*100:.2f}%)\n")
        
        # Save model
        model_dir = PROJECT_ROOT / "models"
        model_dir.mkdir(exist_ok=True)
        model_path = model_dir / f"{model_name.replace(' ', '_')}_wider.pkl"
        joblib.dump(model, model_path)
        print(f"  💾 Saved to: {model_path}\n")
    
    # Display results summary
    print("\n" + "="*70)
    print("📊 RESULTS SUMMARY (WIDER DATASET TRAINING)")
    print("="*70 + "\n")
    
    results_df = pd.DataFrame(results).T
    print(results_df.to_string())
    
    # Find best model
    best_model = results_df['R2'].idxmax()
    best_r2 = results_df['R2'].max()
    best_mse = results_df.loc[best_model, 'MSE']
    
    print(f"\n{'='*70}")
    print(f"🏆 BEST MODEL: {best_model}")
    print(f"🎯 R² Score: {best_r2:.4f} ({best_r2*100:.2f}%)")
    print(f"📉 MSE: {best_mse:.4f}")
    print(f"{'='*70}\n")
    
    # Comparison note
    print("📈 NOTE: Compare these results with original training results!")
    print("   Original models trained on processed DEAM data only.")
    print("   These models trained on wider/combined dataset.")
    print("   Better metrics indicate improved generalization.\n")

if __name__ == "__main__":
    train_on_wider_dataset()
