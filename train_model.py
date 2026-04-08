"""
Training script for the GTZAN audio classification model.

This script:
- Reads audio files from dataset/genres
- Uses each subfolder name as the genre label
- Extracts 13 MFCC coefficients from the first 5 seconds of each track
- Trains a RandomForestClassifier
- Saves the trained model to model.pkl
"""

from pathlib import Path

import joblib
import librosa
import numpy as np
from sklearn.ensemble import RandomForestClassifier


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"
DATASET_DIR = BASE_DIR / "dataset" / "genres"
AUDIO_EXTENSIONS = {".wav", ".au", ".mp3", ".ogg", ".flac"}
NUM_MFCC = 13
DURATION_SECONDS = 5
SAMPLE_RATE = 22050


def extract_features(file_path: Path) -> np.ndarray:
    """Extract mean MFCC features from the first 5 seconds of an audio file."""
    signal, sample_rate = librosa.load(
        file_path,
        sr=SAMPLE_RATE,
        duration=DURATION_SECONDS,
        mono=True,
    )
    mfcc = librosa.feature.mfcc(y=signal, sr=sample_rate, n_mfcc=NUM_MFCC)
    return np.mean(mfcc.T, axis=0)


def load_training_data() -> tuple[np.ndarray, np.ndarray]:
    """Load GTZAN files, extract features, and collect labels."""
    if not DATASET_DIR.exists():
        raise FileNotFoundError(f"Dataset directory not found: {DATASET_DIR}")

    x = []
    y = []

    genre_dirs = sorted(path for path in DATASET_DIR.iterdir() if path.is_dir())
    print(f"Found {len(genre_dirs)} genre folders in: {DATASET_DIR}")

    for genre_dir in genre_dirs:
        genre_label = genre_dir.name
        audio_files = sorted(
            file_path
            for file_path in genre_dir.iterdir()
            if file_path.is_file() and file_path.suffix.lower() in AUDIO_EXTENSIONS
        )

        print(f"Processing genre: {genre_label} ({len(audio_files)} files)")

        for index, file_path in enumerate(audio_files, start=1):
            print(f"[{genre_label}] Processing file {index}/{len(audio_files)}: {file_path.name}")
            try:
                features = extract_features(file_path)
                x.append(features)
                y.append(genre_label)
            except Exception as exc:
                print(f"Skipping {file_path.name}: {exc}")

    if not x or not y:
        raise ValueError("No valid audio files were processed. Model training cannot continue.")

    return np.array(x), np.array(y)


def train_model() -> None:
    """Train the classifier and save it to disk."""
    x_train, y_train = load_training_data()

    print(f"Training model with {len(x_train)} samples...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(x_train, y_train)

    joblib.dump(model, MODEL_PATH)
    print(f"Model saved to: {MODEL_PATH}")
    print("Model trained successfully")


if __name__ == "__main__":
    train_model()
