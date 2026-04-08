"""
Flask backend for audio genre classification with AWS S3 integration.
"""

import os
from pathlib import Path

import boto3
import joblib
import librosa
import numpy as np
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request
from werkzeug.utils import secure_filename


# Load environment variables
load_dotenv()


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"
UPLOAD_FOLDER = BASE_DIR / "uploads"

ALLOWED_EXTENSIONS = {".wav", ".mp3", ".ogg", ".flac", ".au"}
NUM_MFCC = 13
DURATION_SECONDS = 5
SAMPLE_RATE = 22050

# AWS ENV VARIABLES
AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID")
AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY")
AWS_REGION = os.getenv("AWS_REGION")
AWS_BUCKET_NAME = os.getenv("AWS_BUCKET_NAME")


def create_app() -> Flask:
    app = Flask(__name__)
    app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)
    app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024

    UPLOAD_FOLDER.mkdir(exist_ok=True)

    app.model = load_model(MODEL_PATH)
    app.s3_client = create_s3_client()

    register_routes(app)
    return app


def load_model(model_path: Path):
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    return joblib.load(model_path)


def create_s3_client():
    required = {
        "AWS_ACCESS_KEY_ID": AWS_ACCESS_KEY_ID,
        "AWS_SECRET_ACCESS_KEY": AWS_SECRET_ACCESS_KEY,
        "AWS_REGION": AWS_REGION,
        "AWS_BUCKET_NAME": AWS_BUCKET_NAME,
    }

    missing = [k for k, v in required.items() if not v]
    if missing:
        raise RuntimeError("Missing AWS config: " + ", ".join(missing))

    return boto3.client(
        "s3",
        region_name=AWS_REGION,
        aws_access_key_id=AWS_ACCESS_KEY_ID,
        aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
    )


def allowed_file(filename: str) -> bool:
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def extract_features(file_path: Path) -> np.ndarray:
    signal, sr = librosa.load(
        file_path,
        sr=SAMPLE_RATE,
        duration=DURATION_SECONDS,
        mono=True,
    )
    mfcc = librosa.feature.mfcc(y=signal, sr=sr, n_mfcc=NUM_MFCC)
    return np.mean(mfcc.T, axis=0)


def predict_genre(model, file_path: Path) -> str:
    features = extract_features(file_path)
    prediction = model.predict([features])
    return str(prediction[0])


def upload_file_to_s3(s3_client, file_path: Path, object_name: str) -> str:
    # ✅ FIX: Removed ACL (IMPORTANT)
    s3_client.upload_file(
        str(file_path),
        AWS_BUCKET_NAME,
        object_name
    )

    return f"https://{AWS_BUCKET_NAME}.s3.{AWS_REGION}.amazonaws.com/{object_name}"


def error_response(message: str, status_code: int):
    return jsonify({"error": message}), status_code


def register_routes(app: Flask):

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.post("/upload")
    def upload_audio():

        if app.model is None:
            return error_response("Model not loaded.", 500)

        # Support both 'file' and 'audio'
        if "file" in request.files:
            audio_file = request.files["file"]
        elif "audio" in request.files:
            audio_file = request.files["audio"]
        else:
            return error_response("No audio file provided.", 400)

        if audio_file.filename == "":
            return error_response("No file selected.", 400)

        if not allowed_file(audio_file.filename):
            return error_response("Unsupported file format.", 400)

        safe_filename = secure_filename(audio_file.filename)
        temp_path = UPLOAD_FOLDER / safe_filename

        try:
            # Save locally
            audio_file.save(temp_path)

            # ML prediction
            predicted_label = predict_genre(app.model, temp_path)

            # Upload to S3
            s3_url = upload_file_to_s3(app.s3_client, temp_path, safe_filename)

            return jsonify({
                "genre": predicted_label,
                "url": s3_url
            }), 200

        except Exception as e:
            return error_response(f"Error processing audio: {str(e)}", 500)

        finally:
            if temp_path.exists():
                temp_path.unlink()


app = create_app()


if __name__ == "__main__":
    app.run(debug=True)
