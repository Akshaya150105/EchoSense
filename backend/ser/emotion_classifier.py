from transformers import pipeline
import torch

device = 0 if torch.cuda.is_available() else -1

# Load emotion recognition pipeline
emotion_classifier = pipeline(
    task="audio-classification",
    model="superb/wav2vec2-base-superb-er",
    device=device
)

def detect_emotion(audio_path: str):
    """
    Detect emotion from speech audio using Hugging Face pipeline.
    """

    results = emotion_classifier(audio_path)

    # results: list of dicts [{label: str, score: float}, ...]
    emotion_scores = {
        r["label"].lower(): round(r["score"], 4)
        for r in results
    }

    predicted_emotion = max(emotion_scores, key=emotion_scores.get)

    return {
        "emotion": predicted_emotion,
        "scores": emotion_scores
    }
