import whisper
import torch
import os
import librosa

MODEL_SIZE = "base" 

device = "cuda" if torch.cuda.is_available() else "cpu"
model = whisper.load_model(MODEL_SIZE, device=device)


def transcribe_audio_whisper(audio_path: str) -> dict:
    """
    Run Whisper ASR on processed audio
    """

    result = model.transcribe(audio_path, fp16=False)

    # Get duration
    y, sr = librosa.load(audio_path, sr=None)
    duration = round(len(y) / sr, 2)

    segments = [
        {
            "start": round(seg["start"], 2),
            "end": round(seg["end"], 2),
            "text": seg["text"]
        }
        for seg in result.get("segments", [])
    ]

    return {
        "text": result["text"],
        "language": result.get("language", "unknown"),
        "segments": segments,
        "duration": duration
    }
