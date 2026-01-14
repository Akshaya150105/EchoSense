import librosa
import numpy as np

class AudioSentimentStream:
    """
    Analyzes "how it was said" by examining physical properties like pitch and energy
    """
    def analyze(self, audio_path):
        y, sr = librosa.load(audio_path)
        
        # Extract Root Mean Square (Energy/Loudness)
        rms = librosa.feature.rms(y=y)
        avg_energy = np.mean(rms)
        
        # Extract Pitch (F0)
        pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
        avg_pitch = np.mean(pitches[pitches > 0]) if np.any(pitches > 0) else 0
        
        # Heuristic Logic (Acoustic mood)
        # High Energy + High Pitch often = High Activation (Excitement/Anger)
        acoustic_score = (avg_energy * 10) + (avg_pitch / 1000)
        
        # IMPORTANT: Convert numpy types to Python native types
        return {
            "energy": float(avg_energy),  # Convert to Python float
            "pitch": float(avg_pitch),    # Convert to Python float
            "acoustic_activation": float(min(acoustic_score, 1.0))  # Convert to Python float
        }