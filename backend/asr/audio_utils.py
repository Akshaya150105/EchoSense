
from pydub import AudioSegment
import librosa
import soundfile as sf
import os
import uuid

TARGET_SR = 16000

def preprocess_audio(input_audio_path: str, output_dir="processed_audio") -> str:
    """
    Converts any audio file to:
    - Mono
    - 16kHz
    - WAV format
    Returns path to processed audio
    """

    os.makedirs(output_dir, exist_ok=True)

    # Load audio
    audio = AudioSegment.from_file(input_audio_path)

    # Convert to mono
    audio = audio.set_channels(1)

    # Export temporary wav
    temp_wav = f"{output_dir}/temp_{uuid.uuid4().hex}.wav"
    audio.export(temp_wav, format="wav")

    # Resample to 16kHz using librosa
    y, sr = librosa.load(temp_wav, sr=None)
    y_resampled = librosa.resample(y, orig_sr=sr, target_sr=TARGET_SR)

    # Final output path
    final_wav = f"{output_dir}/clean_{uuid.uuid4().hex}.wav"

    # Save final audio
    sf.write(final_wav, y_resampled, TARGET_SR)

    # Cleanup temp file
    os.remove(temp_wav)

    return final_wav
