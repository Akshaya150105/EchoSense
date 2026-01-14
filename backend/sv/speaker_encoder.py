import torch
from speechbrain.pretrained import EncoderClassifier
import torchaudio
import os

# Load model once (IMPORTANT for performance)
device = "cuda" if torch.cuda.is_available() else "cpu"

speaker_model = EncoderClassifier.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    run_opts={"device": device}
)

def extract_speaker_embedding(audio_path: str):
    """
    Extract speaker embedding from an audio file.
    Returns a 1D torch tensor.
    """

    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    # Load audio
    signal, sr = torchaudio.load(audio_path)

    # Convert to mono if needed
    if signal.shape[0] > 1:
        signal = torch.mean(signal, dim=0, keepdim=True)

    # Ensure correct shape
    signal = signal.to(device)

    # Extract embedding
    with torch.no_grad():
        embedding = speaker_model.encode_batch(signal)

    # Remove batch dimension
    embedding = embedding.squeeze().cpu()

    return embedding
