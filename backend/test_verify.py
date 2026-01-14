from sv.speaker_encoder import extract_speaker_embedding
from sv.speaker_verifier import verify_speakers

# Same speaker samples
emb1 = extract_speaker_embedding("C:\\Users\\kalya\\Downloads\\sample-2.mp3")
emb2 = extract_speaker_embedding("C:\\Users\\kalya\\Downloads\\sample-2.mp3")

# Different speaker sample
emb3 = extract_speaker_embedding("C:\\Users\\kalya\\Downloads\\sample-2.mp3")

print("Same speaker test:")
print(verify_speakers(emb1, emb2))

print("\nDifferent speaker test:")
print(verify_speakers(emb1, emb3))
