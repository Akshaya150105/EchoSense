from sv.speaker_encoder import extract_speaker_embedding

emb = extract_speaker_embedding("C:\\Users\\kalya\\Downloads\\sample-2.mp3")

print("Embedding shape:", emb.shape)
print("First 5 values:", emb[:5])
