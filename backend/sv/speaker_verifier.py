import torch
import torch.nn.functional as F

def cosine_similarity(emb1: torch.Tensor, emb2: torch.Tensor) -> float:
    """
    Compute cosine similarity between two speaker embeddings
    """
    # Normalize embeddings
    emb1 = F.normalize(emb1, dim=0)
    emb2 = F.normalize(emb2, dim=0)

    similarity = torch.dot(emb1, emb2).item()
    return round(similarity, 4)


def verify_speakers(emb1: torch.Tensor, emb2: torch.Tensor, threshold: float = 0.75):
    """
    Verify if two embeddings belong to the same speaker
    """
    score = cosine_similarity(emb1, emb2)
    same_speaker = score >= threshold

    return {
        "same_speaker": same_speaker,
        "similarity_score": score,
        "threshold": threshold
    }
