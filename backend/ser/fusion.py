"""
This is where the two modalities merge to give a final verdict.
"""
def fuse_sentiments(text_data, audio_data):
    # Weighting: 70% Text (What), 30% Audio (How)
    # This addresses cases like sarcasm where words are positive but tone is negative
    text_weight = 0.7
    audio_weight = 0.3
    
    # Simplified fusion: adjusting text confidence by acoustic energy
    final_confidence = (text_data['text_score'] * text_weight) + \
                       (audio_data['acoustic_activation'] * audio_weight)
    
    return {
        "final_sentiment": text_data['text_label'],
        "confidence": round(final_confidence, 4),
        "transcript": text_data['text']
    }