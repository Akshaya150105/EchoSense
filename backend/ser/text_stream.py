import whisper
from transformers import pipeline
"""
This file handles the Speech-to-Text and the initial text-based sentiment analysis."""
class TextSentimentStream:
    def __init__(self):
        # Using Whisper-base for speed; use 'large-v3' for high accuracy
        self.asr_model = whisper.load_model("base")
        # Sentiment analyzer using a pre-trained BERT model
        self.sentiment_task = pipeline("sentiment-analysis", 
                                       model="bhadresh-savani/distilbert-base-uncased-emotion")

    def analyze(self, audio_path):
        # 1. Transcribe audio to text
        transcription = self.asr_model.transcribe(audio_path)["text"]
        
        # 2. Get sentiment (returns label: 'joy', 'anger', etc. and score)
        sentiment_result = self.sentiment_task(transcription)[0]
        
        return {
            "text": transcription,
            "text_label": sentiment_result['label'],
            "text_score": sentiment_result['score']
        }