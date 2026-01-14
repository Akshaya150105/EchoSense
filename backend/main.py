from fastapi import FastAPI, File, Request, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from datetime import datetime
import uvicorn
import os
import uuid
import shutil
from typing import Optional

from redis_manager import redis_manager, generate_audio_hash

from asr.audio_utils import preprocess_audio
from asr.whisper_model import transcribe_audio_whisper
from sv.speaker_encoder import extract_speaker_embedding
from sv.speaker_verifier import verify_speakers
from ser.emotion_classifier import detect_emotion
from ser.audio_stream import AudioSentimentStream
from ser.text_stream import TextSentimentStream
from ser.fusion import fuse_sentiments

app = FastAPI(title="Speech Intelligence API", version="2.0.0")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Initialize emotion streams
audio_stream = AudioSentimentStream()
text_stream = TextSentimentStream()

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def get_client_ip(request: Request) -> str:
    """Get client IP address for rate limiting"""
    return request.client.host if request.client else "unknown"

# ============================================================================
# ROOT & HEALTH
# ============================================================================

@app.get("/")
async def root():
    cache_info = redis_manager.get_cache_info()
    
    return {
        "message": "Speech Intelligence Platform",
        "version": "2.0.0",
        "redis_connected": cache_info.get("connected", False),
        "cache_keys": cache_info.get("total_keys", 0),
        "modules": {
            "ASR": "Automatic Speech Recognition",
            "Speaker Verification": "Speaker Identification",
            "SER": "Speech Emotion Recognition"
        },
        "endpoints": {
            "transcribe": "/api/transcribe",
            "verify_speaker": "/api/verify-speaker",
            "emotion_simple": "/api/detect-emotion",
            "emotion_multimodal": "/api/detect-emotion-advanced",
            "emotion_audio": "/api/detect-emotion-audio",
            "emotion_text": "/api/detect-emotion-text"
        }
    }

@app.get("/health")
async def health():
    stats = redis_manager.get_all_stats()
    cache_info = redis_manager.get_cache_info()
    
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "redis": cache_info,
        "statistics": stats
    }

# ============================================================================
# ASR ENDPOINT WITH CACHING
# ============================================================================

@app.post("/api/transcribe")
async def transcribe(audio: UploadFile = File(...), request: Request = None):
    """Speech-to-Text with Redis caching"""
    
    # Rate limiting
    client_ip = get_client_ip(request)
    allowed, remaining = redis_manager.check_rate_limit(client_ip, max_requests=20, window=60)
    
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded. Please try again in a minute."
        )
    
    if not audio.filename:
        raise HTTPException(status_code=400, detail="No audio file provided")

    file_ext = audio.filename.split(".")[-1].lower()
    if file_ext not in ["wav", "mp3", "m4a", "flac"]:
        raise HTTPException(status_code=400, detail="Unsupported audio format")

    raw_audio_path = None
    clean_audio_path = None

    try:
        # Read audio bytes for hashing
        audio_bytes = await audio.read()
        audio_hash = generate_audio_hash(audio_bytes)
        
        # Check cache
        cached_result = redis_manager.get_cached_transcription(audio_hash)
        
        if cached_result:
            redis_manager.increment_counter("transcriptions_cached", client_ip)
            redis_manager.increment_counter("transcriptions_cached", "total")
            
            return {
                "success": True,
                "cached": True,
                "filename": audio.filename,
                "rate_limit_remaining": remaining,
                **cached_result
            }
        
        # Not cached, process it
        raw_audio_path = os.path.join(UPLOAD_DIR, f"raw_{uuid.uuid4().hex}.{file_ext}")
        
        with open(raw_audio_path, "wb") as buffer:
            buffer.write(audio_bytes)

        clean_audio_path = preprocess_audio(raw_audio_path)
        result = transcribe_audio_whisper(clean_audio_path)
        
        # Cache the result (2 hours)
        redis_manager.cache_transcription(audio_hash, result, ttl=7200)
        
        # Update statistics
        redis_manager.increment_counter("transcriptions", client_ip)
        redis_manager.increment_counter("transcriptions", "total")

        return {
            "success": True,
            "cached": False,
            "filename": audio.filename,
            "rate_limit_remaining": remaining,
            "language": result["language"],
            "duration": result["duration"],
            "text": result["text"],
            "segments": result["segments"],
            "timestamp": datetime.now().isoformat()
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        for path in [raw_audio_path, clean_audio_path]:
            if path and os.path.exists(path):
                os.remove(path)

# ============================================================================
# SPEAKER VERIFICATION WITH CACHING
# ============================================================================

@app.post("/api/verify-speaker")
async def verify_speaker(
    audio_1: UploadFile = File(...),
    audio_2: UploadFile = File(...),
    threshold: float = 0.75,
    request: Request = None
):
    """Speaker verification with caching"""
    
    # Rate limiting
    client_ip = get_client_ip(request)
    allowed, remaining = redis_manager.check_rate_limit(client_ip, max_requests=20, window=60)
    
    if not allowed:
        raise HTTPException(status_code=429, detail="Rate limit exceeded")
    
    raw1 = raw2 = clean1 = clean2 = None
    
    try:
        # Read audio bytes for hashing
        audio1_bytes = await audio_1.read()
        audio2_bytes = await audio_2.read()
        
        hash1 = generate_audio_hash(audio1_bytes)
        hash2 = generate_audio_hash(audio2_bytes)
        
        # Check cache
        cached_result = redis_manager.get_cached_speaker_verification(hash1, hash2)
        
        if cached_result:
            redis_manager.increment_counter("verifications_cached", client_ip)
            redis_manager.increment_counter("verifications_cached", "total")
            
            return {
                "success": True,
                "cached": True,
                "rate_limit_remaining": remaining,
                **cached_result
            }
        
        # Not cached, process it
        raw1 = f"uploads/raw_{uuid.uuid4().hex}_1.{audio_1.filename.split('.')[-1]}"
        raw2 = f"uploads/raw_{uuid.uuid4().hex}_2.{audio_2.filename.split('.')[-1]}"

        with open(raw1, "wb") as f:
            f.write(audio1_bytes)
        with open(raw2, "wb") as f:
            f.write(audio2_bytes)

        clean1 = preprocess_audio(raw1)
        clean2 = preprocess_audio(raw2)

        emb1 = extract_speaker_embedding(clean1)
        emb2 = extract_speaker_embedding(clean2)

        result = verify_speakers(emb1, emb2, threshold)
        
        # Cache the result
        redis_manager.cache_speaker_verification(hash1, hash2, result, ttl=3600)
        
        # Update statistics
        redis_manager.increment_counter("verifications", client_ip)
        redis_manager.increment_counter("verifications", "total")

        return {
            "success": True,
            "cached": False,
            "rate_limit_remaining": remaining,
            **result
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        for path in [raw1, raw2, clean1, clean2]:
            if path and os.path.exists(path):
                os.remove(path)

# ============================================================================
# EMOTION DETECTION - SIMPLE (WITH CACHING)
# ============================================================================

@app.post("/api/detect-emotion")
async def detect_emotion_api(audio: UploadFile = File(...), request: Request = None):
    """Simple emotion detection with caching"""
    
    # Rate limiting
    client_ip = get_client_ip(request)
    allowed, remaining = redis_manager.check_rate_limit(client_ip, max_requests=20, window=60)
    
    if not allowed:
        raise HTTPException(status_code=429, detail="Rate limit exceeded")
    
    if not audio.filename:
        raise HTTPException(status_code=400, detail="No audio file provided")

    raw_path = clean_path = None

    try:
        # Read audio bytes for hashing
        audio_bytes = await audio.read()
        audio_hash = generate_audio_hash(audio_bytes)
        
        # Check cache
        cached_result = redis_manager.get_cached_emotion(audio_hash, method="simple")
        
        if cached_result:
            redis_manager.increment_counter("emotions_cached", client_ip)
            redis_manager.increment_counter("emotions_cached", "total")
            
            return {
                "success": True,
                "cached": True,
                "method": "simple",
                "rate_limit_remaining": remaining,
                **cached_result
            }
        
        # Not cached, process it
        ext = audio.filename.split(".")[-1]
        raw_path = f"uploads/raw_{uuid.uuid4().hex}.{ext}"

        with open(raw_path, "wb") as f:
            f.write(audio_bytes)

        clean_path = preprocess_audio(raw_path)
        result = detect_emotion(clean_path)
        
        # Cache the result
        redis_manager.cache_emotion(audio_hash, result, method="simple", ttl=3600)
        
        # Update statistics
        redis_manager.increment_counter("emotions", client_ip)
        redis_manager.increment_counter("emotions", "total")

        return {
            "success": True,
            "cached": False,
            "method": "simple",
            "rate_limit_remaining": remaining,
            "emotion": result["emotion"],
            "scores": result["scores"],
            "timestamp": datetime.now().isoformat()
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        if raw_path and os.path.exists(raw_path):
            os.remove(raw_path)
        if clean_path and os.path.exists(clean_path):
            os.remove(clean_path)

# ============================================================================
# EMOTION DETECTION - AUDIO STREAM
# ============================================================================

@app.post("/api/detect-emotion-audio")
async def detect_emotion_audio_stream(audio: UploadFile = File(...), request: Request = None):
    """Emotion detection based on acoustic features"""
    
    client_ip = get_client_ip(request)
    allowed, remaining = redis_manager.check_rate_limit(client_ip, max_requests=20, window=60)
    
    if not allowed:
        raise HTTPException(status_code=429, detail="Rate limit exceeded")
    
    if not audio.filename:
        raise HTTPException(status_code=400, detail="No audio file provided")

    raw_path = clean_path = None

    try:
        audio_bytes = await audio.read()
        audio_hash = generate_audio_hash(audio_bytes)
        
        # Check cache
        cached_result = redis_manager.get_cached_emotion(audio_hash, method="audio")
        
        if cached_result:
            return {
                "success": True,
                "cached": True,
                "method": "audio_acoustic",
                "rate_limit_remaining": remaining,
                **cached_result
            }
        
        ext = audio.filename.split(".")[-1]
        raw_path = f"uploads/raw_{uuid.uuid4().hex}.{ext}"

        with open(raw_path, "wb") as f:
            f.write(audio_bytes)

        clean_path = preprocess_audio(raw_path)
        result = audio_stream.analyze(clean_path)
        
        # Cache the result
        redis_manager.cache_emotion(audio_hash, result, method="audio", ttl=3600)
        
        redis_manager.increment_counter("emotions_audio", "total")

        return {
            "success": True,
            "cached": False,
            "method": "audio_acoustic",
            "rate_limit_remaining": remaining,
            **result,
            "timestamp": datetime.now().isoformat()
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        if raw_path and os.path.exists(raw_path):
            os.remove(raw_path)
        if clean_path and os.path.exists(clean_path):
            os.remove(clean_path)

# ============================================================================
# EMOTION DETECTION - TEXT STREAM
# ============================================================================

@app.post("/api/detect-emotion-text")
async def detect_emotion_text_stream(audio: UploadFile = File(...), request: Request = None):
    """Emotion detection from transcribed text"""
    
    client_ip = get_client_ip(request)
    allowed, remaining = redis_manager.check_rate_limit(client_ip, max_requests=20, window=60)
    
    if not allowed:
        raise HTTPException(status_code=429, detail="Rate limit exceeded")
    
    if not audio.filename:
        raise HTTPException(status_code=400, detail="No audio file provided")

    raw_path = clean_path = None

    try:
        audio_bytes = await audio.read()
        audio_hash = generate_audio_hash(audio_bytes)
        
        # Check cache
        cached_result = redis_manager.get_cached_emotion(audio_hash, method="text")
        
        if cached_result:
            return {
                "success": True,
                "cached": True,
                "method": "text_sentiment",
                "rate_limit_remaining": remaining,
                **cached_result
            }
        
        ext = audio.filename.split(".")[-1]
        raw_path = f"uploads/raw_{uuid.uuid4().hex}.{ext}"

        with open(raw_path, "wb") as f:
            f.write(audio_bytes)

        clean_path = preprocess_audio(raw_path)
        result = text_stream.analyze(clean_path)
        
        # Cache the result
        redis_manager.cache_emotion(audio_hash, result, method="text", ttl=3600)
        
        redis_manager.increment_counter("emotions_text", "total")

        return {
            "success": True,
            "cached": False,
            "method": "text_sentiment",
            "rate_limit_remaining": remaining,
            **result,
            "timestamp": datetime.now().isoformat()
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        if raw_path and os.path.exists(raw_path):
            os.remove(raw_path)
        if clean_path and os.path.exists(clean_path):
            os.remove(clean_path)

# ============================================================================
# EMOTION DETECTION - ADVANCED (MULTI-MODAL)
# ============================================================================

@app.post("/api/detect-emotion-advanced")
async def detect_emotion_advanced(audio: UploadFile = File(...), request: Request = None):
    """Advanced multi-modal emotion detection with caching"""
    
    client_ip = get_client_ip(request)
    allowed, remaining = redis_manager.check_rate_limit(client_ip, max_requests=20, window=60)
    
    if not allowed:
        raise HTTPException(status_code=429, detail="Rate limit exceeded")
    
    if not audio.filename:
        raise HTTPException(status_code=400, detail="No audio file provided")

    raw_path = clean_path = None

    try:
        audio_bytes = await audio.read()
        audio_hash = generate_audio_hash(audio_bytes)
        
        # Check cache
        cached_result = redis_manager.get_cached_emotion(audio_hash, method="advanced")
        
        if cached_result:
            redis_manager.increment_counter("emotions_advanced_cached", "total")
            return {
                "success": True,
                "cached": True,
                "method": "multi_modal_fusion",
                "rate_limit_remaining": remaining,
                **cached_result
            }
        
        ext = audio.filename.split(".")[-1]
        raw_path = f"uploads/raw_{uuid.uuid4().hex}.{ext}"

        with open(raw_path, "wb") as f:
            f.write(audio_bytes)

        clean_path = preprocess_audio(raw_path)

        # Run all analysis streams
        audio_emotion = detect_emotion(clean_path)
        text_analysis = text_stream.analyze(clean_path)
        audio_features = audio_stream.analyze(clean_path)
        
        # Fuse results
        fusion_result = fuse_sentiments(text_analysis, audio_features)

        result = {
            "audio_emotion": audio_emotion,
            "text_sentiment": {
                "label": text_analysis["text_label"],
                "score": text_analysis["text_score"],
                "transcript": text_analysis["text"]
            },
            "acoustic_features": audio_features,
            "final_result": fusion_result,
            "timestamp": datetime.now().isoformat()
        }
        
        # Cache the result
        redis_manager.cache_emotion(audio_hash, result, method="advanced", ttl=3600)
        
        redis_manager.increment_counter("emotions_advanced", "total")

        return {
            "success": True,
            "cached": False,
            "method": "multi_modal_fusion",
            "rate_limit_remaining": remaining,
            **result
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        if raw_path and os.path.exists(raw_path):
            os.remove(raw_path)
        if clean_path and os.path.exists(clean_path):
            os.remove(clean_path)

# ============================================================================
# CACHE MANAGEMENT ENDPOINTS
# ============================================================================

@app.get("/api/cache/info")
async def get_cache_info():
    """Get cache information"""
    return redis_manager.get_cache_info()

@app.get("/api/cache/stats")
async def get_stats():
    """Get usage statistics"""
    return {
        "success": True,
        "stats": redis_manager.get_all_stats()
    }

@app.delete("/api/cache/clear")
async def clear_cache(pattern: Optional[str] = None):
    """Clear cache (optionally by pattern)"""
    if pattern:
        deleted = redis_manager.clear_cache_by_pattern(f"{pattern}:*")
        return {"success": True, "deleted": deleted, "pattern": pattern}
    else:
        redis_manager.clear_all_cache()
        return {"success": True, "message": "All cache cleared"}

@app.get("/api/stats/details")
async def get_detailed_stats():
    """Get detailed statistics breakdown"""
    stats = redis_manager.get_all_stats()
    
    # Organize stats
    organized = {
        "transcriptions": {
            "total": stats.get("transcriptions_total", 0),
            "cached": stats.get("transcriptions_cached_total", 0)
        },
        "emotions": {
            "total": stats.get("emotions_total", 0),
            "simple": stats.get("emotions_total", 0),
            "advanced": stats.get("emotions_advanced_total", 0),
            "audio": stats.get("emotions_audio_total", 0),
            "text": stats.get("emotions_text_total", 0),
            "cached": stats.get("emotions_cached_total", 0)
        },
        "verifications": {
            "total": stats.get("verifications_total", 0),
            "cached": stats.get("verifications_cached_total", 0)
        }
    }
    
    # Calculate cache hit rates
    if organized["transcriptions"]["total"] > 0:
        organized["transcriptions"]["cache_hit_rate"] = round(
            (organized["transcriptions"]["cached"] / organized["transcriptions"]["total"]) * 100, 2
        )
    
    return {
        "success": True,
        "statistics": organized,
        "raw_stats": stats
    }

# ============================================================================
# STARTUP MESSAGE
# ============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("  Speech Intelligence API Server v2.0")
    print("=" * 70)
    
    # Check Redis connection
    if redis_manager.is_connected():
        print("  ✅ Redis: Connected")
        cache_info = redis_manager.get_cache_info()
        print(f"  📊 Cache Keys: {cache_info.get('total_keys', 0)}")
        print(f"  💾 Memory Used: {cache_info.get('memory_used', 'N/A')}")
    else:
        print("  ⚠️  Redis: Not connected (caching disabled)")
    
    print()
    print(f"  REST API:     http://localhost:8000")
    print(f"  API Docs:     http://localhost:8000/docs")
    print()
    print("  Emotion Detection Endpoints:")
    print("    - Simple:      /api/detect-emotion")
    print("    - Advanced:    /api/detect-emotion-advanced")
    print("    - Audio Only:  /api/detect-emotion-audio")
    print("    - Text Only:   /api/detect-emotion-text")
    print()
    print("  Cache Management:")
    print("    - Info:        /api/cache/info")
    print("    - Stats:       /api/cache/stats")
    print("    - Clear:       /api/cache/clear")
    print("=" * 70)
    
    uvicorn.run(app, host="0.0.0.0", port=8000)