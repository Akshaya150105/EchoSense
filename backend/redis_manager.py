import redis
import json
import hashlib
from datetime import datetime
from typing import Optional, Dict, Any
import logging
import os

logger = logging.getLogger(__name__)

def generate_audio_hash(audio_bytes: bytes) -> str:
    """Generate unique hash for audio file"""
    return hashlib.md5(audio_bytes).hexdigest()

class RedisManager:
    """Redis manager for caching and session management"""
    
    def __init__(self, host=None, port=None, db=None):
        host = host or os.getenv('REDIS_HOST', 'localhost')
        port = int(port or os.getenv('REDIS_PORT', 6379))
        db = int(db or os.getenv('REDIS_DB', 0))
        try:
            self.client = redis.Redis(
                host=host,
                port=port,
                db=db,
                decode_responses=True,
                socket_connect_timeout=5
            )
            # Test connection
            self.client.ping()
            logger.info("Redis connected successfully")
            self.connected = True
        except redis.ConnectionError:
            logger.warning("Redis connection failed. Caching disabled.")
            self.client = None
            self.connected = False
    
    def is_connected(self) -> bool:
        """Check if Redis is connected"""
        if not self.connected or self.client is None:
            return False
        try:
            return self.client.ping()
        except:
            self.connected = False
            return False
    
    # ========================================================================
    # TRANSCRIPTION CACHING
    # ========================================================================
    
    def cache_transcription(self, audio_hash: str, result: Dict[str, Any], ttl: int = 3600):
        """Cache transcription result"""
        if not self.is_connected():
            return False
        
        try:
            key = f"transcription:{audio_hash}"
            self.client.setex(key, ttl, json.dumps(result))
            logger.info(f"Cached transcription: {audio_hash}")
            return True
        except Exception as e:
            logger.error(f"Failed to cache transcription: {e}")
            return False
    
    def get_cached_transcription(self, audio_hash: str) -> Optional[Dict[str, Any]]:
        """Get cached transcription"""
        if not self.is_connected():
            return None
        
        try:
            key = f"transcription:{audio_hash}"
            cached = self.client.get(key)
            
            if cached:
                logger.info(f"Cache HIT: {audio_hash}")
                return json.loads(cached)
            else:
                logger.info(f"Cache MISS: {audio_hash}")
                return None
        except Exception as e:
            logger.error(f"Failed to get cached transcription: {e}")
            return None
    
    # ========================================================================
    # EMOTION CACHING
    # ========================================================================
    
    def cache_emotion(self, audio_hash: str, result: Dict[str, Any], method: str = "simple", ttl: int = 3600):
        """Cache emotion detection result"""
        if not self.is_connected():
            return False
        
        try:
            key = f"emotion:{method}:{audio_hash}"
            self.client.setex(key, ttl, json.dumps(result))
            logger.info(f"Cached emotion ({method}): {audio_hash}")
            return True
        except Exception as e:
            logger.error(f"Failed to cache emotion: {e}")
            return False
    
    def get_cached_emotion(self, audio_hash: str, method: str = "simple") -> Optional[Dict[str, Any]]:
        """Get cached emotion result"""
        if not self.is_connected():
            return None
        
        try:
            key = f"emotion:{method}:{audio_hash}"
            cached = self.client.get(key)
            
            if cached:
                logger.info(f"Emotion cache HIT ({method}): {audio_hash}")
                return json.loads(cached)
            else:
                logger.info(f"Emotion cache MISS ({method}): {audio_hash}")
                return None
        except Exception as e:
            logger.error(f"Failed to get cached emotion: {e}")
            return None
    
    # ========================================================================
    # SPEAKER VERIFICATION CACHING
    # ========================================================================
    
    def cache_speaker_verification(self, hash1: str, hash2: str, result: Dict[str, Any], ttl: int = 3600):
        """Cache speaker verification result"""
        if not self.is_connected():
            return False
        
        try:
            # Create bidirectional keys
            key1 = f"speaker:{hash1}:{hash2}"
            key2 = f"speaker:{hash2}:{hash1}"
            
            result_json = json.dumps(result)
            self.client.setex(key1, ttl, result_json)
            self.client.setex(key2, ttl, result_json)
            
            logger.info(f"✅ Cached speaker verification")
            return True
        except Exception as e:
            logger.error(f"❌ Failed to cache speaker verification: {e}")
            return False
    
    def get_cached_speaker_verification(self, hash1: str, hash2: str) -> Optional[Dict[str, Any]]:
        """Get cached speaker verification result"""
        if not self.is_connected():
            return None
        
        try:
            key = f"speaker:{hash1}:{hash2}"
            cached = self.client.get(key)
            
            if cached:
                logger.info(f"✅ Speaker verification cache HIT")
                return json.loads(cached)
            else:
                logger.info(f"❌ Speaker verification cache MISS")
                return None
        except Exception as e:
            logger.error(f"❌ Failed to get cached speaker verification: {e}")
            return None
    
    # ========================================================================
    # RATE LIMITING
    # ========================================================================
    
    def check_rate_limit(self, user_id: str, max_requests: int = 20, window: int = 60) -> tuple:
        """Check if user exceeded rate limit"""
        if not self.is_connected():
            return True, max_requests  # Allow if Redis is down
        
        try:
            key = f"rate_limit:{user_id}"
            current = self.client.get(key)
            
            if current is None:
                self.client.setex(key, window, 1)
                return True, max_requests - 1
            
            current = int(current)
            
            if current >= max_requests:
                ttl = self.client.ttl(key)
                logger.warning(f"⚠️ Rate limit exceeded for {user_id}. Reset in {ttl}s")
                return False, 0
            
            self.client.incr(key)
            remaining = max_requests - (current + 1)
            return True, remaining
            
        except Exception as e:
            logger.error(f"❌ Rate limit check failed: {e}")
            return True, max_requests
    
    # ========================================================================
    # STATISTICS
    # ========================================================================
    
    def increment_counter(self, counter_name: str, user_id: str = "total"):
        """Increment a counter"""
        if not self.is_connected():
            return
        
        try:
            key = f"stats:{counter_name}:{user_id}"
            self.client.incr(key)
        except Exception as e:
            logger.error(f"❌ Failed to increment counter: {e}")
    
    def get_counter(self, counter_name: str, user_id: str = "total") -> int:
        """Get counter value"""
        if not self.is_connected():
            return 0
        
        try:
            key = f"stats:{counter_name}:{user_id}"
            count = self.client.get(key)
            return int(count) if count else 0
        except Exception as e:
            logger.error(f"❌ Failed to get counter: {e}")
            return 0
    
    def get_all_stats(self) -> Dict[str, int]:
        """Get all statistics"""
        if not self.is_connected():
            return {}
        
        try:
            stats = {}
            for key in self.client.scan_iter("stats:*"):
                parts = key.split(":")
                if len(parts) >= 3:
                    stat_name = f"{parts[1]}_{parts[2]}"
                    stats[stat_name] = int(self.client.get(key) or 0)
            return stats
        except Exception as e:
            logger.error(f"❌ Failed to get stats: {e}")
            return {}
    
    # ========================================================================
    # CACHE MANAGEMENT
    # ========================================================================
    
    def clear_all_cache(self):
        """Clear all cached data"""
        if not self.is_connected():
            return False
        
        try:
            self.client.flushdb()
            logger.info("✅ Cleared all cache")
            return True
        except Exception as e:
            logger.error(f"❌ Failed to clear cache: {e}")
            return False
    
    def clear_cache_by_pattern(self, pattern: str):
        """Clear cache by pattern"""
        if not self.is_connected():
            return 0
        
        try:
            keys = list(self.client.scan_iter(pattern))
            if keys:
                deleted = self.client.delete(*keys)
                logger.info(f"✅ Deleted {deleted} keys matching '{pattern}'")
                return deleted
            return 0
        except Exception as e:
            logger.error(f"❌ Failed to clear cache by pattern: {e}")
            return 0
    
    def get_cache_info(self) -> Dict[str, Any]:
        """Get cache information"""
        if not self.is_connected():
            return {"connected": False}
        
        try:
            info = self.client.info()
            return {
                "connected": True,
                "total_keys": self.client.dbsize(),
                "memory_used": info.get("used_memory_human", "N/A"),
                "uptime_days": info.get("uptime_in_days", 0),
                "connected_clients": info.get("connected_clients", 0)
            }
        except Exception as e:
            logger.error(f"❌ Failed to get cache info: {e}")
            return {"connected": False, "error": str(e)}

# Initialize global Redis manager
redis_manager = RedisManager()