#!/usr/bin/env python3
"""
Cache Manager
Manages caching for all data fetchers
"""

import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional
from datetime import datetime, timedelta


class CacheManager:
    """
    Centralized cache management for data fetchers

    Features:
    - Timestamp-based cache expiration
    - Cache statistics
    - Bulk cache operations
    """

    def __init__(self, cache_dir: Optional[Path] = None):
        """
        Initialize cache manager

        Args:
            cache_dir: Directory for caching data
        """
        self.logger = logging.getLogger("CacheManager")

        if cache_dir is None:
            cache_dir = Path(__file__).parent.parent / "data_cache"
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Create metadata directory
        self.metadata_dir = self.cache_dir / "metadata"
        self.metadata_dir.mkdir(exist_ok=True)

    def save(
        self,
        key: str,
        data: Dict[str, Any],
        ttl_hours: Optional[int] = None
    ) -> bool:
        """
        Save data to cache with metadata

        Args:
            key: Cache key
            data: Data to cache
            ttl_hours: Time-to-live in hours (None = never expires)

        Returns:
            True if successful, False otherwise
        """
        try:
            # Save data
            cache_file = self.cache_dir / f"{key}.json"
            with open(cache_file, 'w') as f:
                json.dump(data, f, indent=2)

            # Save metadata
            metadata = {
                "key": key,
                "created_at": datetime.now().isoformat(),
                "ttl_hours": ttl_hours,
                "expires_at": (
                    datetime.now() + timedelta(hours=ttl_hours)
                ).isoformat() if ttl_hours else None
            }

            metadata_file = self.metadata_dir / f"{key}_meta.json"
            with open(metadata_file, 'w') as f:
                json.dump(metadata, f, indent=2)

            self.logger.debug(f"Cached data: {key} (TTL: {ttl_hours}h)")
            return True

        except Exception as e:
            self.logger.error(f"Failed to save cache {key}: {e}")
            return False

    def load(self, key: str, ignore_expiration: bool = False) -> Optional[Dict[str, Any]]:
        """
        Load data from cache

        Args:
            key: Cache key
            ignore_expiration: If True, return even if expired

        Returns:
            Cached data or None if not found/expired
        """
        try:
            cache_file = self.cache_dir / f"{key}.json"
            metadata_file = self.metadata_dir / f"{key}_meta.json"

            if not cache_file.exists():
                self.logger.debug(f"Cache not found: {key}")
                return None

            # Check expiration
            if not ignore_expiration and metadata_file.exists():
                with open(metadata_file, 'r') as f:
                    metadata = json.load(f)

                if metadata.get("expires_at"):
                    expires_at = datetime.fromisoformat(metadata["expires_at"])
                    if datetime.now() > expires_at:
                        self.logger.info(f"Cache expired: {key}")
                        return None

            # Load data
            with open(cache_file, 'r') as f:
                data = json.load(f)

            self.logger.debug(f"Loaded from cache: {key}")
            return data

        except Exception as e:
            self.logger.error(f"Failed to load cache {key}: {e}")
            return None

    def delete(self, key: str) -> bool:
        """
        Delete cached data

        Args:
            key: Cache key

        Returns:
            True if deleted, False if not found
        """
        try:
            cache_file = self.cache_dir / f"{key}.json"
            metadata_file = self.metadata_dir / f"{key}_meta.json"

            deleted = False
            if cache_file.exists():
                cache_file.unlink()
                deleted = True

            if metadata_file.exists():
                metadata_file.unlink()

            if deleted:
                self.logger.info(f"Deleted cache: {key}")

            return deleted

        except Exception as e:
            self.logger.error(f"Failed to delete cache {key}: {e}")
            return False

    def clear_all(self) -> int:
        """
        Clear all cached data

        Returns:
            Number of cache entries deleted
        """
        count = 0
        try:
            # Delete data files
            for cache_file in self.cache_dir.glob("*.json"):
                cache_file.unlink()
                count += 1

            # Delete metadata files
            for metadata_file in self.metadata_dir.glob("*_meta.json"):
                metadata_file.unlink()

            self.logger.info(f"Cleared all cache ({count} entries)")
            return count

        except Exception as e:
            self.logger.error(f"Failed to clear cache: {e}")
            return count

    def clear_expired(self) -> int:
        """
        Clear all expired cache entries

        Returns:
            Number of expired entries deleted
        """
        count = 0
        try:
            now = datetime.now()

            for metadata_file in self.metadata_dir.glob("*_meta.json"):
                with open(metadata_file, 'r') as f:
                    metadata = json.load(f)

                expires_at = metadata.get("expires_at")
                if expires_at and datetime.fromisoformat(expires_at) < now:
                    key = metadata["key"]
                    if self.delete(key):
                        count += 1

            self.logger.info(f"Cleared {count} expired cache entries")
            return count

        except Exception as e:
            self.logger.error(f"Failed to clear expired cache: {e}")
            return count

    def get_stats(self) -> Dict[str, Any]:
        """
        Get cache statistics

        Returns:
            Dictionary with cache stats
        """
        try:
            total_entries = len(list(self.cache_dir.glob("*.json")))
            expired_count = 0
            total_size_bytes = 0

            now = datetime.now()
            for metadata_file in self.metadata_dir.glob("*_meta.json"):
                with open(metadata_file, 'r') as f:
                    metadata = json.load(f)

                expires_at = metadata.get("expires_at")
                if expires_at and datetime.fromisoformat(expires_at) < now:
                    expired_count += 1

            for cache_file in self.cache_dir.glob("*.json"):
                total_size_bytes += cache_file.stat().st_size

            return {
                "total_entries": total_entries,
                "expired_entries": expired_count,
                "active_entries": total_entries - expired_count,
                "total_size_mb": round(total_size_bytes / (1024 * 1024), 2),
                "cache_dir": str(self.cache_dir)
            }

        except Exception as e:
            self.logger.error(f"Failed to get cache stats: {e}")
            return {
                "error": str(e)
            }


if __name__ == "__main__":
    # Test cache manager
    print("🧪 Testing Cache Manager")
    print("=" * 50)

    cache = CacheManager()

    # Test save and load
    test_data = {"test": "data", "value": 123}
    cache.save("test_key", test_data, ttl_hours=24)

    loaded = cache.load("test_key")
    print(f"✅ Loaded: {loaded}")

    # Test stats
    stats = cache.get_stats()
    print(f"📊 Cache Stats: {json.dumps(stats, indent=2)}")

    # Cleanup
    cache.delete("test_key")
    print("🧹 Cleaned up test cache")
