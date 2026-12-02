#!/usr/bin/env python3
"""
Base Data Fetcher
Abstract base class for all data fetchers with caching and fallback support
"""

import logging
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
from pathlib import Path


class BaseFetcher(ABC):
    """
    Abstract base class for data fetchers

    Provides:
    - Caching mechanism
    - Fallback to hardcoded data
    - Error handling
    - Logging
    """

    def __init__(self, name: str, cache_dir: Optional[Path] = None):
        """
        Initialize base fetcher

        Args:
            name: Fetcher name (used for logging and caching)
            cache_dir: Directory for caching data (optional)
        """
        self.name = name
        self.logger = logging.getLogger(f"DataFetcher.{name}")

        # Setup cache directory
        if cache_dir is None:
            cache_dir = Path(__file__).parent.parent / "data_cache"
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @abstractmethod
    def fetch_from_api(self, **kwargs) -> Dict[str, Any]:
        """
        Fetch data from API

        Must be implemented by subclasses

        Returns:
            Dictionary containing fetched data

        Raises:
            Exception: If API call fails
        """
        pass

    @abstractmethod
    def get_hardcoded_fallback(self, **kwargs) -> Dict[str, Any]:
        """
        Get hardcoded fallback data

        Must be implemented by subclasses

        Returns:
            Dictionary containing fallback data
        """
        pass

    def get_data(self, use_cache: bool = True, **kwargs) -> Dict[str, Any]:
        """
        Get data with automatic fallback strategy

        Strategy:
        1. Try to fetch from API
        2. If API fails, try cache
        3. If cache fails, use hardcoded fallback

        Args:
            use_cache: Whether to use cached data if API fails
            **kwargs: Parameters to pass to fetch_from_api

        Returns:
            Dictionary containing data from API, cache, or fallback
        """
        # Try API first
        try:
            self.logger.info(f"Fetching data from API: {kwargs}")
            data = self.fetch_from_api(**kwargs)

            # Cache successful API response
            if use_cache:
                self._save_to_cache(data, **kwargs)

            self.logger.info("Successfully fetched data from API")
            return data

        except Exception as api_error:
            self.logger.warning(f"API fetch failed: {api_error}")

            # Try cache if enabled
            if use_cache:
                try:
                    self.logger.info("Attempting to load from cache")
                    cached_data = self._load_from_cache(**kwargs)
                    if cached_data:
                        self.logger.info("Successfully loaded data from cache")
                        return cached_data
                except Exception as cache_error:
                    self.logger.warning(f"Cache load failed: {cache_error}")

            # Fall back to hardcoded data
            self.logger.warning("Using hardcoded fallback data")
            return self.get_hardcoded_fallback(**kwargs)

    def _get_cache_key(self, **kwargs) -> str:
        """
        Generate cache key from parameters

        Args:
            **kwargs: Parameters to generate key from

        Returns:
            Cache key string
        """
        # Sort kwargs for consistent key generation
        sorted_params = sorted(kwargs.items())
        key_parts = [self.name] + [f"{k}_{v}" for k, v in sorted_params]
        return "_".join(str(p) for p in key_parts)

    def _save_to_cache(self, data: Dict[str, Any], **kwargs) -> None:
        """
        Save data to cache

        Args:
            data: Data to cache
            **kwargs: Parameters used to generate cache key
        """
        try:
            import json
            cache_key = self._get_cache_key(**kwargs)
            cache_file = self.cache_dir / f"{cache_key}.json"

            with open(cache_file, 'w') as f:
                json.dump(data, f, indent=2)

            self.logger.debug(f"Saved data to cache: {cache_file}")
        except Exception as e:
            self.logger.warning(f"Failed to save to cache: {e}")

    def _load_from_cache(self, **kwargs) -> Optional[Dict[str, Any]]:
        """
        Load data from cache

        Args:
            **kwargs: Parameters used to generate cache key

        Returns:
            Cached data or None if not found
        """
        import json
        cache_key = self._get_cache_key(**kwargs)
        cache_file = self.cache_dir / f"{cache_key}.json"

        if not cache_file.exists():
            self.logger.debug(f"Cache file not found: {cache_file}")
            return None

        with open(cache_file, 'r') as f:
            data = json.load(f)

        self.logger.debug(f"Loaded data from cache: {cache_file}")
        return data

    def clear_cache(self, **kwargs) -> None:
        """
        Clear cached data

        Args:
            **kwargs: If provided, clears specific cached entry.
                     If empty, clears all cache for this fetcher.
        """
        if kwargs:
            # Clear specific cache entry
            cache_key = self._get_cache_key(**kwargs)
            cache_file = self.cache_dir / f"{cache_key}.json"
            if cache_file.exists():
                cache_file.unlink()
                self.logger.info(f"Cleared cache: {cache_file}")
        else:
            # Clear all cache files for this fetcher
            pattern = f"{self.name}_*.json"
            for cache_file in self.cache_dir.glob(pattern):
                cache_file.unlink()
                self.logger.info(f"Cleared cache: {cache_file}")
