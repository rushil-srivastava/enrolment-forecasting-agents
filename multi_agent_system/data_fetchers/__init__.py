"""
Data Fetchers Module
Provides API integrations for real-world data sources
"""

from .base_fetcher import BaseFetcher
from .cache_manager import CacheManager
from .fred_fetcher import FREDFetcher
from .bls_fetcher import BLSFetcher
from .college_scorecard_fetcher import CollegeScorecardFetcher

__all__ = [
    'BaseFetcher',
    'CacheManager',
    'FREDFetcher',
    'BLSFetcher',
    'CollegeScorecardFetcher',
]
