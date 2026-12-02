#!/usr/bin/env python3
"""
BLS API Data Fetcher
Fetches employment and CPI data from Bureau of Labor Statistics (BLS) API
"""

import os
import requests
from typing import Dict, Any, List, Optional
from dotenv import load_dotenv
from base_fetcher import BaseFetcher

load_dotenv()


class BLSFetcher(BaseFetcher):
    """
    Fetches employment and CPI data from BLS API

    Data sources:
    - Unemployment Rate (National and Texas)
    - Consumer Price Index (CPI)
    - CPI for Education

    API Documentation: https://www.bls.gov/developers/
    """

    # BLS Series IDs
    SERIES_IDS = {
        "unemployment_national": "LNS14000000",  # National unemployment rate
        "unemployment_texas": "LASST480000000000003",  # Texas unemployment rate
        "cpi_all_items": "CUSR0000SA0",  # CPI All Items
        "cpi_education": "CUSR0000SAE1",  # CPI College tuition and fees
    }

    API_URL = "https://api.bls.gov/publicAPI/v2/timeseries/data/"

    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize BLS API fetcher

        Args:
            api_key: BLS API key (if None, reads from env BLS_API_KEY)
                    Note: v2 API requires key, v1 works without but has strict limits
        """
        super().__init__(name="BLS")

        self.api_key = api_key or os.getenv('BLS_API_KEY')
        if not self.api_key:
            self.logger.warning("BLS_API_KEY not found - using v1 API (25 requests/day limit)")

    def fetch_from_api(
        self,
        year: int,
        state: str = "Texas",
        indicators: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Fetch employment and CPI data from BLS API

        Args:
            year: Year to fetch data for
            state: State name (currently only Texas is supported)
            indicators: List of indicators to fetch (None = all)

        Returns:
            Dictionary with BLS indicators

        Raises:
            Exception: If API call fails
        """
        # Determine which indicators to fetch
        if indicators is None:
            indicators = list(self.SERIES_IDS.keys())

        # Get series IDs for requested indicators
        series_ids = [self.SERIES_IDS[ind] for ind in indicators if ind in self.SERIES_IDS]

        if not series_ids:
            raise Exception(f"No valid series IDs for indicators: {indicators}")

        self.logger.info(f"Fetching BLS data for {year}, series: {series_ids}")

        # Prepare request
        headers = {'Content-Type': 'application/json'}
        data = {
            "seriesid": series_ids,
            "startyear": str(year),
            "endyear": str(year),
        }

        # Add API key if available (for v2 API)
        if self.api_key:
            data["registrationkey"] = self.api_key

        # Make request
        try:
            response = requests.post(self.API_URL, json=data, headers=headers, timeout=30)
            response.raise_for_status()
            result = response.json()

            if result.get('status') != 'REQUEST_SUCCEEDED':
                error_msg = result.get('message', ['Unknown error'])
                raise Exception(f"BLS API error: {error_msg}")

            # Parse results
            parsed_data = self._parse_bls_response(result, year)

            # Calculate inflation rate from CPI
            cpi_current = parsed_data.get("cpi_all_items")
            inflation_rate = self._calculate_inflation_rate(year, cpi_current)

            economic_data = {
                "year": year,
                "state": state,
                "source": "BLS API",
                "unemployment_rate": parsed_data.get(f"unemployment_{state.lower()}", parsed_data.get("unemployment_national")),
                "cpi_all_items": cpi_current,
                "cpi_education": parsed_data.get("cpi_education"),
                "inflation_rate": inflation_rate,  # Now properly calculated year-over-year
                "raw_data": parsed_data,
            }

            return economic_data

        except requests.exceptions.RequestException as e:
            raise Exception(f"BLS API request failed: {e}")
        except Exception as e:
            raise Exception(f"Failed to fetch BLS data: {e}")

    def _parse_bls_response(self, response: Dict[str, Any], year: int) -> Dict[str, Any]:
        """
        Parse BLS API response

        Args:
            response: BLS API response JSON
            year: Year to extract data for

        Returns:
            Dictionary with parsed data
        """
        parsed = {}

        for series in response.get('Results', {}).get('series', []):
            series_id = series['seriesID']

            # Find which indicator this series belongs to
            indicator_name = None
            for name, sid in self.SERIES_IDS.items():
                if sid == series_id:
                    indicator_name = name
                    break

            if not indicator_name:
                continue

            # Extract data for the year (calculate annual average)
            values = []
            for data_point in series.get('data', []):
                if data_point.get('year') == str(year):
                    try:
                        values.append(float(data_point['value']))
                    except (ValueError, KeyError):
                        continue

            if values:
                avg_value = sum(values) / len(values)
                parsed[indicator_name] = round(avg_value, 2)

        return parsed

    def _calculate_inflation_rate(
        self,
        year: int,
        cpi_current: Optional[float] = None
    ) -> Optional[float]:
        """
        Calculate year-over-year inflation rate from CPI

        Args:
            year: Current year
            cpi_current: Current year CPI (if None, will fetch)

        Returns:
            Year-over-year inflation rate or None
        """
        if cpi_current is None:
            return None

        try:
            # Fetch previous year's CPI to calculate inflation
            headers = {'Content-Type': 'application/json'}
            data = {
                "seriesid": [self.SERIES_IDS["cpi_all_items"]],
                "startyear": str(year - 1),
                "endyear": str(year - 1),
            }

            if self.api_key:
                data["registrationkey"] = self.api_key

            response = requests.post(self.API_URL, json=data, headers=headers, timeout=30)
            response.raise_for_status()
            result = response.json()

            if result.get('status') != 'REQUEST_SUCCEEDED':
                return None

            # Parse previous year CPI
            parsed_prev = self._parse_bls_response(result, year - 1)
            cpi_previous = parsed_prev.get("cpi_all_items")

            if cpi_previous:
                inflation_rate = ((cpi_current - cpi_previous) / cpi_previous) * 100
                self.logger.info(f"Calculated inflation: {inflation_rate:.2f}% (CPI {year-1}: {cpi_previous:.2f} → {year}: {cpi_current:.2f})")
                return round(inflation_rate, 2)

        except Exception as e:
            self.logger.warning(f"Could not calculate inflation rate: {e}")

        return None

    def get_hardcoded_fallback(
        self,
        year: int,
        state: str = "Texas",
        **kwargs
    ) -> Dict[str, Any]:
        """
        Get hardcoded fallback data when API is unavailable

        Args:
            year: Year to get data for
            state: State name
            **kwargs: Additional parameters (ignored)

        Returns:
            Dictionary with hardcoded BLS indicators
        """
        # Hardcoded unemployment and CPI data
        bls_data = {
            2021: {
                "unemployment_rate": 5.5,
                "cpi_all_items": 270.97,
                "cpi_education": 355.68,
                "inflation_rate": 4.7,
            },
            2022: {
                "unemployment_rate": 4.1,
                "cpi_all_items": 292.66,
                "cpi_education": 379.48,
                "inflation_rate": 8.0,
            },
            2023: {
                "unemployment_rate": 3.8,
                "cpi_all_items": 304.70,
                "cpi_education": 397.32,
                "inflation_rate": 4.1,
            },
            2024: {
                "unemployment_rate": 4.0,
                "cpi_all_items": 315.06,
                "cpi_education": 410.85,
                "inflation_rate": 3.4,
            },
            2025: {
                "unemployment_rate": 4.2,
                "cpi_all_items": 324.20,
                "cpi_education": 423.58,
                "inflation_rate": 2.9,
            }
        }

        if year in bls_data:
            data = bls_data[year].copy()
        else:
            self.logger.warning(f"No hardcoded BLS data for {year}, using defaults")
            data = {
                "unemployment_rate": 4.0,
                "cpi_all_items": 300.0,
                "cpi_education": 400.0,
                "inflation_rate": 3.0,
            }

        data["year"] = year
        data["state"] = state
        data["source"] = "Hardcoded Fallback"

        return data

    def get_employment_data(self, year: int, state: str = "Texas", use_cache: bool = True) -> Dict[str, Any]:
        """
        Get employment and CPI data with automatic fallback

        Convenience method that wraps get_data() with BLS-specific parameters

        Args:
            year: Year to fetch data for
            state: State name
            use_cache: Whether to use cached data

        Returns:
            Dictionary with BLS indicators
        """
        return self.get_data(use_cache=use_cache, year=year, state=state)


if __name__ == "__main__":
    import json
    print("🧪 Testing BLS API Fetcher")
    print("=" * 50)

    fetcher = BLSFetcher()

    # Test for recent year
    test_year = 2023
    print(f"\n📊 Fetching data for {test_year}...")

    try:
        data = fetcher.get_employment_data(test_year, state="Texas")
        print("\n✅ Success! BLS Data:")
        print(json.dumps(data, indent=2))
    except Exception as e:
        print(f"\n❌ Error: {e}")

    # Test cache
    print("\n\n🗂️  Testing cache...")
    cached_data = fetcher.get_employment_data(test_year, state="Texas")
    print(f"Source: {cached_data.get('source')}")
