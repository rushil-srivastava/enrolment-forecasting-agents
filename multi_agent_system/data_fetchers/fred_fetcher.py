#!/usr/bin/env python3
"""
FRED API Data Fetcher
Fetches economic data from Federal Reserve Economic Data (FRED) API
"""

import os
from typing import Dict, Any, List, Optional
from dotenv import load_dotenv
from base_fetcher import BaseFetcher

load_dotenv()


class FREDFetcher(BaseFetcher):
    """
    Fetches economic data from FRED API

    Data sources:
    - GDP Growth Rate
    - Unemployment Rate (National and Texas)
    - Inflation Rate (CPI)
    - Student Loan Rates

    API Documentation: https://fred.stlouisfed.org/docs/api/fred/
    """

    # FRED Series IDs for economic indicators
    SERIES_IDS = {
        "gdp_growth": "A191RL1Q225SBEA",  # Real GDP percent change
        "unemployment_national": "UNRATE",  # National unemployment rate
        "unemployment_texas": "TXUR",  # Texas unemployment rate
        "inflation_cpi": "CPIAUCSL",  # Consumer Price Index
        "student_loan_rate": "CUDLR",  # Credit union student loan rates
    }

    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize FRED API fetcher

        Args:
            api_key: FRED API key (if None, reads from env FRED_API_KEY)
        """
        super().__init__(name="FRED")

        self.api_key = api_key or os.getenv('FRED_API_KEY')
        if not self.api_key:
            self.logger.warning("FRED_API_KEY not found - will use fallback data only")

        self.fred = None
        if self.api_key:
            try:
                from fredapi import Fred
                self.fred = Fred(api_key=self.api_key)
                self.logger.info("FRED API initialized successfully")
            except ImportError:
                self.logger.error("fredapi package not installed. Run: pip install fredapi")
            except Exception as e:
                self.logger.error(f"Failed to initialize FRED API: {e}")

    def fetch_from_api(
        self,
        year: int,
        state: str = "Texas",
        indicators: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Fetch economic data from FRED API

        Args:
            year: Year to fetch data for
            state: State name (currently only Texas is supported)
            indicators: List of indicators to fetch (None = all)

        Returns:
            Dictionary with economic indicators

        Raises:
            Exception: If API is not available or fetch fails
        """
        if not self.fred:
            raise Exception("FRED API not initialized - missing API key or fredapi package")

        # Determine which indicators to fetch
        if indicators is None:
            indicators = list(self.SERIES_IDS.keys())

        self.logger.info(f"Fetching FRED data for {year}, indicators: {indicators}")

        # Fetch data for each indicator
        results = {}
        errors = []

        for indicator in indicators:
            series_id = self.SERIES_IDS.get(indicator)
            if not series_id:
                self.logger.warning(f"Unknown indicator: {indicator}")
                continue

            try:
                # Fetch series data
                series = self.fred.get_series(series_id)

                # Get data for the specific year (use annual average)
                year_data = series[series.index.year == year]

                if len(year_data) == 0:
                    self.logger.warning(f"No data for {indicator} in {year}")
                    continue

                # Calculate annual average
                value = year_data.mean()

                # Store result
                results[indicator] = round(float(value), 2)

                self.logger.debug(f"{indicator}: {value:.2f}")

            except Exception as e:
                error_msg = f"Failed to fetch {indicator}: {e}"
                self.logger.error(error_msg)
                errors.append(error_msg)

        if not results:
            raise Exception(f"No data fetched from FRED. Errors: {errors}")

        # Calculate inflation rate from CPI if available
        inflation_rate = None
        if "inflation_cpi" in results:
            cpi_current = results["inflation_cpi"]
            # Fetch previous year's CPI to calculate year-over-year inflation
            try:
                cpi_series = self.fred.get_series(self.SERIES_IDS["inflation_cpi"])
                prev_year_data = cpi_series[cpi_series.index.year == (year - 1)]
                if len(prev_year_data) > 0:
                    cpi_previous = prev_year_data.mean()
                    inflation_rate = round(((cpi_current - cpi_previous) / cpi_previous) * 100, 2)
                    self.logger.info(f"Calculated inflation rate: {inflation_rate}% (CPI {year-1}: {cpi_previous:.2f} → {year}: {cpi_current:.2f})")
            except Exception as e:
                self.logger.warning(f"Could not calculate inflation rate: {e}")

        # Post-process results
        economic_data = {
            "year": year,
            "state": state,
            "source": "FRED API",
            "gdp_growth": results.get("gdp_growth"),
            "unemployment_rate": results.get(f"unemployment_{state.lower()}", results.get("unemployment_national")),
            "inflation_rate": inflation_rate,  # Use calculated inflation rate, not raw CPI
            "cpi_index": results.get("inflation_cpi"),  # Store raw CPI for reference
            "student_loan_rate": results.get("student_loan_rate"),
            "raw_data": results,
            "errors": errors if errors else None
        }

        return economic_data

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
            Dictionary with hardcoded economic indicators
        """
        # Hardcoded data from original economy_data_agent.py
        economic_data = {
            2021: {
                "gdp_growth": 5.7,
                "unemployment_rate": 5.5,
                "inflation_rate": 4.7,
                "student_loan_rate": 3.73,
                "economic_condition": "post_covid_recovery",
                "student_debt_concern": "high",
                "tuition_affordability": "challenging",
                "description": "Post-COVID recovery, high inflation beginning, job market improving"
            },
            2022: {
                "gdp_growth": 2.1,
                "unemployment_rate": 4.1,
                "inflation_rate": 8.0,
                "student_loan_rate": 4.99,
                "economic_condition": "high_inflation",
                "student_debt_concern": "very_high",
                "tuition_affordability": "difficult",
                "description": "High inflation, rising interest rates, strong job market"
            },
            2023: {
                "gdp_growth": 2.5,
                "unemployment_rate": 3.8,
                "inflation_rate": 4.1,
                "student_loan_rate": 5.50,
                "economic_condition": "stable_with_cooling_inflation",
                "student_debt_concern": "high",
                "tuition_affordability": "moderate",
                "description": "Inflation cooling, low unemployment, economic stability"
            },
            2024: {
                "gdp_growth": 2.8,
                "unemployment_rate": 4.0,
                "inflation_rate": 3.4,
                "student_loan_rate": 6.53,
                "economic_condition": "stable_growth",
                "student_debt_concern": "high",
                "tuition_affordability": "moderate",
                "description": "Continued stability, normalized post-pandemic"
            },
            2025: {
                "gdp_growth": 2.3,
                "unemployment_rate": 4.2,
                "inflation_rate": 2.9,
                "student_loan_rate": 6.53,
                "economic_condition": "stable",
                "student_debt_concern": "moderate",
                "tuition_affordability": "moderate",
                "description": "Normal economic conditions"
            }
        }

        if year in economic_data:
            data = economic_data[year].copy()
        else:
            self.logger.warning(f"No hardcoded data for {year}, using defaults")
            data = {
                "gdp_growth": 2.5,
                "unemployment_rate": 4.0,
                "inflation_rate": 3.0,
                "student_loan_rate": 6.0,
                "economic_condition": "stable",
                "student_debt_concern": "moderate",
                "tuition_affordability": "moderate",
                "description": "Assumed normal economic conditions"
            }

        data["year"] = year
        data["state"] = state
        data["source"] = "Hardcoded Fallback"

        return data

    def get_economic_data(self, year: int, state: str = "Texas", use_cache: bool = True) -> Dict[str, Any]:
        """
        Get economic data with automatic fallback

        Convenience method that wraps get_data() with economic-specific parameters

        Args:
            year: Year to fetch data for
            state: State name
            use_cache: Whether to use cached data

        Returns:
            Dictionary with economic indicators
        """
        return self.get_data(use_cache=use_cache, year=year, state=state)


if __name__ == "__main__":
    import json
    print("🧪 Testing FRED API Fetcher")
    print("=" * 50)

    fetcher = FREDFetcher()

    # Test for recent year
    test_year = 2023
    print(f"\n📊 Fetching data for {test_year}...")

    try:
        data = fetcher.get_economic_data(test_year, state="Texas")
        print("\n✅ Success! Economic Data:")
        print(json.dumps(data, indent=2))
    except Exception as e:
        print(f"\n❌ Error: {e}")

    # Test cache
    print("\n\n🗂️  Testing cache...")
    cached_data = fetcher.get_economic_data(test_year, state="Texas")
    print(f"Source: {cached_data.get('source')}")
