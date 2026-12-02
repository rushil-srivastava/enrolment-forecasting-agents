#!/usr/bin/env python3
"""
College Scorecard API Data Fetcher
Fetches financial aid, tuition, and cost data from U.S. Department of Education's College Scorecard API
"""

import os
import requests
from typing import Dict, Any, Optional, List
from dotenv import load_dotenv
from base_fetcher import BaseFetcher

load_dotenv()


class CollegeScorecardFetcher(BaseFetcher):
    """
    Fetches financial aid and cost data from College Scorecard API

    Data sources:
    - Tuition and fees (in-state, out-of-state)
    - Average net price
    - Median debt
    - Pell Grant recipients
    - Federal aid recipients
    - Average cost of attendance

    API Documentation: https://collegescorecard.ed.gov/data/documentation/
    """

    # College Scorecard API endpoint
    API_BASE_URL = "https://api.data.gov/ed/collegescorecard/v1/schools"

    # Institution name to UNITID mapping (Texas universities)
    # UNITID is the official identifier used by the Department of Education
    INSTITUTION_UNITIDS = {
        "Texas A&M University": "228723",
        "The University of Texas at Austin": "228778",
        "University of Houston": "225511",
        "Texas Tech University": "229115",
        "University of North Texas": "227757",
        "Texas State University": "228787",
        "Sam Houston State University": "228459",
        "Stephen F. Austin State University": "228431",
    }

    # Note: College Scorecard API returns "latest" data which is typically 2-3 years behind
    # The API doesn't support filtering by specific year directly
    # We fetch the latest available data and note the actual year in the response

    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize College Scorecard API fetcher

        Args:
            api_key: College Scorecard API key (if None, reads from env COLLEGE_SCORECARD_API_KEY)
        """
        super().__init__(name="CollegeScorecard")

        self.api_key = api_key or os.getenv('COLLEGE_SCORECARD_API_KEY')
        if not self.api_key:
            self.logger.warning("COLLEGE_SCORECARD_API_KEY not found - will use fallback data only")

    def fetch_from_api(
        self,
        institution: str,
        year: int,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Fetch financial aid data from College Scorecard API

        Args:
            institution: Institution name (e.g., "Texas A&M University")
            year: Academic year to fetch data for (e.g., 2023)

        Returns:
            Dictionary with financial aid and cost data

        Raises:
            Exception: If API is not available or fetch fails
        """
        if not self.api_key:
            raise Exception("College Scorecard API key not available")

        # Get UNITID for the institution
        unitid = self.INSTITUTION_UNITIDS.get(institution)

        self.logger.info(f"Fetching College Scorecard data for {institution} ({year})")

        # If we have a UNITID, use it for more precise query
        # Otherwise, search by name
        # Note: College Scorecard API doesn't filter by year - it returns latest available data
        if unitid:
            params = {
                "api_key": self.api_key,
                "id": unitid,
                "fields": self._get_api_fields()
            }
        else:
            params = {
                "api_key": self.api_key,
                "school.name": institution,
                "fields": self._get_api_fields(),
                "per_page": 1
            }

        try:
            response = requests.get(self.API_BASE_URL, params=params, timeout=10)
            response.raise_for_status()

            data = response.json()

            if not data.get("results"):
                raise Exception(f"No data found for {institution} in {year}")

            # Get the first (and should be only) result
            school_data = data["results"][0]

            # Extract financial data
            financial_data = self._extract_financial_data(school_data, institution, year)

            self.logger.info(f"Successfully fetched data for {institution}")
            return financial_data

        except requests.exceptions.RequestException as e:
            raise Exception(f"API request failed: {e}")
        except (KeyError, IndexError, TypeError) as e:
            raise Exception(f"Failed to parse API response: {e}")

    def _get_api_fields(self) -> str:
        """
        Get comma-separated list of API fields to fetch

        Returns:
            String with field names
        """
        fields = [
            "school.name",
            "school.city",
            "school.state",
            "latest.cost.tuition.in_state",
            "latest.cost.tuition.out_of_state",
            "latest.cost.avg_net_price.overall",
            "latest.cost.attendance.academic_year",
            "latest.aid.pell_grant_rate",
            "latest.aid.federal_loan_rate",
            "latest.aid.median_debt.completers.overall",
            "latest.admissions.admission_rate.overall",
            "latest.student.size"
        ]
        return ",".join(fields)

    def _extract_financial_data(
        self,
        school_data: Dict[str, Any],
        institution: str,
        year: int
    ) -> Dict[str, Any]:
        """
        Extract and format financial data from API response

        Note: College Scorecard API returns flat keys with full path names
        (e.g., "latest.cost.tuition.in_state" instead of nested objects)

        Args:
            school_data: Raw school data from API
            institution: Institution name
            year: Year requested (note: API returns latest available, may differ)

        Returns:
            Formatted financial data dictionary
        """
        # Extract data using flat key names
        in_state_tuition = school_data.get("latest.cost.tuition.in_state")
        out_of_state_tuition = school_data.get("latest.cost.tuition.out_of_state")
        avg_net_price = school_data.get("latest.cost.avg_net_price.overall")
        annual_cost = school_data.get("latest.cost.attendance.academic_year")
        pell_grant_rate = school_data.get("latest.aid.pell_grant_rate")
        federal_loan_rate = school_data.get("latest.aid.federal_loan_rate")
        median_debt = school_data.get("latest.aid.median_debt.completers.overall")
        enrollment = school_data.get("latest.student.size")
        admission_rate = school_data.get("latest.admissions.admission_rate.overall")
        school_name = school_data.get("school.name", institution)

        return {
            "year": year,  # Requested year (note: data may be from different year)
            "institution": school_name,
            "source": "College Scorecard API",
            "tuition_in_state": in_state_tuition,
            "tuition_out_of_state": out_of_state_tuition,
            "avg_net_price": avg_net_price,
            "annual_cost_of_attendance": annual_cost,
            "pell_grant_rate": pell_grant_rate,
            "federal_loan_rate": federal_loan_rate,
            "median_debt": median_debt,
            "enrollment": enrollment,
            "admission_rate": admission_rate,
            "raw_data": school_data
        }

    def get_hardcoded_fallback(
        self,
        institution: str,
        year: int,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Get hardcoded fallback data when API is unavailable

        Uses the same data structure as the original financial_aid_fees_agent.py

        Args:
            institution: Institution name
            year: Year to get data for
            **kwargs: Additional parameters (ignored)

        Returns:
            Dictionary with hardcoded financial data
        """
        # Texas university cost tiers (approximate in-state tuition + fees)
        tier_1_flagship = ['Texas A&M University', 'The University of Texas at Austin']
        tier_2_major = ['University of Houston', 'Texas Tech University', 'University of North Texas']
        tier_3_regional = ['Texas State University', 'Sam Houston State University', 'Stephen F. Austin State University']

        # Determine cost tier
        if institution in tier_1_flagship:
            base_tuition = 12000
            tier = "flagship"
        elif institution in tier_2_major:
            base_tuition = 11000
            tier = "major"
        elif institution in tier_3_regional:
            base_tuition = 10000
            tier = "regional"
        else:
            base_tuition = 9500
            tier = "specialized"

        # Year-specific adjustments
        year_adjustments = {
            2021: {
                "tuition_multiplier": 1.0,
                "pell_grant_max": 6495,
                "federal_loan_rate": 0.45,  # 45% of students take federal loans
                "median_debt": 25000
            },
            2022: {
                "tuition_multiplier": 1.03,
                "pell_grant_max": 6895,
                "federal_loan_rate": 0.47,
                "median_debt": 26500
            },
            2023: {
                "tuition_multiplier": 1.06,
                "pell_grant_max": 7395,
                "federal_loan_rate": 0.48,
                "median_debt": 27500
            },
            2024: {
                "tuition_multiplier": 1.09,
                "pell_grant_max": 7395,
                "federal_loan_rate": 0.46,
                "median_debt": 28000
            },
            2025: {
                "tuition_multiplier": 1.12,
                "pell_grant_max": 7395,
                "federal_loan_rate": 0.45,
                "median_debt": 28500
            }
        }

        year_data = year_adjustments.get(year, year_adjustments[2023])

        tuition = int(base_tuition * year_data['tuition_multiplier'])
        # Assume Pell covers ~40% of students at ~40% of tuition
        net_price = tuition - (year_data['pell_grant_max'] * 0.4)

        return {
            "year": year,
            "institution": institution,
            "source": "Hardcoded Fallback",
            "tier": tier,
            "tuition_in_state": tuition,
            "tuition_out_of_state": int(tuition * 2.5),  # Out-of-state typically 2-3x
            "avg_net_price": int(net_price),
            "annual_cost_of_attendance": int(tuition * 1.5),  # Includes room, board, etc.
            "pell_grant_rate": 0.40,  # 40% receive Pell grants
            "federal_loan_rate": year_data['federal_loan_rate'],
            "median_debt": year_data['median_debt'],
            "pell_grant_max": year_data['pell_grant_max']
        }

    def get_financial_data(
        self,
        institution: str,
        year: int,
        use_cache: bool = True
    ) -> Dict[str, Any]:
        """
        Get financial aid data with automatic fallback

        Convenience method that wraps get_data() with financial-specific parameters

        Args:
            institution: Institution name
            year: Year to fetch data for
            use_cache: Whether to use cached data

        Returns:
            Dictionary with financial aid and cost data
        """
        return self.get_data(use_cache=use_cache, institution=institution, year=year)


if __name__ == "__main__":
    import json
    print("🧪 Testing College Scorecard API Fetcher")
    print("=" * 50)

    fetcher = CollegeScorecardFetcher()

    # Test for Texas A&M
    institution = "Texas A&M University"
    test_year = 2023
    print(f"\n📊 Fetching data for {institution} ({test_year})...")

    try:
        data = fetcher.get_financial_data(institution, test_year)
        print("\n✅ Success! Financial Aid Data:")
        print(json.dumps(data, indent=2, default=str))
    except Exception as e:
        print(f"\n❌ Error: {e}")

    # Test cache
    print("\n\n🗂️  Testing cache...")
    cached_data = fetcher.get_financial_data(institution, test_year)
    print(f"Source: {cached_data.get('source')}")
