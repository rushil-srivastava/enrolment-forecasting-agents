"""
University Reviews Data Fetcher
Fetches real university quality and review data from multiple sources.
"""

import os
import requests
from typing import Dict, Optional, List, Any
import logging
from datetime import datetime
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class UniversityReviewsFetcher:
    """Fetches university quality and review-related data from multiple sources."""

    def __init__(self):
        self.scorecard_api_key = os.getenv('COLLEGE_SCORECARD_API_KEY')
        self.scorecard_base_url = "https://api.data.gov/ed/collegescorecard/v1/schools"
        self.ipeds_base_url = "https://educationdata.urban.org/api/v1/college-university/ipeds"

        # Texas university mappings
        self.texas_universities = {
            "University of Texas at Austin": {"ipeds_id": 228778, "tier": 1, "nickname": "UT Austin"},
            "Texas A&M University": {"ipeds_id": 228723, "tier": 1, "nickname": "TAMU"},
            "University of Houston": {"ipeds_id": 225511, "tier": 2, "nickname": "UH"},
            "Texas Tech University": {"ipeds_id": 229115, "tier": 2, "nickname": "Texas Tech"},
            "University of North Texas": {"ipeds_id": 227216, "tier": 2, "nickname": "UNT"},
            "Texas State University": {"ipeds_id": 228501, "tier": 3, "nickname": "Texas State"},
            "Sam Houston State University": {"ipeds_id": 227814, "tier": 3, "nickname": "Sam Houston"},
            "Stephen F. Austin State University": {"ipeds_id": 228431, "tier": 3, "nickname": "SFA"}
        }

    def fetch_university_quality_metrics(self, institution_name: str, year: Optional[int] = None) -> Dict:
        """
        Fetch quality metrics that serve as proxy for reviews.

        Args:
            institution_name: Name of the university
            year: Year for historical data (College Scorecard typically 2-3 years behind)

        Returns:
            Dictionary containing quality metrics and computed reputation score
        """

        # Try College Scorecard API first
        scorecard_data = self._fetch_from_scorecard(institution_name, year)

        if scorecard_data and scorecard_data.get('success'):
            return scorecard_data

        # Fallback to hardcoded data if API fails
        return self._get_fallback_metrics(institution_name, year)

    def _fetch_from_scorecard(self, institution_name: str, year: Optional[int] = None) -> Dict:
        """Fetch data from College Scorecard API, with support for historical data."""

        if not self.scorecard_api_key:
            logger.warning("College Scorecard API key not found. Using fallback data.")
            return {'success': False}

        try:
            # Determine whether to use year-specific or latest data
            year_prefix = str(year) if year and year >= 2000 and year <= 2023 else 'latest'

            # Build query parameters with year-specific or latest fields
            fields = [
                'id',
                'school.name',
                'school.city',
                'school.state',
                'school.school_url',
                'school.price_calculator_url',
                # Completion rates
                f'{year_prefix}.completion.completion_rate_4yr_150nt',
                f'{year_prefix}.completion.completion_rate_less_than_4yr_150nt',
                # Retention (may not be available for all years)
                f'{year_prefix}.student.retention_rate.four_year.full_time',
                f'{year_prefix}.student.retention_rate.lt_four_year.full_time',
                # Earnings (available from ~2007 onwards)
                f'{year_prefix}.earnings.10_yrs_after_entry.median',
                f'{year_prefix}.earnings.6_yrs_after_entry.median',
                # Debt and repayment
                f'{year_prefix}.aid.median_debt.completers.overall',
                f'{year_prefix}.repayment.3_yr_repayment_rate',
                f'{year_prefix}.repayment.5_yr_repayment_rate',
                # Admissions
                f'{year_prefix}.admissions.admission_rate.overall',
                f'{year_prefix}.admissions.sat_scores.average.overall',
                f'{year_prefix}.admissions.act_scores.midpoint.cumulative',
                # Student body
                f'{year_prefix}.student.size',
                f'{year_prefix}.student.grad_students',
                # Faculty
                f'{year_prefix}.faculty.salary',
                f'{year_prefix}.academics.program_percentage.business_marketing',
                f'{year_prefix}.academics.program_percentage.computer',
                f'{year_prefix}.academics.program_percentage.engineering',
                f'{year_prefix}.academics.program_percentage.health'
            ]

            params = {
                'api_key': self.scorecard_api_key,
                'school.name': institution_name,
                '_per_page': 5,
                'fields': ','.join(fields)
            }

            response = requests.get(self.scorecard_base_url, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()

            if data['results'] and len(data['results']) > 0:
                school = data['results'][0]

                # Extract and clean metrics (College Scorecard returns flat keys, not nested)
                # Use the same prefix (year or 'latest') that we requested
                metrics = {
                    'graduation_rate_4yr': school.get(f'{year_prefix}.completion.completion_rate_4yr_150nt'),
                    'graduation_rate_2yr': school.get(f'{year_prefix}.completion.completion_rate_less_than_4yr_150nt'),
                    'retention_rate': school.get(f'{year_prefix}.student.retention_rate.four_year.full_time') or \
                                    school.get(f'{year_prefix}.student.retention_rate.lt_four_year.full_time'),
                    'median_earnings_10yr': school.get(f'{year_prefix}.earnings.10_yrs_after_entry.median'),
                    'median_earnings_6yr': school.get(f'{year_prefix}.earnings.6_yrs_after_entry.median'),
                    'median_debt': school.get(f'{year_prefix}.aid.median_debt.completers.overall'),
                    'repayment_rate_3yr': school.get(f'{year_prefix}.repayment.3_yr_repayment_rate'),
                    'admission_rate': school.get(f'{year_prefix}.admissions.admission_rate.overall'),
                    'sat_average': school.get(f'{year_prefix}.admissions.sat_scores.average.overall'),
                    'act_midpoint': school.get(f'{year_prefix}.admissions.act_scores.midpoint.cumulative'),
                    'student_size': school.get(f'{year_prefix}.student.size'),
                    'faculty_salary': school.get(f'{year_prefix}.faculty.salary'),
                    'stem_percentage': (
                        (school.get(f'{year_prefix}.academics.program_percentage.computer', 0) or 0) +
                        (school.get(f'{year_prefix}.academics.program_percentage.engineering', 0) or 0)
                    )
                }

                # Calculate reputation score
                reputation_score = self._calculate_reputation_score(metrics)
                tier = self._determine_tier(reputation_score, institution_name)

                return {
                    'success': True,
                    'source': 'College Scorecard API',
                    'institution': school.get('school.name', institution_name),
                    'location': f"{school.get('school.city', '')}, {school.get('school.state', '')}",
                    'website': school.get('school.school_url', ''),
                    'metrics': metrics,
                    'reputation_score': reputation_score,
                    'tier': tier,
                    'tier_name': self._get_tier_name(tier),
                    'data_year': year if year else 'latest available (typically 2-3 years behind current)',
                    'year_requested': year,
                    'fetched_at': datetime.now().isoformat()
                }

            else:
                logger.warning(f"No results found for {institution_name}")
                return {'success': False}

        except requests.exceptions.RequestException as e:
            logger.error(f"API request failed: {e}")
            return {'success': False}
        except Exception as e:
            logger.error(f"Error processing College Scorecard data: {e}")
            return {'success': False}

    def _safe_get(self, data: Dict, path: str, default: Any = None) -> Any:
        """Safely get nested dictionary values."""
        keys = path.split('.')
        value = data

        for key in keys:
            if isinstance(value, dict):
                value = value.get(key)
                if value is None:
                    return default
            else:
                return default

        return value if value is not None else default

    def _calculate_reputation_score(self, metrics: Dict) -> float:
        """
        Calculate composite reputation score from available metrics.
        Score ranges from 0-100.
        """
        score_components = []

        # Graduation rate (0-100 scale)
        if metrics.get('graduation_rate_4yr') is not None:
            grad_score = metrics['graduation_rate_4yr'] * 100
            score_components.append(('graduation', grad_score, 0.25))
        elif metrics.get('graduation_rate_2yr') is not None:
            grad_score = metrics['graduation_rate_2yr'] * 100
            score_components.append(('graduation', grad_score, 0.20))

        # Retention rate (0-100 scale)
        if metrics.get('retention_rate') is not None:
            retention_score = metrics['retention_rate'] * 100
            score_components.append(('retention', retention_score, 0.20))

        # Earnings (normalize to 0-100 scale, $100k+ = 100)
        if metrics.get('median_earnings_10yr') is not None:
            earnings_score = min(metrics['median_earnings_10yr'] / 1000, 100)
            score_components.append(('earnings', earnings_score, 0.20))
        elif metrics.get('median_earnings_6yr') is not None:
            earnings_score = min(metrics['median_earnings_6yr'] / 800, 100)
            score_components.append(('earnings', earnings_score, 0.15))

        # Repayment rate (0-100 scale)
        if metrics.get('repayment_rate_3yr') is not None:
            repayment_score = metrics['repayment_rate_3yr'] * 100
            score_components.append(('repayment', repayment_score, 0.15))

        # Selectivity (inverse of admission rate, 0-100 scale)
        if metrics.get('admission_rate') is not None:
            selectivity_score = (1 - metrics['admission_rate']) * 100
            score_components.append(('selectivity', selectivity_score, 0.10))

        # Faculty salary (normalize to 0-100 scale, $15k/month+ = 100)
        if metrics.get('faculty_salary') is not None:
            faculty_score = min(metrics['faculty_salary'] / 15000, 1) * 100
            score_components.append(('faculty', faculty_score, 0.10))

        # Calculate weighted average
        if score_components:
            total_weight = sum(weight for _, _, weight in score_components)
            weighted_sum = sum(score * weight for _, score, weight in score_components)
            final_score = (weighted_sum / total_weight) if total_weight > 0 else 50

            # Log component scores for debugging
            logger.debug(f"Score components: {score_components}")
            logger.debug(f"Final reputation score: {final_score:.2f}")

            return round(final_score, 2)

        return 50.0  # Default middle score if no data

    def _determine_tier(self, score: float, institution_name: str) -> int:
        """Determine university tier based on reputation score and known classifications."""

        # Check if we have a known classification
        if institution_name in self.texas_universities:
            return self.texas_universities[institution_name]['tier']

        # Otherwise use score-based classification
        if score >= 75:
            return 1  # Flagship
        elif score >= 60:
            return 2  # Major
        elif score >= 45:
            return 3  # Regional
        else:
            return 4  # Specialized/Other

    def _get_tier_name(self, tier: int) -> str:
        """Get descriptive name for tier."""
        tier_names = {
            1: "Flagship",
            2: "Major Public",
            3: "Regional",
            4: "Specialized/Other"
        }
        return tier_names.get(tier, "Unknown")

    def fetch_ipeds_data(self, institution_name: str, year: int) -> Dict:
        """
        Fetch additional data from IPEDS via Urban Institute API.

        Args:
            institution_name: Name of the university
            year: Academic year for data

        Returns:
            Dictionary containing IPEDS institutional data
        """

        if institution_name not in self.texas_universities:
            logger.warning(f"IPEDS ID not found for {institution_name}")
            return {}

        ipeds_id = self.texas_universities[institution_name]['ipeds_id']

        try:
            endpoints = [
                f"/institutional-characteristics/{year}/{ipeds_id}",
                f"/fall-enrollment/{year}/{ipeds_id}",
                f"/graduation-rates/{year}/{ipeds_id}",
            ]

            combined_data = {
                'ipeds_id': ipeds_id,
                'year': year,
                'institution': institution_name
            }

            for endpoint in endpoints:
                url = f"{self.ipeds_base_url}{endpoint}"
                response = requests.get(url, timeout=10)

                if response.status_code == 200:
                    data = response.json()
                    if isinstance(data, list) and len(data) > 0:
                        combined_data.update(data[0])
                    elif isinstance(data, dict):
                        combined_data.update(data)

            return combined_data

        except Exception as e:
            logger.error(f"Error fetching IPEDS data: {e}")
            return {}

    def _get_fallback_metrics(self, institution_name: str, year: Optional[int] = None) -> Dict:
        """
        Get fallback metrics when API is unavailable.
        Based on known tier classifications and historical patterns.
        """

        if year is None:
            year = datetime.now().year

        # Default tier assignment
        tier = 4
        tier_name = "Specialized/Other"

        if institution_name in self.texas_universities:
            uni_info = self.texas_universities[institution_name]
            tier = uni_info['tier']

        # Tier-based default metrics
        tier_metrics = {
            1: {  # Flagship
                'graduation_rate_4yr': 0.82,
                'retention_rate': 0.95,
                'median_earnings_10yr': 65000,
                'admission_rate': 0.32,
                'student_size': 45000,
                'reputation_score': 85
            },
            2: {  # Major Public
                'graduation_rate_4yr': 0.65,
                'retention_rate': 0.85,
                'median_earnings_10yr': 52000,
                'admission_rate': 0.65,
                'student_size': 30000,
                'reputation_score': 65
            },
            3: {  # Regional
                'graduation_rate_4yr': 0.45,
                'retention_rate': 0.75,
                'median_earnings_10yr': 42000,
                'admission_rate': 0.82,
                'student_size': 15000,
                'reputation_score': 50
            },
            4: {  # Specialized/Other
                'graduation_rate_4yr': 0.35,
                'retention_rate': 0.65,
                'median_earnings_10yr': 35000,
                'admission_rate': 0.90,
                'student_size': 8000,
                'reputation_score': 40
            }
        }

        metrics = tier_metrics.get(tier, tier_metrics[4])

        # Adjust for year trends (slight improvements over time)
        year_adjustment = 1 + ((year - 2020) * 0.01)
        metrics['graduation_rate_4yr'] = min(metrics['graduation_rate_4yr'] * year_adjustment, 0.95)
        metrics['median_earnings_10yr'] = int(metrics['median_earnings_10yr'] * (1 + (year - 2020) * 0.02))

        return {
            'success': True,
            'source': 'Fallback Data (Hardcoded)',
            'institution': institution_name,
            'metrics': metrics,
            'reputation_score': metrics['reputation_score'],
            'tier': tier,
            'tier_name': self._get_tier_name(tier),
            'year': year,
            'note': 'Using estimated data. Set COLLEGE_SCORECARD_API_KEY for real data.'
        }

    def get_comprehensive_review(self, institution_name: str, year: Optional[int] = None) -> Dict:
        """
        Get comprehensive review combining multiple data sources.

        Args:
            institution_name: Name of the university
            year: Year for analysis (optional)

        Returns:
            Dictionary containing comprehensive review data
        """

        review_data = {
            'institution': institution_name,
            'year': year or datetime.now().year,
            'data_sources': []
        }

        # 1. Get College Scorecard data
        scorecard_data = self.fetch_university_quality_metrics(institution_name, year)
        if scorecard_data.get('success'):
            review_data['scorecard'] = scorecard_data
            review_data['data_sources'].append(scorecard_data.get('source', 'Unknown'))

        # 2. Get IPEDS data if available
        if year:
            ipeds_data = self.fetch_ipeds_data(institution_name, year)
            if ipeds_data:
                review_data['ipeds'] = ipeds_data
                review_data['data_sources'].append('IPEDS')

        # 3. Generate qualitative assessment based on metrics
        review_data['qualitative_assessment'] = self._generate_qualitative_assessment(
            scorecard_data.get('metrics', {}),
            scorecard_data.get('tier', 4)
        )

        # 4. Add comparative context
        review_data['peer_comparison'] = self._get_peer_comparison(
            institution_name,
            scorecard_data.get('tier', 4)
        )

        return review_data

    def _generate_qualitative_assessment(self, metrics: Dict, tier: int) -> Dict:
        """Generate qualitative assessment based on quantitative metrics."""

        assessment = {
            'strengths': [],
            'areas_for_improvement': [],
            'overall_rating': 'Average'
        }

        # Analyze graduation rate
        grad_rate = metrics.get('graduation_rate_4yr')
        if grad_rate is not None:
            if grad_rate > 0.7:
                assessment['strengths'].append('Strong graduation rate')
            elif grad_rate < 0.4:
                assessment['areas_for_improvement'].append('Graduation rate below national average')

        # Analyze earnings
        earnings = metrics.get('median_earnings_10yr')
        if earnings is not None:
            if earnings > 60000:
                assessment['strengths'].append('High post-graduation earnings')
            elif earnings < 40000:
                assessment['areas_for_improvement'].append('Below-average alumni earnings')

        # Analyze selectivity
        admission_rate = metrics.get('admission_rate')
        if admission_rate is not None:
            if admission_rate < 0.3:
                assessment['strengths'].append('Highly selective admissions')
            elif admission_rate > 0.8:
                assessment['areas_for_improvement'].append('Less competitive admissions')

        # Determine overall rating
        if tier == 1:
            assessment['overall_rating'] = 'Excellent'
        elif tier == 2:
            assessment['overall_rating'] = 'Good'
        elif tier == 3:
            assessment['overall_rating'] = 'Average'
        else:
            assessment['overall_rating'] = 'Developing'

        return assessment

    def _get_peer_comparison(self, institution_name: str, tier: int) -> List[str]:
        """Get list of peer institutions for comparison."""

        peers = []
        for uni_name, uni_info in self.texas_universities.items():
            if uni_info['tier'] == tier and uni_name != institution_name:
                peers.append(uni_name)

        return peers[:3]  # Return top 3 peers


if __name__ == "__main__":
    # Test the fetcher
    fetcher = UniversityReviewsFetcher()

    # Test with a Texas university
    result = fetcher.get_comprehensive_review("University of Texas at Austin", 2023)
    print(json.dumps(result, indent=2, default=str))