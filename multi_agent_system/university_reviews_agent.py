#!/usr/bin/env python3
"""
University Reviews Analyser Sub-Agent
Analyzes university reputation, rankings, and public perception
Now uses real College Scorecard data for reputation metrics
"""

import anthropic
import os
import json
import sys
import pandas as pd
from pathlib import Path
from typing import Dict, Any
from dotenv import load_dotenv
from base_agent import BaseSubAgent

# Add data_fetchers to path
sys.path.insert(0, str(Path(__file__).parent / "data_fetchers"))

# Import the University Reviews Fetcher
try:
    from university_reviews_fetcher import UniversityReviewsFetcher
    FETCHER_AVAILABLE = True
except ImportError as e:
    print(f"⚠️  University Reviews fetcher not available: {e}")
    FETCHER_AVAILABLE = False

load_dotenv()


class UniversityReviewsAnalyser(BaseSubAgent):
    """
    Analyzes university reputation and reviews impact on enrollment

    Data Sources (with automatic fallback):
    1. College Scorecard API: Graduation rates, retention, earnings, debt
    2. IPEDS via Urban Institute: Additional institutional data
    3. Fallback: Tier-based reputation estimates
    """

    def __init__(self, use_real_data: bool = True):
        """
        Initialize University Reviews Analyser Sub-Agent

        Args:
            use_real_data: If True, attempts to use real API data with fallback.
                          If False, uses only hardcoded data.
        """
        super().__init__("UniversityReviews")

        self.client = anthropic.Anthropic(api_key=os.getenv('ANTHROPIC_API_KEY'))
        self.model = "claude-sonnet-4-5-20250929"

        # Initialize data fetcher
        self.use_real_data = use_real_data and FETCHER_AVAILABLE
        self.reviews_fetcher = None

        if self.use_real_data:
            try:
                self.reviews_fetcher = UniversityReviewsFetcher()
                self.logger.info("✅ College Scorecard API fetcher initialized")
            except Exception as e:
                self.logger.warning(f"Failed to initialize reviews fetcher: {e}")
                self.use_real_data = False
        else:
            self.logger.info("Using hardcoded reputation data only")

    def get_university_reputation_context(self, institution: str, year: int) -> Dict[str, Any]:
        """
        Get university reputation and review context
        Fetches real data from College Scorecard API when available
        """

        if self.use_real_data and self.reviews_fetcher:
            try:
                # Fetch real data from College Scorecard
                data = self.reviews_fetcher.fetch_university_quality_metrics(institution, year)

                if data.get('success'):
                    self.logger.info(f"✅ Using real College Scorecard data for {institution}")

                    # Return all the real metrics for LLM to analyze
                    return {
                        "institution": institution,
                        "year": year,
                        "data_source": data.get('source', 'Unknown'),
                        "metrics": data.get('metrics', {}),
                        "reputation_score": data.get('reputation_score'),
                        "tier": data.get('tier'),
                        "tier_name": data.get('tier_name'),
                        "location": data.get('location'),
                        "website": data.get('website')
                    }
            except Exception as e:
                self.logger.warning(f"Failed to fetch real data: {e}, using fallback")

        # Minimal fallback - let LLM work with what it knows about the institution
        self.logger.info(f"Using fallback mode for {institution}")
        return {
            "institution": institution,
            "year": year,
            "data_source": "Fallback - No API data available",
            "note": "Please analyze based on general knowledge of this institution"
        }

    def analyze_with_llm(self, reputation_data: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
        """Use LLM to analyze reputation impact on enrollment"""

        # Build prompt based on available data
        if reputation_data.get('data_source') and 'API' in reputation_data.get('data_source', ''):
            # We have real data from College Scorecard
            metrics = reputation_data.get('metrics', {})
            prompt = f"""
Analyze university reputation for {context['institution']} in {context['year']} using REAL College Scorecard data:

DATA SOURCE: {reputation_data.get('data_source')}

REAL METRICS:
- Graduation Rate (4-year): {metrics.get('graduation_rate_4yr', 'N/A')}
- Retention Rate: {metrics.get('retention_rate', 'N/A')}
- Median Earnings (10 years): ${metrics.get('median_earnings_10yr', 'N/A'):,} if metrics.get('median_earnings_10yr') else 'N/A'
- Median Debt: ${metrics.get('median_debt', 'N/A'):,} if metrics.get('median_debt') else 'N/A'
- Admission Rate: {metrics.get('admission_rate', 'N/A')}
- Student Size: {metrics.get('student_size', 'N/A'):,} if metrics.get('student_size') else 'N/A'
- Reputation Score (computed): {reputation_data.get('reputation_score', 'N/A')}
- Tier Classification: {reputation_data.get('tier_name', 'N/A')}

YEAR CONTEXT: {context['year']}

Based on these REAL metrics, analyze how reputation affects enrollment for this institution.
"""
        else:
            # Fallback - let LLM use its knowledge
            prompt = f"""
Analyze university reputation for {context['institution']} in {context['year']}:

Note: Real-time API data is not available. Please analyze based on your knowledge of this institution.

INSTITUTION: {context['institution']}
YEAR: {context['year']}

Consider factors like:
- Historical reputation and ranking
- Regional importance
- Program strengths
- Likely student satisfaction
- Post-graduation outcomes

Analyze how reputation affects enrollment for this institution.
"""

        prompt += """
Provide analysis as JSON:
{{
    "reputation_outlook": "strong|moderate|weak|improving|declining",
    "outlook_description": "<1 sentence>",
    "enrollment_impact": "positive|negative|neutral",
    "impact_reasoning": "<brief explanation>",
    "key_factors": ["factor1", "factor2", "factor3"],
    "confidence": <0.0-1.0>
}}
"""

        response = self.client.messages.create(
            model=self.model,
            max_tokens=800,
            temperature=0.3,
            system="You are a higher education analyst specializing in university reputation and enrollment marketing.",
            messages=[{"role": "user", "content": prompt}]
        )

        response_text = response.content[0].text
        json_start = response_text.find('{')
        json_end = response_text.rfind('}') + 1

        if json_start != -1 and json_end > json_start:
            return json.loads(response_text[json_start:json_end])
        else:
            raise ValueError("Failed to parse LLM response")

    def analyze(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze university reputation and impact on enrollment"""

        institution = context['institution']
        year = context['year']

        reputation_data = self.get_university_reputation_context(institution, year)
        llm_analysis = self.analyze_with_llm(reputation_data, context)

        return {
            'agent_name': self.name,
            'summary': f"Reputation analysis for {institution}: {llm_analysis['outlook_description']}",
            'enrollment_impact': llm_analysis['enrollment_impact'],
            'confidence': llm_analysis['confidence'],
            'metrics': {
                'reputation_outlook': llm_analysis['reputation_outlook'],
                'tier': reputation_data['tier'],
                'reputation': reputation_data['reputation'],
                'competitiveness': reputation_data['competitiveness'],
                'reputation_trend': reputation_data['reputation_trend'],
                'key_factors': llm_analysis['key_factors']
            },
            'raw_data': {
                'year': year,
                'reasoning': llm_analysis['impact_reasoning'],
                'full_reputation_data': reputation_data
            }
        }


if __name__ == "__main__":
    print("🧪 Testing University Reviews Analyser Sub-Agent")
    print("=" * 50)

    agent = UniversityReviewsAnalyser()

    context = {
        'institution': 'Texas A&M University',
        'year': 2023,
        'state': 'Texas'
    }

    try:
        result = agent.run(context)
        print("\n✅ Analysis Result:")
        print(json.dumps(result, indent=2))
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
