#!/usr/bin/env python3
"""
Job Market Sub-Agent
Analyzes job market conditions using real-time FRED and BLS data
"""

import pandas as pd
import anthropic
import os
import json
import sys
from pathlib import Path
from typing import Dict, Any
from dotenv import load_dotenv
from base_agent import BaseSubAgent

# Add data_fetchers to path
sys.path.insert(0, str(Path(__file__).parent / "data_fetchers"))

# Import data fetchers
try:
    from fred_fetcher import FREDFetcher
    from bls_fetcher import BLSFetcher
    FETCHERS_AVAILABLE = True
except ImportError as e:
    print(f"⚠️  Job market data fetchers not available: {e}")
    FETCHERS_AVAILABLE = False

load_dotenv()


class JobsMarketAnalyzer(BaseSubAgent):
    """
    Analyzes job market conditions and their impact on enrollment

    Data Sources (with automatic fallback):
    1. FRED API: National & state unemployment rates
    2. BLS API: Employment statistics, industry data
    3. Fallback: Hardcoded job market estimates
    """

    def __init__(self, use_real_data: bool = True):
        """
        Initialize Job Market Analyzer

        Args:
            use_real_data: If True, attempts to use real API data with fallback.
                          If False, uses only hardcoded data.
        """
        super().__init__("JobsMarket")

        self.client = anthropic.Anthropic(api_key=os.getenv('ANTHROPIC_API_KEY'))
        self.model = "claude-sonnet-4-5-20250929"

        # Initialize data fetchers
        self.use_real_data = use_real_data and FETCHERS_AVAILABLE
        if self.use_real_data:
            try:
                self.fred_fetcher = FREDFetcher()
                self.bls_fetcher = BLSFetcher()
                self.logger.info("✅ Real-world job market data fetchers initialized (FRED + BLS)")
            except Exception as e:
                self.logger.warning(f"Failed to initialize data fetchers: {e}")
                self.use_real_data = False
        else:
            self.logger.info("Using hardcoded job market data only")

    def load_job_market_data(self, year: int, state: str = "Texas") -> Dict[str, Any]:
        """
        Load job market data for specific year

        Args:
            year: Year to load data for
            state: State to get data for

        Returns:
            Dictionary with job market data
        """
        if self.use_real_data:
            try:
                # Fetch from FRED
                fred_data = self.fred_fetcher.get_economic_data(year, state)

                # Fetch from BLS
                bls_data = self.bls_fetcher.get_employment_data(year, state)

                # Combine data sources
                job_data = {
                    "year": year,
                    "state": state,
                    "data_source": "FRED & BLS APIs",
                    "unemployment_rate": fred_data.get("unemployment_rate") or bls_data.get("unemployment_rate"),
                    "national_unemployment": fred_data.get("unemployment_rate"),
                    "state_unemployment": bls_data.get("unemployment_rate"),
                    "gdp_growth": fred_data.get("gdp_growth"),
                    "cpi_index": bls_data.get("cpi_all_items"),
                    "cpi_education": bls_data.get("cpi_education")
                }

                self.logger.info(f"✅ Loaded real job market data for {year}: unemployment={job_data['unemployment_rate']}%")
                return job_data

            except Exception as e:
                self.logger.warning(f"Failed to load real data: {e}, using fallback")

        # Fallback data
        return {
            "year": year,
            "state": state,
            "data_source": "Fallback - No API data available",
            "note": "Please analyze based on general economic conditions"
        }

    def analyze_with_llm(self, job_data: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Use LLM to analyze job market data

        Args:
            job_data: Job market data dictionary
            context: Analysis context

        Returns:
            LLM analysis results
        """
        # Build prompt based on available data
        if job_data.get('data_source') and 'API' in job_data.get('data_source', ''):
            # We have real data
            prompt = f"""
Analyze job market conditions for {context.get('state', 'Texas')} in {context['year']} using REAL data:

DATA SOURCE: {job_data.get('data_source')}

REAL JOB MARKET METRICS:
- Unemployment Rate: {job_data.get('unemployment_rate', 'N/A')}%
- National Unemployment: {job_data.get('national_unemployment', 'N/A')}%
- State Unemployment: {job_data.get('state_unemployment', 'N/A')}%
- GDP Growth: {job_data.get('gdp_growth', 'N/A')}%
- CPI Index: {job_data.get('cpi_index', 'N/A')}
- CPI Education: {job_data.get('cpi_education', 'N/A')}

Based on this REAL data, analyze:
1. Overall job market condition (improving/stable/declining)
2. How this impacts university enrollment decisions
3. Your confidence in this assessment
"""
        else:
            # Fallback - let LLM use its knowledge
            prompt = f"""
Analyze job market conditions for {context.get('state', 'Texas')} in {context['year']}:

Note: Real-time job market data is not available. Please analyze based on general economic conditions.

STATE: {context.get('state', 'Texas')}
YEAR: {context['year']}

Consider factors like:
- Typical employment trends for this period
- Regional economic conditions
- Industry growth patterns
- Graduate employment prospects

Analyze how job market conditions impact university enrollment decisions.
"""

        prompt += """
Provide analysis as JSON:
{{
    "market_condition": "improving|stable|declining",
    "trend_description": "<brief description>",
    "enrollment_impact": "positive|negative|neutral",
    "enrollment_reasoning": "<why this affects enrollment>",
    "key_factors": ["factor1", "factor2", "factor3"],
    "confidence": <0.0-1.0>
}}
"""

        response = self.client.messages.create(
            model=self.model,
            max_tokens=800,
            temperature=0.3,
            system="You are a labor market economist analyzing job market data for education enrollment forecasting.",
            messages=[{"role": "user", "content": prompt}]
        )

        # Parse JSON response
        response_text = response.content[0].text
        json_start = response_text.find('{')
        json_end = response_text.rfind('}') + 1

        if json_start != -1 and json_end > json_start:
            analysis = json.loads(response_text[json_start:json_end])
            return analysis
        else:
            raise ValueError("Failed to parse LLM response")

    def analyze(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Analyze job market conditions

        Args:
            context: {
                'institution': str,
                'year': int,
                'state': str
            }

        Returns:
            Standardized analysis output
        """
        year = context['year']
        state = context.get('state', 'Texas')

        # Load job market data
        job_data = self.load_job_market_data(year, state)

        # Analyze with LLM
        llm_analysis = self.analyze_with_llm(job_data, context)

        # Build standardized output
        output = {
            'agent_name': self.name,
            'data_source': job_data.get('data_source', 'Unknown'),
            'summary': f"Job market analysis for {year}: {llm_analysis['trend_description']}",
            'enrollment_impact': llm_analysis['enrollment_impact'],
            'confidence': llm_analysis['confidence'],
            'metrics': {
                'market_condition': llm_analysis['market_condition'],
                'unemployment_rate': job_data.get('unemployment_rate'),
                'gdp_growth': job_data.get('gdp_growth'),
                'key_factors': llm_analysis['key_factors']
            },
            'raw_data': {
                'year': year,
                'state': state,
                'reasoning': llm_analysis['enrollment_reasoning']
            }
        }

        return output

    def _create_default_output(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Create default output when data is unavailable

        Args:
            context: Analysis context

        Returns:
            Default output
        """
        return {
            'agent_name': self.name,
            'summary': f"Insufficient job market data for {context['year']}",
            'enrollment_impact': 'neutral',
            'confidence': 0.3,
            'metrics': {
                'market_condition': 'unknown',
                'total_sources': 0
            },
            'raw_data': {}
        }


if __name__ == "__main__":
    # Test the agent
    agent = JobsMarketAnalyzer()

    context = {
        'institution': 'Texas A&M University',
        'year': 2023,
        'state': 'Texas'
    }

    result = agent.run(context)
    print(json.dumps(result, indent=2))
