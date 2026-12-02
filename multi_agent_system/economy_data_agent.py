#!/usr/bin/env python3
"""
Economy Data Analyser Sub-Agent
Analyzes economic indicators and their impact on university enrollment

Now with real-world API integration:
- FRED API: GDP, unemployment, inflation
- BLS API: Employment data, CPI
- Texas Workforce Commission: Texas-specific labor data
"""

import anthropic
import os
import json
import sys
from pathlib import Path
from typing import Dict, Any, Optional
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
    print(f"⚠️  Data fetchers not available: {e}")
    FETCHERS_AVAILABLE = False

load_dotenv()


class EconomyDataAnalyser(BaseSubAgent):
    """
    Analyzes economic indicators affecting enrollment decisions

    Economic factors: GDP, unemployment, inflation, student debt, tuition costs

    Data Sources (with automatic fallback):
    1. FRED API: GDP growth, inflation, national/state unemployment
    2. BLS API: Employment statistics, CPI
    3. Fallback: Hardcoded historical data (2021-2025)
    """

    def __init__(self, use_real_data: bool = True):
        """
        Initialize Economy Data Analyser Sub-Agent

        Args:
            use_real_data: If True, attempts to use real API data with fallback.
                          If False, uses only hardcoded data.
        """
        super().__init__("EconomyData")

        self.client = anthropic.Anthropic(api_key=os.getenv('ANTHROPIC_API_KEY'))
        self.model = "claude-sonnet-4-5-20250929"

        # Initialize data fetchers
        self.use_real_data = use_real_data and FETCHERS_AVAILABLE
        if self.use_real_data:
            try:
                self.fred_fetcher = FREDFetcher()
                self.bls_fetcher = BLSFetcher()
                self.logger.info("✅ Real-world data fetchers initialized (FRED + BLS)")
            except Exception as e:
                self.logger.warning(f"Failed to initialize data fetchers: {e}")
                self.use_real_data = False
        else:
            self.logger.info("Using hardcoded data only")

    def get_economic_context(self, year: int, state: str = "Texas") -> Dict[str, Any]:
        """
        Get economic context for the year

        Strategy:
        1. Try to fetch from FRED API (GDP, inflation, unemployment)
        2. Supplement with BLS API (CPI, employment data)
        3. Merge results intelligently
        4. Fall back to hardcoded data if APIs fail

        Args:
            year: Year to get data for
            state: State name (default: Texas)

        Returns:
            Dictionary with economic indicators
        """
        if self.use_real_data:
            try:
                return self._get_real_economic_data(year, state)
            except Exception as e:
                self.logger.warning(f"Failed to get real data, using fallback: {e}")
                return self._get_hardcoded_data(year, state)
        else:
            return self._get_hardcoded_data(year, state)

    def _get_real_economic_data(self, year: int, state: str = "Texas") -> Dict[str, Any]:
        """
        Fetch and merge data from multiple APIs

        Args:
            year: Year to fetch data for
            state: State name

        Returns:
            Merged economic data from APIs

        Raises:
            Exception: If all API calls fail
        """
        self.logger.info(f"Fetching real economic data for {year}, {state}")

        # Fetch from multiple sources
        fred_data = None
        bls_data = None

        # Try FRED API
        try:
            fred_data = self.fred_fetcher.get_economic_data(year, state)
            self.logger.info(f"✅ FRED data: {fred_data.get('source')}")
        except Exception as e:
            self.logger.warning(f"FRED API failed: {e}")

        # Try BLS API
        try:
            bls_data = self.bls_fetcher.get_employment_data(year, state)
            self.logger.info(f"✅ BLS data: {bls_data.get('source')}")
        except Exception as e:
            self.logger.warning(f"BLS API failed: {e}")

        # Merge data intelligently
        merged_data = self._merge_api_data(fred_data, bls_data, year, state)

        # Add derived fields
        merged_data = self._add_derived_economic_fields(merged_data)

        return merged_data

    def _merge_api_data(
        self,
        fred_data: Optional[Dict[str, Any]],
        bls_data: Optional[Dict[str, Any]],
        year: int,
        state: str
    ) -> Dict[str, Any]:
        """
        Intelligently merge data from FRED and BLS APIs

        Priority order for overlapping fields:
        1. BLS (official labor statistics) - preferred for unemployment and CPI
        2. FRED (comprehensive economic data) - used for GDP and as backup

        Args:
            fred_data: Data from FRED API
            bls_data: Data from BLS API
            year: Year
            state: State

        Returns:
            Merged dictionary
        """
        merged = {
            "year": year,
            "state": state,
            "data_sources": []
        }

        # Unemployment rate priority: BLS > FRED
        # BLS is the official source for labor statistics
        if bls_data and bls_data.get('unemployment_rate'):
            merged['unemployment_rate'] = bls_data['unemployment_rate']
            merged['data_sources'].append(f"unemployment: BLS ({bls_data.get('source')})")
        elif fred_data and fred_data.get('unemployment_rate'):
            merged['unemployment_rate'] = fred_data['unemployment_rate']
            merged['data_sources'].append(f"unemployment: FRED ({fred_data.get('source')})")

        # GDP growth: FRED only
        if fred_data and fred_data.get('gdp_growth'):
            merged['gdp_growth'] = fred_data['gdp_growth']
            merged['data_sources'].append(f"GDP: FRED ({fred_data.get('source')})")

        # Inflation rate: BLS CPI preferred, then FRED
        if bls_data and bls_data.get('inflation_rate'):
            merged['inflation_rate'] = bls_data['inflation_rate']
            merged['data_sources'].append(f"inflation: BLS ({bls_data.get('source')})")
        elif fred_data and fred_data.get('inflation_rate'):
            merged['inflation_rate'] = fred_data['inflation_rate']
            merged['data_sources'].append(f"inflation: FRED ({fred_data.get('source')})")

        # Student loan rate: FRED only
        if fred_data and fred_data.get('student_loan_rate'):
            merged['student_loan_rate'] = fred_data['student_loan_rate']

        # CPI data: BLS
        if bls_data:
            if bls_data.get('cpi_all_items'):
                merged['cpi_all_items'] = bls_data['cpi_all_items']
            if bls_data.get('cpi_education'):
                merged['cpi_education'] = bls_data['cpi_education']

        # Store raw data for debugging
        merged['raw_api_data'] = {
            'fred': fred_data,
            'bls': bls_data
        }

        return merged

    def _add_derived_economic_fields(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Add LLM-derived fields based on economic indicators

        Uses Claude to autonomously analyze economic data and provide
        qualitative assessments without prescribed thresholds.

        Args:
            data: Economic data dictionary

        Returns:
            Data with LLM-analyzed derived fields
        """
        unemployment = data.get('unemployment_rate')
        inflation = data.get('inflation_rate')
        gdp_growth = data.get('gdp_growth')
        student_loan_rate = data.get('student_loan_rate')
        year = data.get('year')

        # Build indicator summary
        indicators = []
        if gdp_growth is not None:
            indicators.append(f"- GDP Growth: {gdp_growth}%")
        if unemployment is not None:
            indicators.append(f"- Unemployment Rate: {unemployment}%")
        if inflation is not None:
            indicators.append(f"- Inflation Rate (Year-over-Year): {inflation}%")
        if student_loan_rate is not None:
            indicators.append(f"- Student Loan Interest Rate: {student_loan_rate}%")

        indicators_text = "\n".join(indicators) if indicators else "Limited economic data available"

        # Use LLM for autonomous analysis
        prompt = f"""You are an economist analyzing economic conditions for year {year}.

ECONOMIC INDICATORS:
{indicators_text}

Based on your expertise in macroeconomics and knowledge of historical economic trends, provide your professional assessment of:

1. Overall economic condition (e.g., strong_growth, stable, high_inflation, recession, recovery, etc.)
2. Brief description of the economic state
3. Level of student debt concern for prospective college students
4. Tuition affordability assessment

Provide your assessment as JSON (use your professional judgment, no predefined rules):
{{
    "economic_condition": "<your assessment>",
    "description": "<one sentence>",
    "student_debt_concern": "<very_high|high|moderate|low>",
    "tuition_affordability": "<difficult|challenging|moderate|affordable>"
}}"""

        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=300,
                temperature=0.2,
                system="You are a professional economist with expertise in higher education economics. Provide concise, data-driven assessments based on economic theory and historical context.",
                messages=[{"role": "user", "content": prompt}]
            )

            response_text = response.content[0].text
            json_start = response_text.find('{')
            json_end = response_text.rfind('}') + 1

            if json_start != -1 and json_end > json_start:
                llm_assessment = json.loads(response_text[json_start:json_end])
                data['economic_condition'] = llm_assessment.get('economic_condition', 'stable')
                data['description'] = llm_assessment.get('description', 'Economic conditions assessed')
                data['student_debt_concern'] = llm_assessment.get('student_debt_concern', 'moderate')
                data['tuition_affordability'] = llm_assessment.get('tuition_affordability', 'moderate')
                self.logger.info(f"✅ LLM economic assessment: {llm_assessment.get('economic_condition')}")
            else:
                self.logger.warning("Failed to parse LLM assessment, using simple defaults")
                self._add_simple_defaults(data, unemployment, inflation, gdp_growth)

        except Exception as e:
            self.logger.warning(f"LLM assessment failed: {e}, using simple defaults")
            self._add_simple_defaults(data, unemployment, inflation, gdp_growth)

        return data

    def _add_simple_defaults(
        self,
        data: Dict[str, Any],
        unemployment: Optional[float],
        inflation: Optional[float],
        gdp_growth: Optional[float]
    ) -> None:
        """
        Simple fallback defaults if LLM analysis fails

        Args:
            data: Dictionary to update
            unemployment: Unemployment rate
            inflation: Inflation rate
            gdp_growth: GDP growth rate
        """
        data['economic_condition'] = 'stable'
        data['description'] = 'Economic conditions assessed'
        data['student_debt_concern'] = 'moderate'
        data['tuition_affordability'] = 'moderate'

    def _get_hardcoded_data(self, year: int, state: str = "Texas") -> Dict[str, Any]:
        """
        Get hardcoded fallback data

        Args:
            year: Year to get data for
            state: State name

        Returns:
            Hardcoded economic data
        """
        economic_data = {
            2021: {
                "gdp_growth": 5.7,
                "unemployment_rate": 5.5,
                "inflation_rate": 4.7,
                "economic_condition": "post_covid_recovery",
                "student_debt_concern": "high",
                "tuition_affordability": "challenging",
                "description": "Post-COVID recovery, high inflation beginning, job market improving"
            },
            2022: {
                "gdp_growth": 2.1,
                "unemployment_rate": 4.1,
                "inflation_rate": 8.0,
                "economic_condition": "high_inflation",
                "student_debt_concern": "very_high",
                "tuition_affordability": "difficult",
                "description": "High inflation, rising interest rates, strong job market"
            },
            2023: {
                "gdp_growth": 2.5,
                "unemployment_rate": 3.8,
                "inflation_rate": 4.1,
                "economic_condition": "stable_with_cooling_inflation",
                "student_debt_concern": "high",
                "tuition_affordability": "moderate",
                "description": "Inflation cooling, low unemployment, economic stability"
            },
            2024: {
                "gdp_growth": 2.8,
                "unemployment_rate": 4.0,
                "inflation_rate": 3.4,
                "economic_condition": "stable_growth",
                "student_debt_concern": "high",
                "tuition_affordability": "moderate",
                "description": "Continued stability, normalized post-pandemic"
            },
            2025: {
                "gdp_growth": 2.3,
                "unemployment_rate": 4.2,
                "inflation_rate": 2.9,
                "economic_condition": "stable",
                "student_debt_concern": "moderate",
                "tuition_affordability": "moderate",
                "description": "Normal economic conditions"
            }
        }

        if year in economic_data:
            data = economic_data[year].copy()
        else:
            self.logger.warning(f"No economic data for {year}, using defaults")
            data = {
                "gdp_growth": 2.5,
                "unemployment_rate": 4.0,
                "inflation_rate": 3.0,
                "economic_condition": "stable",
                "student_debt_concern": "moderate",
                "tuition_affordability": "moderate",
                "description": "Assumed normal economic conditions"
            }

        data["year"] = year
        data["state"] = state
        data["data_sources"] = ["Hardcoded Fallback"]

        return data

    def analyze_with_llm(self, economic_data: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
        """Use LLM to analyze economic impact on enrollment"""

        prompt = f"""
Analyze economic conditions for {context['state']} in {context['year']} and their impact on university enrollment at {context['institution']}:

ECONOMIC INDICATORS:
- GDP Growth: {economic_data['gdp_growth']}%
- Unemployment Rate: {economic_data['unemployment_rate']}%
- Inflation Rate: {economic_data['inflation_rate']}%
- Economic Condition: {economic_data['economic_condition']}
- Student Debt Concern: {economic_data['student_debt_concern']}
- Tuition Affordability: {economic_data['tuition_affordability']}
- Context: {economic_data['description']}

KEY ECONOMIC RELATIONSHIPS TO ENROLLMENT:
1. **Low Unemployment (Strong Job Market)**: Mixed impact
   - Negative: Opportunity cost of school increases (can work instead)
   - Positive: Can afford tuition, part-time jobs available

2. **High Unemployment (Weak Job Market)**: Mixed impact
   - Positive: Return to school to upskill/reskill
   - Negative: Can't afford tuition without income

3. **High Inflation**: Generally negative
   - Tuition and living costs rise faster than aid
   - May push students to delay or choose community college

4. **Student Debt Concerns**: Negative
   - Reduces willingness to take on debt
   - May defer enrollment or choose cheaper options

Provide your analysis as JSON:
{{
    "economic_outlook": "favorable|neutral|unfavorable",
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
            system="You are an economist specializing in higher education economics and enrollment trends.",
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
        """Analyze economic indicators and impact on enrollment"""

        year = context['year']
        state = context.get('state', 'Texas')

        economic_data = self.get_economic_context(year, state)
        llm_analysis = self.analyze_with_llm(economic_data, context)

        return {
            'agent_name': self.name,
            'summary': f"Economic analysis for {year}: {llm_analysis['outlook_description']}",
            'enrollment_impact': llm_analysis['enrollment_impact'],
            'confidence': llm_analysis['confidence'],
            'metrics': {
                'economic_outlook': llm_analysis['economic_outlook'],
                'gdp_growth': economic_data['gdp_growth'],
                'unemployment_rate': economic_data['unemployment_rate'],
                'inflation_rate': economic_data['inflation_rate'],
                'key_factors': llm_analysis['key_factors']
            },
            'raw_data': {
                'year': year,
                'reasoning': llm_analysis['impact_reasoning'],
                'full_economic_data': economic_data
            }
        }


if __name__ == "__main__":
    print("🧪 Testing Economy Data Analyser Sub-Agent")
    print("=" * 50)

    agent = EconomyDataAnalyser()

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
