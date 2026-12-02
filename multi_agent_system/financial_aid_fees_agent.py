#!/usr/bin/env python3
"""
Financial Aid and Fees Data Analyser Sub-Agent
Analyzes tuition costs, financial aid availability, and affordability impact on enrollment

Now with real-world API integration:
- College Scorecard API: Tuition, financial aid, net price, debt data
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
    from college_scorecard_fetcher import CollegeScorecardFetcher
    FETCHER_AVAILABLE = True
except ImportError as e:
    print(f"⚠️  College Scorecard fetcher not available: {e}")
    FETCHER_AVAILABLE = False

load_dotenv()


class FinancialAidFeesAnalyser(BaseSubAgent):
    """
    Analyzes financial aid and tuition costs impact on enrollment

    Factors: tuition rates, financial aid availability, net price, student debt

    Data Sources (with automatic fallback):
    1. College Scorecard API: Tuition, net price, financial aid, debt data
    2. Fallback: Hardcoded historical data (2021-2025)
    """

    def __init__(self, use_real_data: bool = True):
        """
        Initialize Financial Aid and Fees Data Analyser Sub-Agent

        Args:
            use_real_data: If True, attempts to use real API data with fallback.
                          If False, uses only hardcoded data.
        """
        super().__init__("FinancialAidFees")

        self.client = anthropic.Anthropic(api_key=os.getenv('ANTHROPIC_API_KEY'))
        self.model = "claude-sonnet-4-5-20250929"

        # Initialize College Scorecard fetcher
        self.use_real_data = use_real_data and FETCHER_AVAILABLE
        if self.use_real_data:
            try:
                self.scorecard_fetcher = CollegeScorecardFetcher()
                self.logger.info("✅ College Scorecard API initialized")
            except Exception as e:
                self.logger.warning(f"Failed to initialize College Scorecard API: {e}")
                self.use_real_data = False
        else:
            self.logger.info("Using hardcoded data only")

    def get_financial_aid_context(self, institution: str, year: int) -> Dict[str, Any]:
        """
        Get financial aid and tuition context

        Strategy:
        1. Try to fetch from College Scorecard API
        2. Fall back to hardcoded data if API fails

        Args:
            institution: Institution name
            year: Academic year

        Returns:
            Dictionary with financial aid and cost data
        """
        if self.use_real_data:
            try:
                return self._get_real_financial_data(institution, year)
            except Exception as e:
                self.logger.warning(f"Failed to get real data, using fallback: {e}")
                return self._get_hardcoded_data(institution, year)
        else:
            return self._get_hardcoded_data(institution, year)

    def _get_real_financial_data(self, institution: str, year: int) -> Dict[str, Any]:
        """
        Fetch financial data from College Scorecard API

        Args:
            institution: Institution name
            year: Academic year

        Returns:
            Financial aid and cost data from API

        Raises:
            Exception: If API call fails
        """
        self.logger.info(f"Fetching real financial data for {institution} ({year})")

        # Fetch from College Scorecard API
        scorecard_data = self.scorecard_fetcher.get_financial_data(institution, year)
        self.logger.info(f"✅ College Scorecard data: {scorecard_data.get('source')}")

        # Transform API data to add derived fields
        financial_data = self._add_derived_financial_fields(scorecard_data, year)

        return financial_data

    def _add_derived_financial_fields(self, data: Dict[str, Any], year: int) -> Dict[str, Any]:
        """
        Use LLM to autonomously analyze financial data and provide assessments

        Args:
            data: Raw financial data from API
            year: Year

        Returns:
            Data with LLM-analyzed derived fields
        """
        tuition = data.get('tuition_in_state')
        net_price = data.get('avg_net_price')
        pell_rate = data.get('pell_grant_rate')
        loan_rate = data.get('federal_loan_rate')
        median_debt = data.get('median_debt')
        institution = data.get('institution')

        # Build indicator summary
        indicators = []
        if tuition is not None:
            indicators.append(f"- In-State Tuition & Fees: ${tuition:,}")
        if net_price is not None:
            indicators.append(f"- Average Net Price (after aid): ${int(net_price):,}")
        if pell_rate is not None:
            indicators.append(f"- Pell Grant Recipients: {pell_rate*100:.1f}%")
        if loan_rate is not None:
            indicators.append(f"- Federal Loan Recipients: {loan_rate*100:.1f}%")
        if median_debt is not None:
            indicators.append(f"- Median Debt at Graduation: ${int(median_debt):,}")

        indicators_text = "\n".join(indicators) if indicators else "Limited financial data available"

        # Get Pell Grant max for context
        pell_grant_max = self._get_pell_grant_max(year)

        # Use LLM for autonomous analysis
        prompt = f"""You are a higher education finance expert analyzing financial aid and affordability for {institution} in {year}.

FINANCIAL AID & COST DATA:
{indicators_text}
- Maximum Federal Pell Grant (year {year}): ${pell_grant_max:,}

Based on your expertise in college affordability and financial aid, provide your professional assessment of:

1. Overall affordability classification
2. Federal aid availability assessment
3. Brief description of the financial situation
4. Student debt concern level for prospective students

Consider national context (typical in-state tuition is $10k-$12k, net price $15k-$20k is moderate, Pell rates 20-30% is typical).

Provide your assessment as JSON (use your professional judgment, no predefined rules):
{{
    "affordability": "<affordable|moderate|challenging|difficult>",
    "federal_aid_availability": "<very_high|high|moderate|low>",
    "state_aid_availability": "<high|moderate|low>",
    "institutional_aid": "<high|moderate|low>",
    "description": "<one sentence about the financial picture>"
}}"""

        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=300,
                temperature=0.2,
                system="You are a higher education finance expert with deep knowledge of college affordability, financial aid programs, and student debt. Provide concise, data-driven assessments.",
                messages=[{"role": "user", "content": prompt}]
            )

            response_text = response.content[0].text
            json_start = response_text.find('{')
            json_end = response_text.rfind('}') + 1

            if json_start != -1 and json_end > json_start:
                llm_assessment = json.loads(response_text[json_start:json_end])
                data['affordability'] = llm_assessment.get('affordability', 'moderate')
                data['federal_aid_availability'] = llm_assessment.get('federal_aid_availability', 'moderate')
                data['state_aid_availability'] = llm_assessment.get('state_aid_availability', 'moderate')
                data['institutional_aid'] = llm_assessment.get('institutional_aid', 'moderate')
                data['description'] = llm_assessment.get('description', 'Financial data assessed')
                data['pell_grant_max'] = pell_grant_max
                self.logger.info(f"✅ LLM financial assessment: {llm_assessment.get('affordability')}")
            else:
                self.logger.warning("Failed to parse LLM assessment, using simple defaults")
                data['affordability'] = 'moderate'
                data['federal_aid_availability'] = 'moderate'
                data['state_aid_availability'] = 'moderate'
                data['institutional_aid'] = 'moderate'
                data['description'] = 'Financial data assessed'
                data['pell_grant_max'] = pell_grant_max

        except Exception as e:
            self.logger.warning(f"LLM assessment failed: {e}, using simple defaults")
            data['affordability'] = 'moderate'
            data['federal_aid_availability'] = 'moderate'
            data['state_aid_availability'] = 'moderate'
            data['institutional_aid'] = 'moderate'
            data['description'] = 'Financial data assessed'
            data['pell_grant_max'] = pell_grant_max

        # Add standard fields expected by analyzer
        data['year'] = year
        data['annual_tuition_fees'] = tuition
        data['estimated_net_price'] = int(net_price) if net_price else None

        return data

    def _get_pell_grant_max(self, year: int) -> int:
        """
        Get maximum Pell Grant for a given year

        Args:
            year: Academic year

        Returns:
            Maximum Pell Grant amount
        """
        pell_grant_by_year = {
            2021: 6495,
            2022: 6895,
            2023: 7395,
            2024: 7395,
            2025: 7395,
        }
        return pell_grant_by_year.get(year, 7395)

    def _get_hardcoded_data(self, institution: str, year: int) -> Dict[str, Any]:
        """
        Get hardcoded fallback data when API is unavailable

        Args:
            institution: Institution name
            year: Year

        Returns:
            Hardcoded financial data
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

        # Year-specific adjustments (tuition increases + policy changes)
        year_adjustments = {
            2021: {
                "tuition_multiplier": 1.0,
                "federal_aid_availability": "high",
                "state_aid_availability": "moderate",
                "institutional_aid": "moderate",
                "pell_grant_max": 6495,
                "student_loan_rate": 3.73,
                "description": "COVID relief aid available, expanded aid eligibility"
            },
            2022: {
                "tuition_multiplier": 1.03,
                "federal_aid_availability": "high",
                "state_aid_availability": "moderate",
                "institutional_aid": "moderate",
                "pell_grant_max": 6895,
                "student_loan_rate": 4.99,
                "description": "Tuition increase, Pell Grant increase, loan rates rising"
            },
            2023: {
                "tuition_multiplier": 1.06,
                "federal_aid_availability": "very_high",
                "state_aid_availability": "moderate",
                "institutional_aid": "high",
                "pell_grant_max": 7395,
                "student_loan_rate": 5.50,
                "description": "Largest Pell Grant increase, student loan forgiveness debated, higher rates"
            },
            2024: {
                "tuition_multiplier": 1.09,
                "federal_aid_availability": "high",
                "state_aid_availability": "high",
                "institutional_aid": "high",
                "pell_grant_max": 7395,
                "student_loan_rate": 6.53,
                "description": "Texas increases state aid, federal aid stable, loan rates peak"
            },
            2025: {
                "tuition_multiplier": 1.12,
                "federal_aid_availability": "high",
                "state_aid_availability": "high",
                "institutional_aid": "high",
                "pell_grant_max": 7395,
                "student_loan_rate": 6.53,
                "description": "Aid availability stable, tuition continues rising"
            }
        }

        year_data = year_adjustments.get(year, year_adjustments[2023])

        tuition = int(base_tuition * year_data['tuition_multiplier'])
        net_price = tuition - (year_data['pell_grant_max'] * 0.4)  # Assume 40% receive Pell

        return {
            "institution": institution,
            "tier": tier,
            "annual_tuition_fees": tuition,
            "estimated_net_price": int(net_price),
            "federal_aid_availability": year_data['federal_aid_availability'],
            "state_aid_availability": year_data['state_aid_availability'],
            "institutional_aid": year_data['institutional_aid'],
            "pell_grant_max": year_data['pell_grant_max'],
            "student_loan_rate": year_data['student_loan_rate'],
            "affordability": "moderate" if net_price < 8000 else "challenging" if net_price < 10000 else "difficult",
            "description": year_data['description']
        }

    def analyze_with_llm(self, financial_data: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
        """Use LLM to analyze financial aid/cost impact on enrollment"""

        # Build financial indicators with safe access
        indicators = []
        indicators.append(f"- Annual Tuition & Fees: ${financial_data.get('annual_tuition_fees', 0):,}")

        if financial_data.get('estimated_net_price'):
            indicators.append(f"- Estimated Net Price (after aid): ${financial_data['estimated_net_price']:,}")

        indicators.append(f"- Federal Aid Availability: {financial_data.get('federal_aid_availability', 'moderate')}")
        indicators.append(f"- State Aid Availability: {financial_data.get('state_aid_availability', 'moderate')}")
        indicators.append(f"- Institutional Aid: {financial_data.get('institutional_aid', 'moderate')}")
        indicators.append(f"- Max Pell Grant: ${financial_data.get('pell_grant_max', 7395):,}")

        # Student loan rate is not available from College Scorecard API
        if financial_data.get('student_loan_rate'):
            indicators.append(f"- Student Loan Interest Rate: {financial_data['student_loan_rate']}%")

        # Federal loan rate (% of students taking loans) from Scorecard
        if financial_data.get('federal_loan_rate'):
            _lr = float(financial_data['federal_loan_rate'])
            # Scorecard reports a fraction (0.364); show it as a percentage like the first-step prompt does
            indicators.append(f"- Federal Loan Recipients: {(_lr * 100 if _lr <= 1 else _lr):.1f}%")

        # Median debt from Scorecard
        if financial_data.get('median_debt'):
            indicators.append(f"- Median Debt at Graduation: ${int(financial_data['median_debt']):,}")

        indicators.append(f"- Overall Affordability: {financial_data.get('affordability', 'moderate')}")
        indicators.append(f"- Context: {financial_data.get('description', 'Financial data assessed')}")

        indicators_text = "\n".join(indicators)

        prompt = f"""
Analyze financial aid and tuition costs for {context['institution']} in {context['year']} and impact on enrollment:

FINANCIAL AID & COST INDICATORS:
{indicators_text}

FINANCIAL IMPACT ON ENROLLMENT:

**COST FACTORS:**
1. **Higher Tuition**: Reduces enrollment, especially for price-sensitive students
2. **Net Price**: More important than sticker price - what students actually pay
3. **Loan Rates**: Higher rates discourage borrowing, reduce enrollment
4. **Texas Advantage**: In-state tuition relatively affordable compared to national

**AID FACTORS:**
1. **Pell Grant Increases**: Makes college more accessible, increases enrollment
2. **State Aid**: Texas has moderate state aid programs
3. **Institutional Aid**: Merit and need-based aid retention tool
4. **Loan Forgiveness Debates**: Uncertainty affects enrollment decisions

**NET EFFECT:**
- Price-sensitive students choose community college first
- Aid availability can offset tuition increases
- Loan rate increases have delayed impact (affects current students more)

Analyze the NET impact on enrollment:

Provide analysis as JSON:
{{
    "financial_outlook": "affordable|moderately_affordable|challenging|prohibitive",
    "outlook_description": "<1 sentence>",
    "enrollment_impact": "positive|negative|neutral",
    "impact_reasoning": "<brief explanation>",
    "key_factors": ["factor1", "factor2", "factor3"],
    "confidence": <0.0-1.0>
}}
"""

        response = self.client.messages.create(
            model=self.model,
            max_tokens=900,
            temperature=0.3,
            system="You are a higher education finance analyst specializing in student affordability and enrollment economics.",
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
        """Analyze financial aid and tuition costs impact on enrollment"""

        institution = context['institution']
        year = context['year']

        financial_data = self.get_financial_aid_context(institution, year)
        llm_analysis = self.analyze_with_llm(financial_data, context)

        return {
            'agent_name': self.name,
            'summary': f"Financial aid analysis for {year}: {llm_analysis['outlook_description']}",
            'enrollment_impact': llm_analysis['enrollment_impact'],
            'confidence': llm_analysis['confidence'],
            'metrics': {
                'financial_outlook': llm_analysis['financial_outlook'],
                'annual_tuition': financial_data['annual_tuition_fees'],
                'net_price': financial_data['estimated_net_price'],
                'federal_aid': financial_data['federal_aid_availability'],
                'affordability': financial_data['affordability'],
                'key_factors': llm_analysis['key_factors']
            },
            'raw_data': {
                'year': year,
                'reasoning': llm_analysis['impact_reasoning'],
                'full_financial_data': financial_data
            }
        }


if __name__ == "__main__":
    print("🧪 Testing Financial Aid and Fees Data Analyser Sub-Agent")
    print("=" * 50)

    agent = FinancialAidFeesAnalyser()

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
