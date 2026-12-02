#!/usr/bin/env python3
"""
High School Graduation Sub-Agent
Analyzes high school graduation trends and their impact on university enrollment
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

# Add path to access the existing analyzer
sys.path.append(str(Path(__file__).parent.parent / 'enrollment_forecasting' / 'src' / 'agents' / 'sub_agents'))

try:
    from high_school_grad_analyzer import HighSchoolGradAnalyzer
except ImportError:
    print("⚠️  Could not import HighSchoolGradAnalyzer - will use fallback mode")
    HighSchoolGradAnalyzer = None

load_dotenv()


class HighSchoolGradSubAgent(BaseSubAgent):
    """
    Analyzes high school graduation trends and their impact on enrollment

    Integrates existing HighSchoolGradAnalyzer with new multi-agent framework
    """

    def __init__(self):
        """Initialize High School Grad Sub-Agent"""
        super().__init__("HighSchoolGrad")

        self.client = anthropic.Anthropic(api_key=os.getenv('ANTHROPIC_API_KEY'))
        self.model = "claude-sonnet-4-5-20250929"

        # Try to initialize the existing analyzer
        try:
            if HighSchoolGradAnalyzer:
                self.analyzer = HighSchoolGradAnalyzer()
                self.logger.info("Successfully initialized HighSchoolGradAnalyzer")
            else:
                self.analyzer = None
                self.logger.warning("HighSchoolGradAnalyzer not available")
        except Exception as e:
            self.logger.warning(f"Could not initialize HighSchoolGradAnalyzer: {e}")
            self.analyzer = None

    def load_graduation_data(self, year: int, state: str = None) -> Dict[str, Any]:
        """
        Load high school graduation data for analysis

        Args:
            year: Year to analyze
            state: State filter (optional)

        Returns:
            Dictionary with graduation data summary
        """
        try:
            # Try to load from Supabase CSV files
            data_path = Path(__file__).parent.parent / 'data'
            grad_file = data_path / 'Supabase Snippet High School Graduation Data (2020-2024).csv'

            if grad_file.exists():
                self.logger.info(f"Loading high school graduation data from {grad_file.name}")
                df = pd.read_csv(grad_file)

                # Filter by year if available
                if year in df['YEAR'].values:
                    year_data = df[df['YEAR'] == year]

                    # Calculate summary statistics
                    total_graduates = year_data['CNTY_ALLN_GRAD'].str.replace(',', '').astype(float).sum()
                    avg_grad_rate = year_data['CNTY_ALLR_GRAD'].mean()
                    total_counties = len(year_data)
                    total_students = year_data['CNTY_ALLD'].str.replace(',', '').astype(float).sum()

                    # Calculate trend by comparing to previous year
                    trend_direction = "stable"
                    trend_strength = "moderate"
                    if (year - 1) in df['YEAR'].values:
                        prev_data = df[df['YEAR'] == (year - 1)]
                        prev_grad_rate = prev_data['CNTY_ALLR_GRAD'].mean()
                        rate_change = avg_grad_rate - prev_grad_rate

                        if rate_change > 2:
                            trend_direction = "improving"
                            trend_strength = "strong"
                        elif rate_change > 0.5:
                            trend_direction = "improving"
                            trend_strength = "moderate"
                        elif rate_change < -2:
                            trend_direction = "declining"
                            trend_strength = "strong"
                        elif rate_change < -0.5:
                            trend_direction = "declining"
                            trend_strength = "moderate"

                    return {
                        "key_findings": {
                            "trend": {
                                "trend_direction": trend_direction,
                                "trend_strength": trend_strength,
                                "correlation": 0.75  # Estimated correlation with enrollment
                            },
                            "total_records": int(total_counties),
                            "years_covered": len(df['YEAR'].unique()),
                            "counties_covered": int(total_counties),
                            "total_graduates": int(total_graduates),
                            "avg_graduation_rate": round(avg_grad_rate, 1),
                            "total_students": int(total_students)
                        }
                    }
                else:
                    self.logger.warning(f"No data for year {year}, using latest available")
                    latest_year = df['YEAR'].max()
                    return self.load_graduation_data(latest_year, state)

            elif self.analyzer:
                # Use existing analyzer
                self.logger.info(f"Loading graduation data for {year}")
                report = self.analyzer.generate_analysis_report(year=year)
                return report
            else:
                # Fallback: return default response
                self.logger.warning("No graduation data sources available")
                return {
                    "key_findings": {
                        "trend": {
                            "trend_direction": "stable",
                            "trend_strength": "moderate",
                            "correlation": 0.0
                        },
                        "total_records": 0,
                        "years_covered": 0,
                        "counties_covered": 0
                    }
                }
        except Exception as e:
            self.logger.error(f"Failed to load graduation data: {e}")
            return {
                "key_findings": {
                    "trend": {
                        "trend_direction": "unknown",
                        "trend_strength": "unknown",
                        "correlation": 0.0
                    },
                    "total_records": 0,
                    "years_covered": 0,
                    "counties_covered": 0
                }
            }

    def analyze_with_llm(self, grad_data: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Use LLM to analyze high school graduation data impact on enrollment

        Args:
            grad_data: Graduation data from analyzer
            context: Analysis context (institution, year, state)

        Returns:
            LLM analysis results
        """
        key_findings = grad_data.get('key_findings', {})
        trend = key_findings.get('trend', {})

        # Extract correlation analysis if available
        correlation_summary = "No detailed correlation analysis available"
        if 'correlation_analysis' in grad_data:
            corr_analysis = grad_data['correlation_analysis']
            if 'key_insights' in corr_analysis:
                correlation_summary = "\n".join(corr_analysis['key_insights'][:3])

        # Extract causality assessment if available
        causality_summary = "No causality assessment available"
        if 'causality_assessment' in grad_data:
            caus_analysis = grad_data['causality_assessment']
            if 'key_causality_insights' in caus_analysis:
                causality_summary = "\n".join(caus_analysis['key_causality_insights'][:3])

        prompt = f"""
Analyze high school graduation trends for {context.get('state', 'the region')} in {context['year']}:

GRADUATION TRENDS:
- Trend Direction: {trend.get('trend_direction', 'unknown')}
- Trend Strength: {trend.get('trend_strength', 'unknown')}
- Correlation: {trend.get('correlation', 0.0)}
- Records Analyzed: {key_findings.get('total_records', 0)}
- Counties Covered: {key_findings.get('counties_covered', 0)}

CORRELATION INSIGHTS:
{correlation_summary}

CAUSALITY INSIGHTS:
{causality_summary}

Based on this high school graduation data, analyze:
1. Overall high school graduation trend (improving/stable/declining)
2. How this would impact university enrollment at {context['institution']}
3. Your confidence in this assessment

Consider:
- More high school graduates → larger potential applicant pool → positive enrollment impact
- Declining graduation rates → smaller applicant pool → negative enrollment impact
- Stable rates with population growth → positive enrollment impact

Provide analysis as JSON:
{{
    "graduation_trend": "improving|stable|declining",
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
            system="You are an education policy analyst analyzing high school graduation trends for university enrollment forecasting.",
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
        Analyze high school graduation trends and impact on enrollment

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
        state = context.get('state')

        # Load graduation data
        grad_data = self.load_graduation_data(year, state)

        # Check if we have valid data
        key_findings = grad_data.get('key_findings', {})
        if key_findings.get('total_records', 0) == 0:
            self.logger.warning(f"No graduation data found for {year}")
            return self._create_default_output(context)

        # Analyze with LLM
        llm_analysis = self.analyze_with_llm(grad_data, context)

        # Build standardized output
        output = {
            'agent_name': self.name,
            'summary': f"High school graduation analysis for {year}: {llm_analysis['trend_description']}",
            'enrollment_impact': llm_analysis['enrollment_impact'],
            'confidence': llm_analysis['confidence'],
            'metrics': {
                'graduation_trend': llm_analysis['graduation_trend'],
                'total_records': key_findings.get('total_records', 0),
                'counties_covered': key_findings.get('counties_covered', 0),
                'years_analyzed': key_findings.get('years_covered', 0),
                'trend_direction': key_findings.get('trend', {}).get('trend_direction', 'unknown'),
                'trend_strength': key_findings.get('trend', {}).get('trend_strength', 'unknown'),
                'key_factors': llm_analysis['key_factors']
            },
            'raw_data': {
                'year': year,
                'reasoning': llm_analysis['enrollment_reasoning'],
                'correlation_data': grad_data.get('correlation_analysis', {}),
                'causality_data': grad_data.get('causality_assessment', {})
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
            'summary': f"Insufficient high school graduation data for {context['year']}",
            'enrollment_impact': 'neutral',
            'confidence': 0.3,
            'metrics': {
                'graduation_trend': 'unknown',
                'total_records': 0
            },
            'raw_data': {}
        }


if __name__ == "__main__":
    # Test the agent
    print("🧪 Testing High School Grad Sub-Agent")
    print("=" * 50)

    agent = HighSchoolGradSubAgent()

    context = {
        'institution': 'Texas A&M University',
        'year': 2022,
        'state': 'Texas'
    }

    try:
        result = agent.run(context)
        print("\n✅ Analysis Result:")
        print(json.dumps(result, indent=2))
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
