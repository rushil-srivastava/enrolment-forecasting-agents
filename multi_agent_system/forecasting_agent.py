#!/usr/bin/env python3
"""
Final Forecasting Agent
Aggregates outputs from all sub-agents and makes enrollment predictions
"""

import anthropic
import os
import json
import pandas as pd
from typing import Dict, Any, List
from dotenv import load_dotenv
import logging

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ForecastingAgent")


class ForecastingAgent:
    """
    Final agent that takes all sub-agent outputs and makes enrollment prediction

    This agent does NOT orchestrate - it receives pre-collected sub-agent outputs
    and uses them to make a final enrollment forecast
    """

    def __init__(self, historical_data_path: str = None):
        """
        Initialize Forecasting Agent

        Args:
            historical_data_path: Path to historical enrollment data CSV
        """
        self.client = anthropic.Anthropic(api_key=os.getenv('ANTHROPIC_API_KEY'))
        self.model = "claude-sonnet-4-5-20250929"

        if historical_data_path is None:
            historical_data_path = "../data/enrollment_data.csv"

        self.historical_data_path = historical_data_path
        logger.info("Forecasting Agent initialized")

    def load_historical_data(self, institution: str, target_year: int) -> Dict[str, Any]:
        """
        Load historical enrollment data for the institution

        Args:
            institution: Institution name
            target_year: Year to predict

        Returns:
            Dictionary with historical enrollment data
        """
        try:
            df = pd.read_csv(self.historical_data_path)

            # Filter for specific institution
            inst_data = df[df['institution'] == institution].copy()

            if inst_data.empty:
                logger.warning(f"No historical data found for {institution}")
                return {}

            # Get years before target year
            hist_data = inst_data[inst_data['year'] < target_year].sort_values('year')

            if hist_data.empty:
                logger.warning(f"No historical data before {target_year}")
                return {}

            # Use ALL available historical data (not just 3 years)
            # This gives the LLM the full context from 2008 onwards
            recent_years = hist_data  # Use all years, not just tail(3)

            result = {
                'institution': institution,
                'historical_years': recent_years['year'].tolist(),
                'historical_enrollments': recent_years['undergraduates'].tolist(),
                'historical_transfers': recent_years['transfers'].tolist() if 'transfers' in recent_years.columns else [],
                'target_year': target_year,
                'total_years': len(recent_years)  # Track how many years we're using
            }

            logger.info(f"Loaded {len(recent_years)} years of historical data for {institution} (from {recent_years['year'].min()} to {recent_years['year'].max()})")
            return result

        except Exception as e:
            logger.error(f"Failed to load historical data: {e}")
            return {}

    def create_forecasting_prompt(
        self,
        historical_data: Dict[str, Any],
        sub_agent_outputs: List[Dict[str, Any]],
        context: Dict[str, Any]
    ) -> str:
        """
        Create prompt for final enrollment prediction

        Args:
            historical_data: Historical enrollment data
            sub_agent_outputs: List of outputs from all sub-agents
            context: Additional context

        Returns:
            Formatted prompt string
        """
        institution = context['institution']
        target_year = context['year']

        # Format historical data
        hist_years = historical_data.get('historical_years', [])
        hist_enrollments = historical_data.get('historical_enrollments', [])

        hist_summary = ""
        if hist_years and hist_enrollments:
            hist_summary = "\n".join([
                f"- {year}: {enrollment:,} students"
                for year, enrollment in zip(hist_years, hist_enrollments)
            ])

            # Calculate growth rate
            if len(hist_enrollments) >= 2:
                recent_growth = ((hist_enrollments[-1] - hist_enrollments[-2]) / hist_enrollments[-2] * 100)
                hist_summary += f"\n- Recent growth rate: {recent_growth:.2f}%"
        else:
            hist_summary = "- No historical data available"

        # Format sub-agent outputs
        sub_agent_summary = ""
        for output in sub_agent_outputs:
            agent_name = output.get('agent_name', 'Unknown')
            summary = output.get('summary', 'No summary')
            impact = output.get('enrollment_impact', 'neutral')
            confidence = output.get('confidence', 0.0)

            sub_agent_summary += f"""
{agent_name} Agent:
  Summary: {summary}
  Enrollment Impact: {impact}
  Confidence: {confidence:.2f}
"""

        prompt = f"""
You are an enrollment forecasting expert. Based on historical data and insights from specialized analysis agents, predict the enrollment for {institution} in {target_year}.

HISTORICAL ENROLLMENT DATA:
{hist_summary}

SUB-AGENT ANALYSIS:
{sub_agent_summary}

TASK:
Predict the total undergraduate enrollment for {institution} in {target_year}.

Consider:
1. Historical enrollment trends and growth patterns
2. Job market conditions and their impact on enrollment decisions
3. High school graduation trends affecting the applicant pool
4. Each sub-agent's confidence level in their assessment
5. How positive/negative impacts from different factors combine

Provide your prediction as JSON:
{{
    "predicted_enrollments": <integer>,
    "confidence": <0.0-1.0>,
    "reasoning": "<detailed explanation of prediction>",
    "key_factors": [
        "factor1: description",
        "factor2: description",
        "factor3: description"
    ],
    "sub_agent_weights": {{
        "agent_name": <weight 0.0-1.0>,
        ...
    }},
    "uncertainty_range": {{
        "low": <integer>,
        "high": <integer>
    }}
}}

IMPORTANT:
- Base your prediction primarily on historical trends
- Use sub-agent insights to adjust up or down from the baseline trend
- Weight each sub-agent's input by their confidence level
- Provide a realistic uncertainty range
"""

        return prompt

    def predict(
        self,
        context: Dict[str, Any],
        sub_agent_outputs: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Make enrollment prediction based on sub-agent outputs

        Args:
            context: {
                'institution': str,
                'year': int,
                'state': str
            }
            sub_agent_outputs: List of standardized outputs from sub-agents

        Returns:
            Prediction with confidence and reasoning
        """
        institution = context['institution']
        target_year = context['year']

        logger.info(f"Making prediction for {institution} in {target_year}")
        logger.info(f"Using {len(sub_agent_outputs)} sub-agent outputs")

        # Load historical data
        historical_data = self.load_historical_data(institution, target_year)

        if not historical_data:
            logger.warning("No historical data available - prediction will have low confidence")

        # Create prompt
        prompt = self.create_forecasting_prompt(historical_data, sub_agent_outputs, context)

        # Get prediction from LLM
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=1200,
                temperature=0.3,
                system="You are an expert enrollment forecasting analyst. Provide data-driven predictions based on historical trends and analytical insights.",
                messages=[{"role": "user", "content": prompt}]
            )

            # Parse JSON response
            response_text = response.content[0].text
            json_start = response_text.find('{')
            json_end = response_text.rfind('}') + 1

            if json_start != -1 and json_end > json_start:
                prediction = json.loads(response_text[json_start:json_end])

                # Add metadata
                prediction['metadata'] = {
                    'institution': institution,
                    'target_year': target_year,
                    'state': context.get('state'),
                    'num_sub_agents': len(sub_agent_outputs),
                    'sub_agent_names': [output['agent_name'] for output in sub_agent_outputs],
                    'historical_data_available': bool(historical_data)
                }

                logger.info(f"Prediction: {prediction['predicted_enrollments']:,} (confidence: {prediction['confidence']:.2f})")
                return prediction
            else:
                raise ValueError("Failed to parse LLM response")

        except Exception as e:
            logger.error(f"Prediction failed: {e}")
            return {
                'error': str(e),
                'predicted_enrollments': None,
                'confidence': 0.0
            }

    def validate_prediction(self, prediction: Dict[str, Any], actual: int = None) -> Dict[str, Any]:
        """
        Validate prediction and calculate error if actual value is known

        Args:
            prediction: Prediction dictionary
            actual: Actual enrollment value (optional)

        Returns:
            Validation results
        """
        validation = {
            'is_valid': True,
            'issues': []
        }

        # Check required fields
        if 'predicted_enrollments' not in prediction or prediction['predicted_enrollments'] is None:
            validation['is_valid'] = False
            validation['issues'].append("Missing predicted_enrollments")

        if 'confidence' not in prediction:
            validation['is_valid'] = False
            validation['issues'].append("Missing confidence")

        # Check reasonable values
        predicted = prediction.get('predicted_enrollments')
        if predicted is not None:
            if predicted < 0:
                validation['is_valid'] = False
                validation['issues'].append("Negative enrollment prediction")
            elif predicted > 1000000:
                validation['issues'].append("Unusually large enrollment prediction")

        # Calculate error if actual is provided
        if actual is not None and predicted is not None:
            error = predicted - actual
            error_pct = abs(error / actual * 100)

            validation['error_analysis'] = {
                'actual': actual,
                'predicted': predicted,
                'error': error,
                'abs_error': abs(error),
                'error_pct': error_pct,
                'within_5pct': error_pct < 5.0,
                'within_10pct': error_pct < 10.0
            }

        return validation


if __name__ == "__main__":
    # Test the forecasting agent
    print("🧪 Testing Forecasting Agent")
    print("=" * 50)

    agent = ForecastingAgent()

    # Example sub-agent outputs
    sub_agent_outputs = [
        {
            'agent_name': 'JobsMarket',
            'summary': 'Job market analysis for 2023: Stable employment with moderate growth',
            'enrollment_impact': 'neutral',
            'confidence': 0.7,
            'metrics': {
                'market_condition': 'stable'
            }
        },
        {
            'agent_name': 'HighSchoolGrad',
            'summary': 'High school graduation analysis for 2023: Improving graduation rates',
            'enrollment_impact': 'positive',
            'confidence': 0.75,
            'metrics': {
                'graduation_trend': 'improving'
            }
        }
    ]

    context = {
        'institution': 'Texas A&M University',
        'year': 2023,
        'state': 'Texas'
    }

    try:
        prediction = agent.predict(context, sub_agent_outputs)
        print("\n✅ Prediction Result:")
        print(json.dumps(prediction, indent=2))

        # Validate against actual (example)
        actual_enrollment = 54483
        validation = agent.validate_prediction(prediction, actual_enrollment)
        print("\n📊 Validation:")
        print(json.dumps(validation, indent=2))

    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
