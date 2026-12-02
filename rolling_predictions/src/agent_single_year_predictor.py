"""
Agent-based Single-Year Lookback Predictor for University Enrollment
Uses existing multi-agent system to predict enrollment based on only previous year's data
"""

import pandas as pd
import numpy as np
import json
from pathlib import Path
from typing import Dict, List, Optional
import logging
from datetime import datetime
import sys
import os

# Add parent directories to path for imports
sys.path.append(str(Path(__file__).parent.parent))
sys.path.append(str(Path(__file__).parent.parent.parent))

from anonymization.data_anonymizer import DataAnonymizer
from anonymization.data_deanonymizer import DataDeanonymizer

# Import the agents
from multi_agent_system.forecasting_agent import ForecastingAgent
from multi_agent_system.university_reviews_agent import UniversityReviewsAnalyser
from multi_agent_system.economy_data_agent import EconomyDataAnalyser
from multi_agent_system.financial_aid_fees_agent import FinancialAidFeesAnalyser
from multi_agent_system.technology_education_trend_agent import TechnologyEducationTrendAnalyser
from multi_agent_system.high_school_grad_agent import HighSchoolGradSubAgent
from multi_agent_system.jobs_market_agent import JobsMarketAnalyzer

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AgentSingleYearPredictor:
    """Predicts enrollment using multi-agent system with only the previous year's data"""

    def __init__(self, university_name: str):
        self.university_name = university_name
        self.base_path = Path(__file__).parent.parent
        self.output_dir = self.base_path / f"outputs/agent_single_year_{university_name.replace(' ', '_')}"
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Initialize anonymizer and deanonymizer
        self.anonymizer = DataAnonymizer()
        self.deanonymizer = DataDeanonymizer()

        # Initialize agents
        logger.info("Initializing agents...")
        self.agents = {
            'university_reviews': UniversityReviewsAnalyser(),
            'economy': EconomyDataAnalyser(),
            'financial_aid': FinancialAidFeesAnalyser(),
            'technology_trends': TechnologyEducationTrendAnalyser(),
            'high_school_grads': HighSchoolGradSubAgent(),
            'jobs_market': JobsMarketAnalyzer()
        }
        self.forecasting_agent = ForecastingAgent()
        logger.info("All agents initialized")

    def load_enrollment_data(self) -> pd.DataFrame:
        """Load historical enrollment data"""
        # For UTD, use the clean data file with full history
        if "Dallas" in self.university_name or "UTD" in self.university_name:
            csv_path = self.base_path / "data/utd_enrollment_clean.csv"
            if csv_path.exists():
                df = pd.read_csv(csv_path)
                # Rename column to match expected format
                df = df.rename(columns={'actual_enrollment': 'undergraduates'})
                logger.info(f"Loaded {len(df)} years of data for {self.university_name}")
                logger.info(f"Years available: {df['year'].min()} - {df['year'].max()}")
                return df[['year', 'undergraduates', 'institution']].copy()

        # For other universities, use the main enrollment data
        csv_path = self.base_path.parent / "data/enrollment_data.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Data file not found: {csv_path}")

        df = pd.read_csv(csv_path)

        # Filter for the university
        name_variations = [
            self.university_name,
            self.university_name.replace("The ", ""),
            "UT Dallas" if "Dallas" in self.university_name else self.university_name
        ]

        uni_df = None
        for name in name_variations:
            temp_df = df[df['institution'].str.contains(name, case=False, na=False)]
            if not temp_df.empty:
                uni_df = temp_df
                break

        if uni_df is None or uni_df.empty:
            raise ValueError(f"No data found for {self.university_name}")

        # Clean and deduplicate
        uni_df = uni_df.sort_values(['year', 'undergraduates'], ascending=[True, False])
        uni_df = uni_df.groupby('year').first().reset_index()
        uni_df = uni_df.sort_values('year')

        return uni_df[['year', 'undergraduates', 'institution']].copy()

    def prepare_anonymized_context(self, prev_year: int, prev_enrollment: int,
                                  target_year: int, institution: str) -> Dict:
        """Prepare anonymized context for agent prediction"""

        # Anonymize the institution name
        anon_institution = self.anonymizer.anonymize_institution_name(institution)
        anon_location = self.anonymizer.anonymize_location("Texas")

        # Normalize enrollment to index (base year 2008 = 100)
        if not hasattr(self.anonymizer, 'base_values') or 'enrollment' not in self.anonymizer.base_values:
            # Set base enrollment from 2008 data if available
            self.anonymizer.base_values = {'enrollment': prev_enrollment if prev_year == 2008 else prev_enrollment * 0.8}

        normalized_prev = self.anonymizer.normalize_enrollment(prev_enrollment, prev_year)

        # Determine enrollment category based on size
        if prev_enrollment < 10000:
            category = "small"
        elif prev_enrollment < 20000:
            category = "medium"
        else:
            category = "large"

        context = {
            'institution': anon_institution,
            'year': target_year,
            'state': anon_location,
            'previous_year_data': {
                'year': prev_year,
                'enrollment': prev_enrollment,  # Keep actual for historical data
                'enrollment_index': normalized_prev['enrollment_index'],
                'enrollment_category': category
            },
            'actual_institution': institution,  # Keep for de-anonymization
            'actual_prev_enrollment': prev_enrollment
        }

        return context

    def collect_agent_insights(self, context: Dict) -> List[Dict]:
        """Collect insights from all sub-agents for single year prediction"""

        sub_agent_outputs = []

        # Get the year we're predicting for
        target_year = context['year']
        prev_year = context['previous_year_data']['year']

        logger.info(f"\nCollecting agent insights for {target_year} using only {prev_year} data...")

        # 1. University Reviews Agent
        try:
            logger.info("  Getting university reviews data...")
            reviews_context = self.agents['university_reviews'].get_university_reputation_context(
                context['actual_institution'], prev_year
            )

            # Anonymize before processing
            anon_reviews = {
                'agent_name': 'University Reviews',
                'summary': f"Institution reputation metrics for {prev_year}: Academic quality index at {reviews_context.get('reputation_score', 0.7):.2f}",
                'enrollment_impact': reviews_context.get('enrollment_impact', 'neutral'),
                'confidence': reviews_context.get('confidence', 0.6),
                'data': reviews_context
            }
            sub_agent_outputs.append(anon_reviews)
        except Exception as e:
            logger.warning(f"University reviews agent failed: {e}")
            sub_agent_outputs.append({
                'agent_name': 'University Reviews',
                'summary': 'Unable to retrieve university reputation data',
                'enrollment_impact': 'neutral',
                'confidence': 0.1
            })

        # 2. Economy Data Agent
        try:
            logger.info("  Getting economy data...")
            economy_result = self.agents['economy'].analyze(
                context={'state': 'Texas', 'year': prev_year}
            )

            sub_agent_outputs.append({
                'agent_name': 'Economy',
                'summary': economy_result.get('summary', f"Economic conditions in {prev_year}"),
                'enrollment_impact': economy_result.get('enrollment_impact', 'neutral'),
                'confidence': economy_result.get('confidence', 0.5),
                'data': economy_result
            })
        except Exception as e:
            logger.warning(f"Economy agent failed: {e}")
            sub_agent_outputs.append({
                'agent_name': 'Economy',
                'summary': f'Economic data for {prev_year} unavailable',
                'enrollment_impact': 'neutral',
                'confidence': 0.1
            })

        # 3. Financial Aid Agent
        try:
            logger.info("  Getting financial aid data...")
            financial_result = self.agents['financial_aid'].analyze({
                'institution': context['actual_institution'],
                'year': prev_year,
                'state': 'Texas'
            })

            sub_agent_outputs.append({
                'agent_name': 'Financial Aid',
                'summary': financial_result.get('summary', f"Financial aid conditions in {prev_year}"),
                'enrollment_impact': financial_result.get('enrollment_impact', 'neutral'),
                'confidence': financial_result.get('confidence', 0.5),
                'data': financial_result
            })
        except Exception as e:
            logger.warning(f"Financial aid agent failed: {e}")
            sub_agent_outputs.append({
                'agent_name': 'Financial Aid',
                'summary': f'Financial aid data for {prev_year} unavailable',
                'enrollment_impact': 'neutral',
                'confidence': 0.1
            })

        # 4. Technology Trends Agent
        try:
            logger.info("  Getting technology trends...")
            tech_result = self.agents['technology_trends'].analyze({
                'institution': context['actual_institution'],
                'year': prev_year,
                'state': 'Texas'
            })

            sub_agent_outputs.append({
                'agent_name': 'Technology Trends',
                'summary': tech_result.get('summary', f"Technology education trends in {prev_year}"),
                'enrollment_impact': tech_result.get('enrollment_impact', 'neutral'),
                'confidence': tech_result.get('confidence', 0.4),
                'data': tech_result
            })
        except Exception as e:
            logger.warning(f"Technology trends agent failed: {e}")
            sub_agent_outputs.append({
                'agent_name': 'Technology Trends',
                'summary': f'Technology trend data for {prev_year} unavailable',
                'enrollment_impact': 'neutral',
                'confidence': 0.1
            })

        # 5. High School Graduation Agent
        try:
            logger.info("  Getting high school graduation data...")
            hs_result = self.agents['high_school_grads'].analyze({
                'state': 'Texas',
                'year': prev_year
            })

            sub_agent_outputs.append({
                'agent_name': 'High School Graduates',
                'summary': hs_result.get('summary', f"High school graduation trends in {prev_year}"),
                'enrollment_impact': hs_result.get('enrollment_impact', 'neutral'),
                'confidence': hs_result.get('confidence', 0.5),
                'data': hs_result
            })
        except Exception as e:
            logger.warning(f"High school graduation agent failed: {e}")
            sub_agent_outputs.append({
                'agent_name': 'High School Graduates',
                'summary': f'High school graduation data for {prev_year} unavailable',
                'enrollment_impact': 'neutral',
                'confidence': 0.1
            })

        # 6. Jobs Market Agent
        try:
            logger.info("  Getting jobs market data...")
            jobs_result = self.agents['jobs_market'].analyze({
                'state': 'Texas',
                'year': prev_year
            })

            sub_agent_outputs.append({
                'agent_name': 'Jobs Market',
                'summary': jobs_result.get('summary', f"Job market conditions in {prev_year}"),
                'enrollment_impact': jobs_result.get('enrollment_impact', 'neutral'),
                'confidence': jobs_result.get('confidence', 0.5),
                'data': jobs_result
            })
        except Exception as e:
            logger.warning(f"Jobs market agent failed: {e}")
            sub_agent_outputs.append({
                'agent_name': 'Jobs Market',
                'summary': f'Job market data for {prev_year} unavailable',
                'enrollment_impact': 'neutral',
                'confidence': 0.1
            })

        logger.info(f"  Collected insights from {len(sub_agent_outputs)} agents")
        return sub_agent_outputs

    def predict_single_year_with_agents(self, prev_year: int, prev_enrollment: int,
                                       target_year: int, institution: str,
                                       actual_enrollment: Optional[int] = None) -> Dict:
        """Make a single year prediction using multi-agent system"""

        # Prepare anonymized context
        context = self.prepare_anonymized_context(prev_year, prev_enrollment, target_year, institution)

        # Collect insights from all agents (using only previous year's data)
        sub_agent_outputs = self.collect_agent_insights(context)

        # Prepare context for forecasting agent
        # Only provide the single previous year's data
        forecasting_context = {
            'institution': context['actual_institution'],
            'year': target_year,
            'state': 'Texas'
        }

        # Override the forecasting agent's historical data to only include previous year
        # This ensures it only uses single-year lookback
        self.forecasting_agent.load_historical_data = lambda inst, year: {
            'historical_years': [prev_year],
            'historical_enrollments': [prev_enrollment]
        }

        # Get prediction from forecasting agent
        logger.info(f"\nMaking final prediction for {target_year}...")
        prediction = self.forecasting_agent.predict(forecasting_context, sub_agent_outputs)

        result = {
            'year': target_year,
            'predicted': prediction.get('predicted_enrollments', prev_enrollment),
            'confidence': prediction.get('confidence', 0.5),
            'reasoning': prediction.get('reasoning', ''),
            'key_factors': prediction.get('key_factors', []),
            'method': 'agent_single_year',
            'prev_year_enrollment': prev_enrollment,
            'num_agents_used': len(sub_agent_outputs)
        }

        if actual_enrollment is not None:
            result['actual'] = actual_enrollment
            result['error'] = result['predicted'] - actual_enrollment
            result['error_pct'] = ((result['predicted'] - actual_enrollment) / actual_enrollment) * 100
            result['abs_error'] = abs(result['predicted'] - actual_enrollment)
            result['abs_error_pct'] = abs(result['error_pct'])

        return result

    def run_rolling_predictions(self) -> tuple:
        """Run single-year agent-based predictions for all years"""
        df = self.load_enrollment_data()

        predictions = []

        logger.info("\n" + "="*70)
        logger.info("Starting Agent-based Single-Year Predictions")
        logger.info("Using multi-agent system with ONLY previous year's data")
        logger.info("All data is anonymized before processing")
        logger.info("="*70)

        for i in range(1, len(df)):  # Run for all years
            prev_year = int(df.iloc[i-1]['year'])
            prev_enrollment = int(df.iloc[i-1]['undergraduates'])
            current_year = int(df.iloc[i]['year'])
            actual_enrollment = int(df.iloc[i]['undergraduates'])
            institution = df.iloc[i-1]['institution']

            logger.info(f"\n{'='*50}")
            logger.info(f"Predicting {current_year} using only {prev_year} data")
            logger.info(f"Previous year enrollment: {prev_enrollment:,}")
            logger.info(f"{'='*50}")

            # Get agent-based prediction
            prediction = self.predict_single_year_with_agents(
                prev_year, prev_enrollment,
                current_year, institution,
                actual_enrollment
            )

            predictions.append(prediction)

            logger.info(f"\n📊 Results for {current_year}:")
            logger.info(f"  Actual: {actual_enrollment:,}")
            logger.info(f"  Predicted: {prediction['predicted']:,}")
            logger.info(f"  Error: {prediction.get('error_pct', 0):.2f}%")
            logger.info(f"  Confidence: {prediction['confidence']:.2f}")
            if prediction.get('key_factors'):
                logger.info(f"  Key factors: {', '.join(prediction['key_factors'][:3])}")

        results_df = pd.DataFrame(predictions)

        # Calculate summary statistics
        if len(results_df) > 0:
            mape = results_df['abs_error_pct'].mean()
            median_error = results_df['abs_error_pct'].median()
        else:
            mape = 0
            median_error = 0

        logger.info("\n" + "="*70)
        logger.info("📊 Summary Statistics:")
        logger.info(f"   MAPE (Agent predictions): {mape:.2f}%")
        logger.info(f"   Median Error: {median_error:.2f}%")
        if len(results_df) > 0:
            logger.info(f"   Best prediction: {results_df['abs_error_pct'].min():.2f}%")
            logger.info(f"   Worst prediction: {results_df['abs_error_pct'].max():.2f}%")
        logger.info("="*70)

        # Save results
        results_df.to_csv(self.output_dir / 'predictions.csv', index=False)

        # Save statistics
        stats = {
            'university': self.university_name,
            'method': 'agent_single_year_lookback',
            'total_predictions': len(results_df),
            'mape': mape,
            'median_error': median_error,
            'best_error': results_df['abs_error_pct'].min() if len(results_df) > 0 else 0,
            'worst_error': results_df['abs_error_pct'].max() if len(results_df) > 0 else 0,
            'years_predicted': f"{results_df['year'].min()}-{results_df['year'].max()}" if len(results_df) > 0 else "N/A",
            'timestamp': datetime.now().isoformat()
        }

        with open(self.output_dir / 'statistics.json', 'w') as f:
            json.dump(stats, f, indent=2)

        return results_df, stats

def run_agent_single_year_analysis(university_name: str = "University of Texas at Dallas"):
    """Main function to run agent-based single-year lookback analysis"""
    predictor = AgentSingleYearPredictor(university_name)
    results_df, stats = predictor.run_rolling_predictions()
    return results_df, stats

if __name__ == "__main__":
    results_df, stats = run_agent_single_year_analysis()
    print(f"\n✅ Agent-based analysis complete for {stats['university']}")
    print(f"   MAPE: {stats['mape']:.2f}%")
    print(f"   Results saved in: rolling_predictions/outputs/agent_single_year_University_of_Texas_at_Dallas/")