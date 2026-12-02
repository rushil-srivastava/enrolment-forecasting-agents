#!/usr/bin/env python3
"""
Data Anonymization Module
Anonymizes sensitive institutional data before sending to LLM for predictions
"""

import hashlib
import json
from typing import Dict, Any, List, Optional, Union
import numpy as np
from datetime import datetime
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataAnonymizer:
    """Handles anonymization of institutional and enrollment data"""

    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize the anonymizer with configuration

        Args:
            config: Configuration dictionary for anonymization settings
        """
        self.config = config or self._get_default_config()
        self.mappings = {
            'institutions': {},
            'locations': {},
            'programs': {}
        }
        self.base_year = 2008
        self.base_values = {}

    def _get_default_config(self) -> Dict:
        """Get default anonymization configuration"""
        return {
            'institution_prefix': 'Institution',
            'location_prefix': 'Region',
            'normalize_financial': True,
            'use_percentiles': True,
            'remove_urls': True,
            'remove_specific_programs': True,
            'use_indices': True,
            'base_year': 2008
        }

    def anonymize_institution_name(self, institution: str) -> str:
        """
        Anonymize institution name

        Args:
            institution: Original institution name

        Returns:
            Anonymized institution identifier
        """
        # Normalize the name first (handle variations)
        normalized = institution.upper().strip()
        normalized = normalized.replace("U. OF", "UNIVERSITY OF")
        normalized = normalized.replace("THE UNIVERSITY", "UNIVERSITY")
        normalized = normalized.replace("UNIV.", "UNIVERSITY")

        if normalized not in self.mappings['institutions']:
            # Create consistent anonymous ID
            institution_id = f"{self.config['institution_prefix']}_Alpha"
            self.mappings['institutions'][normalized] = institution_id

        return self.mappings['institutions'][normalized]

    def anonymize_location(self, location: str) -> str:
        """
        Anonymize location information

        Args:
            location: Original location (e.g., "Richardson, TX")

        Returns:
            Anonymized location identifier
        """
        if not location:
            return "Region_Unknown"

        if location not in self.mappings['locations']:
            # Create region-based identifier
            if "TX" in location or "Texas" in location:
                region_id = "Region_Southwest_1"
            else:
                region_id = f"Region_{len(self.mappings['locations']) + 1}"

            self.mappings['locations'][location] = region_id

        return self.mappings['locations'][location]

    def normalize_enrollment(self, enrollment: int, year: int) -> Dict[str, Any]:
        """
        Normalize enrollment data to indices and growth rates

        Args:
            enrollment: Actual enrollment number
            year: Year of the enrollment

        Returns:
            Dictionary with normalized values
        """
        # Set base value if this is the base year
        if year == self.base_year:
            self.base_values['enrollment'] = enrollment
            return {
                'enrollment_index': 100.0,
                'enrollment_growth_rate': 0.0,
                'enrollment_normalized': 1.0,
                'year_offset': 0
            }

        # Calculate relative to base year
        if 'enrollment' not in self.base_values:
            self.base_values['enrollment'] = enrollment  # Fallback

        enrollment_index = (enrollment / self.base_values['enrollment']) * 100

        # Calculate year-over-year growth if we have previous year
        growth_rate = 0.0
        if hasattr(self, '_previous_enrollment'):
            growth_rate = ((enrollment - self._previous_enrollment) / self._previous_enrollment) * 100

        self._previous_enrollment = enrollment

        return {
            'enrollment_index': round(enrollment_index, 2),
            'enrollment_growth_rate': round(growth_rate, 2),
            'enrollment_normalized': round(enrollment / 10000, 3),  # Normalize to tens of thousands
            'year_offset': year - self.base_year
        }

    def anonymize_university_metrics(self, metrics: Dict[str, Any]) -> Dict[str, Any]:
        """
        Anonymize university quality metrics

        Args:
            metrics: Dictionary of university metrics (graduation rate, rankings, etc.)

        Returns:
            Anonymized metrics dictionary
        """
        anon_metrics = {}

        # Convert rates to percentiles (assuming comparison with peer institutions)
        if 'graduation_rate' in metrics and metrics['graduation_rate'] is not None:
            # Convert to percentile (simplified - in production would compare to actual peer data)
            grad_rate = metrics['graduation_rate']
            if grad_rate > 0.8:
                percentile = 90
            elif grad_rate > 0.7:
                percentile = 75
            elif grad_rate > 0.6:
                percentile = 60
            elif grad_rate > 0.5:
                percentile = 45
            else:
                percentile = 30
            anon_metrics['graduation_percentile'] = percentile

        # Anonymize admission rate to selectivity category
        if 'admission_rate' in metrics and metrics['admission_rate'] is not None:
            admission_rate = metrics['admission_rate']
            if admission_rate < 0.25:
                selectivity = "highly_selective"
            elif admission_rate < 0.50:
                selectivity = "selective"
            elif admission_rate < 0.75:
                selectivity = "moderately_selective"
            else:
                selectivity = "less_selective"
            anon_metrics['selectivity_category'] = selectivity

        # Normalize financial metrics
        if 'median_earnings' in metrics and metrics['median_earnings'] is not None:
            # Express as index relative to state median (assumed ~$50k)
            state_median = 50000
            earnings_index = (metrics['median_earnings'] / state_median) * 100
            anon_metrics['earnings_index'] = round(earnings_index, 1)

        # Convert reputation score to tier
        if 'reputation_score' in metrics and metrics['reputation_score'] is not None:
            score = metrics['reputation_score']
            if score >= 80:
                tier = "Tier_1"
            elif score >= 65:
                tier = "Tier_2"
            elif score >= 50:
                tier = "Tier_3"
            else:
                tier = "Tier_4"
            anon_metrics['quality_tier'] = tier
            anon_metrics['reputation_index'] = round(score, 1)  # Keep as index 0-100

        # Remove any URLs or specific identifiers
        for key in ['website', 'url', 'school_url', 'price_calculator_url']:
            if key in metrics:
                anon_metrics[f'{key}_present'] = bool(metrics[key])

        return anon_metrics

    def anonymize_economic_data(self, economic_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Anonymize economic indicators

        Args:
            economic_data: Dictionary of economic indicators

        Returns:
            Anonymized economic data
        """
        anon_econ = {}

        # Convert to indices and growth rates
        indicators = ['gdp_growth', 'unemployment_rate', 'inflation_rate', 'student_loan_rate']

        for indicator in indicators:
            if indicator in economic_data and economic_data[indicator] is not None:
                value = economic_data[indicator]

                # Classify into categories
                if 'unemployment' in indicator:
                    if value < 4:
                        category = "very_low"
                    elif value < 6:
                        category = "low"
                    elif value < 8:
                        category = "moderate"
                    else:
                        category = "high"
                    anon_econ[f"{indicator}_category"] = category
                    anon_econ[f"{indicator}_normalized"] = round(value / 10, 3)  # Normalize to 0-1 scale

                elif 'growth' in indicator or 'inflation' in indicator:
                    # Keep as rates but round to reduce precision
                    anon_econ[indicator] = round(value, 1)

                elif 'loan_rate' in indicator:
                    # Normalize to index
                    base_rate = 5.0  # Assumed base rate
                    anon_econ[f"{indicator}_index"] = round((value / base_rate) * 100, 1)

        # Remove location-specific information
        if 'state' in economic_data:
            anon_econ['regional_economy'] = "Region_Southwest"

        return anon_econ

    def anonymize_agent_output(self, agent_name: str, agent_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Anonymize output from a specific agent

        Args:
            agent_name: Name of the agent
            agent_data: Agent's output data

        Returns:
            Anonymized agent output
        """
        anon_output = {
            'agent_type': agent_name.replace('Agent', '').replace('Analyser', ''),
            'confidence': agent_data.get('confidence', 0.5),
            'enrollment_impact': agent_data.get('enrollment_impact', 'neutral')
        }

        # Anonymize metrics based on agent type
        if 'metrics' in agent_data:
            if 'university' in agent_name.lower() or 'reviews' in agent_name.lower():
                anon_output['metrics'] = self.anonymize_university_metrics(agent_data['metrics'])
            elif 'economy' in agent_name.lower() or 'economic' in agent_name.lower():
                anon_output['metrics'] = self.anonymize_economic_data(agent_data['metrics'])
            else:
                # Generic anonymization for other metrics
                anon_output['metrics'] = self._generic_anonymize_metrics(agent_data['metrics'])

        # Remove any summary text that might contain identifiable information
        if 'summary' in agent_data:
            # Replace institution names in summary
            summary = agent_data['summary']
            for original, anonymized in self.mappings['institutions'].items():
                summary = summary.replace(original, anonymized)
                summary = summary.replace(original.title(), anonymized)
                summary = summary.replace(original.lower(), anonymized)
            anon_output['summary_anonymized'] = summary

        return anon_output

    def _generic_anonymize_metrics(self, metrics: Dict[str, Any]) -> Dict[str, Any]:
        """Generic anonymization for metrics"""
        anon_metrics = {}

        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                # Normalize numerical values
                if 'rate' in key.lower() or 'percentage' in key.lower():
                    anon_metrics[key] = round(value, 2)
                elif 'amount' in key.lower() or 'dollar' in key.lower():
                    # Convert to index
                    anon_metrics[f"{key}_index"] = 100  # Placeholder
                else:
                    anon_metrics[key] = value
            elif isinstance(value, str):
                # Check for location or institution names
                if any(term in value.lower() for term in ['texas', 'dallas', 'richardson', 'utd']):
                    anon_metrics[key] = "Region_Southwest_1"
                else:
                    anon_metrics[key] = value
            else:
                anon_metrics[key] = value

        return anon_metrics

    def anonymize_complete_context(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Anonymize a complete context dictionary for LLM processing

        Args:
            context: Complete context with institution, year, metrics, etc.

        Returns:
            Fully anonymized context
        """
        anon_context = {}

        # Anonymize institution
        if 'institution' in context:
            anon_context['institution_id'] = self.anonymize_institution_name(context['institution'])

        # Anonymize location
        if 'location' in context:
            anon_context['region'] = self.anonymize_location(context['location'])

        # Handle year
        if 'year' in context:
            anon_context['year'] = context['year']
            anon_context['year_offset'] = context['year'] - self.base_year

        # Anonymize enrollment if present
        if 'enrollment' in context:
            anon_context['enrollment_metrics'] = self.normalize_enrollment(
                context['enrollment'],
                context.get('year', self.base_year)
            )

        # Anonymize any agent outputs
        if 'agent_outputs' in context:
            anon_context['agent_outputs'] = {}
            for agent_name, output in context['agent_outputs'].items():
                anon_context['agent_outputs'][agent_name] = self.anonymize_agent_output(agent_name, output)

        # Anonymize historical data
        if 'historical_enrollments' in context:
            anon_context['historical_trend'] = self._anonymize_historical_trend(context['historical_enrollments'])

        return anon_context

    def _anonymize_historical_trend(self, historical_data: List[Dict]) -> List[Dict]:
        """Anonymize historical enrollment trend"""
        anon_trend = []

        for entry in historical_data:
            anon_entry = {
                'year_offset': entry['year'] - self.base_year,
                'enrollment_index': (entry['enrollment'] / self.base_values.get('enrollment', entry['enrollment'])) * 100
            }

            # Add growth rate if not first entry
            if len(anon_trend) > 0:
                prev_index = anon_trend[-1]['enrollment_index']
                anon_entry['growth_rate'] = ((anon_entry['enrollment_index'] - prev_index) / prev_index) * 100
            else:
                anon_entry['growth_rate'] = 0.0

            anon_trend.append(anon_entry)

        return anon_trend

    def save_mappings(self, filepath: str):
        """Save anonymization mappings for de-anonymization"""
        with open(filepath, 'w') as f:
            json.dump({
                'mappings': self.mappings,
                'base_values': self.base_values,
                'base_year': self.base_year,
                'timestamp': datetime.now().isoformat()
            }, f, indent=2)
        logger.info(f"Anonymization mappings saved to {filepath}")

    def load_mappings(self, filepath: str):
        """Load previously saved mappings"""
        with open(filepath, 'r') as f:
            data = json.load(f)
            self.mappings = data['mappings']
            self.base_values = data['base_values']
            self.base_year = data.get('base_year', 2008)
        logger.info(f"Anonymization mappings loaded from {filepath}")


if __name__ == "__main__":
    # Test the anonymizer
    anonymizer = DataAnonymizer()

    # Test data
    test_context = {
        'institution': 'University of Texas at Dallas',
        'location': 'Richardson, TX',
        'year': 2008,
        'enrollment': 9096,
        'metrics': {
            'graduation_rate': 0.5903,
            'admission_rate': 0.5351,
            'median_earnings': 65000,
            'reputation_score': 72.5
        }
    }

    # Anonymize
    anon_context = anonymizer.anonymize_complete_context(test_context)

    print("Original context:")
    print(json.dumps(test_context, indent=2))
    print("\nAnonymized context:")
    print(json.dumps(anon_context, indent=2))

    # Save mappings
    anonymizer.save_mappings('rolling_predictions/anonymization/test_mappings.json')