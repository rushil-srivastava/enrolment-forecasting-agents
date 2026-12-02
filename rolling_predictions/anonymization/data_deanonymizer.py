#!/usr/bin/env python3
"""
Data De-anonymization Module
Converts anonymized predictions back to actual values
"""

import json
from typing import Dict, Any, List, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataDeanonymizer:
    """Handles de-anonymization of predictions and data"""

    def __init__(self, mappings_file: Optional[str] = None):
        """
        Initialize the de-anonymizer

        Args:
            mappings_file: Path to the mappings file from anonymization
        """
        self.mappings = {}
        self.reverse_mappings = {}
        self.base_values = {}
        self.base_year = 2008

        if mappings_file:
            self.load_mappings(mappings_file)

    def load_mappings(self, filepath: str):
        """
        Load anonymization mappings for reversal

        Args:
            filepath: Path to the mappings JSON file
        """
        try:
            with open(filepath, 'r') as f:
                data = json.load(f)
                self.mappings = data['mappings']
                self.base_values = data['base_values']
                self.base_year = data.get('base_year', 2008)

                # Create reverse mappings
                self._create_reverse_mappings()

            logger.info(f"De-anonymization mappings loaded from {filepath}")
        except Exception as e:
            logger.error(f"Failed to load mappings: {e}")
            raise

    def _create_reverse_mappings(self):
        """Create reverse mappings for efficient lookup"""
        for category, mapping in self.mappings.items():
            self.reverse_mappings[category] = {v: k for k, v in mapping.items()}

    def deanonymize_institution(self, anon_institution: str) -> str:
        """
        Convert anonymized institution back to real name

        Args:
            anon_institution: Anonymized institution identifier

        Returns:
            Original institution name
        """
        if 'institutions' in self.reverse_mappings:
            if anon_institution in self.reverse_mappings['institutions']:
                # Get the normalized name
                normalized = self.reverse_mappings['institutions'][anon_institution]
                # Convert back to standard format
                if "UNIVERSITY OF TEXAS AT DALLAS" in normalized:
                    return "University of Texas at Dallas"
                return normalized.title()
        return anon_institution

    def deanonymize_location(self, anon_location: str) -> str:
        """
        Convert anonymized location back to real location

        Args:
            anon_location: Anonymized location identifier

        Returns:
            Original location
        """
        if 'locations' in self.reverse_mappings:
            if anon_location in self.reverse_mappings['locations']:
                return self.reverse_mappings['locations'][anon_location]
        return anon_location

    def deanonymize_enrollment(self, anon_enrollment: Dict[str, Any], year: int) -> int:
        """
        Convert anonymized enrollment metrics back to actual enrollment

        Args:
            anon_enrollment: Anonymized enrollment metrics
            year: Year of the prediction

        Returns:
            Actual enrollment number
        """
        if 'enrollment' not in self.base_values:
            logger.warning("No base enrollment value found for de-anonymization")
            return 0

        # Use enrollment index to calculate actual value
        if 'enrollment_index' in anon_enrollment:
            enrollment_index = anon_enrollment['enrollment_index']
            actual_enrollment = (enrollment_index / 100.0) * self.base_values['enrollment']
            return int(round(actual_enrollment))

        # Fallback to normalized value
        if 'enrollment_normalized' in anon_enrollment:
            return int(anon_enrollment['enrollment_normalized'] * 10000)

        # If we have growth rate and previous year's value
        if 'enrollment_growth_rate' in anon_enrollment and hasattr(self, '_last_enrollment'):
            growth_rate = anon_enrollment['enrollment_growth_rate'] / 100.0
            return int(self._last_enrollment * (1 + growth_rate))

        logger.warning(f"Could not de-anonymize enrollment for year {year}")
        return 0

    def deanonymize_prediction(self, anon_prediction: Dict[str, Any], year: int) -> Dict[str, Any]:
        """
        De-anonymize a complete prediction

        Args:
            anon_prediction: Anonymized prediction from the model
            year: Year of the prediction

        Returns:
            De-anonymized prediction with actual values
        """
        deanon_prediction = {
            'year': year,
            'timestamp': anon_prediction.get('timestamp', ''),
            'model_confidence': anon_prediction.get('confidence', 0.5)
        }

        # De-anonymize institution if present
        if 'institution_id' in anon_prediction:
            deanon_prediction['institution'] = self.deanonymize_institution(
                anon_prediction['institution_id']
            )

        # De-anonymize the predicted enrollment
        if 'predicted_enrollment' in anon_prediction:
            if isinstance(anon_prediction['predicted_enrollment'], dict):
                deanon_prediction['predicted_enrollment'] = self.deanonymize_enrollment(
                    anon_prediction['predicted_enrollment'],
                    year
                )
            elif isinstance(anon_prediction['predicted_enrollment'], (int, float)):
                # Handle cases where model returns index directly
                enrollment_index = anon_prediction['predicted_enrollment']
                if enrollment_index > 10:  # Likely an index (>10 means it's not normalized 0-1)
                    actual_enrollment = (enrollment_index / 100.0) * self.base_values['enrollment']
                else:  # Likely normalized (0-1 or similar)
                    actual_enrollment = enrollment_index * 10000
                deanon_prediction['predicted_enrollment'] = int(round(actual_enrollment))

        # Store for next iteration
        if 'predicted_enrollment' in deanon_prediction:
            self._last_enrollment = deanon_prediction['predicted_enrollment']

        # De-anonymize location if present
        if 'region' in anon_prediction:
            deanon_prediction['location'] = self.deanonymize_location(anon_prediction['region'])

        # Copy over analysis and reasoning (usually doesn't contain sensitive info)
        for key in ['reasoning', 'factors', 'trend_analysis', 'anomalies_detected']:
            if key in anon_prediction:
                deanon_prediction[key] = anon_prediction[key]

        return deanon_prediction

    def deanonymize_metrics(self, anon_metrics: Dict[str, Any], metric_type: str = 'university') -> Dict[str, Any]:
        """
        De-anonymize metrics based on type

        Args:
            anon_metrics: Anonymized metrics
            metric_type: Type of metrics ('university', 'economic', etc.)

        Returns:
            De-anonymized metrics
        """
        deanon_metrics = {}

        if metric_type == 'university':
            # Convert percentiles back to approximate rates
            if 'graduation_percentile' in anon_metrics:
                percentile = anon_metrics['graduation_percentile']
                # Approximate conversion
                if percentile >= 90:
                    deanon_metrics['graduation_rate'] = 0.85
                elif percentile >= 75:
                    deanon_metrics['graduation_rate'] = 0.75
                elif percentile >= 60:
                    deanon_metrics['graduation_rate'] = 0.65
                elif percentile >= 45:
                    deanon_metrics['graduation_rate'] = 0.55
                else:
                    deanon_metrics['graduation_rate'] = 0.45

            # Convert selectivity category back to rate
            if 'selectivity_category' in anon_metrics:
                category = anon_metrics['selectivity_category']
                if category == "highly_selective":
                    deanon_metrics['admission_rate'] = 0.20
                elif category == "selective":
                    deanon_metrics['admission_rate'] = 0.40
                elif category == "moderately_selective":
                    deanon_metrics['admission_rate'] = 0.60
                else:
                    deanon_metrics['admission_rate'] = 0.80

            # Convert earnings index back to dollars
            if 'earnings_index' in anon_metrics:
                state_median = 50000
                deanon_metrics['median_earnings'] = int(
                    (anon_metrics['earnings_index'] / 100.0) * state_median
                )

            # Keep reputation index as-is (already 0-100)
            if 'reputation_index' in anon_metrics:
                deanon_metrics['reputation_score'] = anon_metrics['reputation_index']

        elif metric_type == 'economic':
            # Convert categories back to approximate values
            if 'unemployment_rate_category' in anon_metrics:
                category = anon_metrics['unemployment_rate_category']
                if category == "very_low":
                    deanon_metrics['unemployment_rate'] = 3.0
                elif category == "low":
                    deanon_metrics['unemployment_rate'] = 5.0
                elif category == "moderate":
                    deanon_metrics['unemployment_rate'] = 7.0
                else:
                    deanon_metrics['unemployment_rate'] = 9.0

            # Keep growth and inflation rates as-is
            for key in ['gdp_growth', 'inflation_rate']:
                if key in anon_metrics:
                    deanon_metrics[key] = anon_metrics[key]

            # Convert loan rate index back to rate
            if 'student_loan_rate_index' in anon_metrics:
                base_rate = 5.0
                deanon_metrics['student_loan_rate'] = (anon_metrics['student_loan_rate_index'] / 100.0) * base_rate

        return deanon_metrics

    def deanonymize_batch_predictions(self, anon_predictions: List[Dict], years: List[int]) -> List[Dict]:
        """
        De-anonymize multiple predictions

        Args:
            anon_predictions: List of anonymized predictions
            years: Corresponding years for each prediction

        Returns:
            List of de-anonymized predictions
        """
        deanon_predictions = []

        for anon_pred, year in zip(anon_predictions, years):
            deanon_pred = self.deanonymize_prediction(anon_pred, year)
            deanon_predictions.append(deanon_pred)

        return deanon_predictions

    def save_deanonymized_results(self, results: List[Dict], filepath: str):
        """
        Save de-anonymized results to file

        Args:
            results: De-anonymized prediction results
            filepath: Path to save the results
        """
        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2)
        logger.info(f"De-anonymized results saved to {filepath}")


if __name__ == "__main__":
    # Test de-anonymization
    import sys
    import os
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    from anonymization.data_anonymizer import DataAnonymizer

    # First, create some anonymized data
    anonymizer = DataAnonymizer()

    test_data = {
        'institution': 'University of Texas at Dallas',
        'location': 'Richardson, TX',
        'year': 2009,
        'enrollment': 9202
    }

    anon_data = anonymizer.anonymize_complete_context(test_data)
    anonymizer.save_mappings('rolling_predictions/anonymization/test_mappings.json')

    print("Anonymized data:")
    print(json.dumps(anon_data, indent=2))

    # Now de-anonymize
    deanonymizer = DataDeanonymizer('rolling_predictions/anonymization/test_mappings.json')

    # Create a mock prediction
    mock_prediction = {
        'institution_id': 'Institution_Alpha',
        'region': 'Region_Southwest_1',
        'predicted_enrollment': {
            'enrollment_index': 101.1,
            'enrollment_growth_rate': 1.1
        },
        'confidence': 0.85
    }

    deanon_prediction = deanonymizer.deanonymize_prediction(mock_prediction, 2009)

    print("\nDe-anonymized prediction:")
    print(json.dumps(deanon_prediction, indent=2))