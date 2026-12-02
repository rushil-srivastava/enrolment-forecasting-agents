#!/usr/bin/env python3
"""
Base Sub-Agent Class
All sub-agents inherit from this base class
"""

from abc import ABC, abstractmethod
from typing import Dict, Any
import logging

logging.basicConfig(level=logging.INFO)


class BaseSubAgent(ABC):
    """
    Base class for all sub-agents in the forecasting system.

    Each sub-agent:
    1. Works independently on its domain
    2. Returns standardized output format
    3. Does NOT coordinate with other agents
    """

    def __init__(self, name: str):
        """
        Initialize sub-agent

        Args:
            name: Agent name for logging
        """
        self.name = name
        self.logger = logging.getLogger(f"SubAgent.{name}")

    @abstractmethod
    def analyze(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Perform domain-specific analysis

        Args:
            context: Dictionary containing:
                - institution: str (e.g., "Texas A&M University")
                - year: int (e.g., 2023)
                - state: str (e.g., "Texas")
                - Any other relevant context

        Returns:
            Dictionary with STANDARDIZED format:
            {
                'agent_name': str,
                'summary': str,  # Natural language summary
                'enrollment_impact': str,  # "positive", "negative", "neutral"
                'confidence': float,  # 0.0 to 1.0
                'metrics': dict,  # Domain-specific metrics
                'raw_data': dict  # Original data used
            }
        """
        pass

    def validate_output(self, output: Dict[str, Any]) -> bool:
        """
        Validate that output follows standardized format

        Args:
            output: Agent output to validate

        Returns:
            True if valid, False otherwise
        """
        required_keys = ['agent_name', 'summary', 'enrollment_impact', 'confidence', 'metrics']

        for key in required_keys:
            if key not in output:
                self.logger.error(f"Missing required key: {key}")
                return False

        # Validate confidence range
        if not 0.0 <= output['confidence'] <= 1.0:
            self.logger.error(f"Confidence must be between 0 and 1, got {output['confidence']}")
            return False

        # Validate enrollment impact
        valid_impacts = ['positive', 'negative', 'neutral']
        if output['enrollment_impact'] not in valid_impacts:
            self.logger.error(f"enrollment_impact must be one of {valid_impacts}")
            return False

        return True

    def run(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Run analysis with validation

        Args:
            context: Analysis context

        Returns:
            Validated output
        """
        self.logger.info(f"Starting analysis for {context.get('institution', 'unknown')}")

        try:
            output = self.analyze(context)

            if not self.validate_output(output):
                raise ValueError(f"Output validation failed for {self.name}")

            self.logger.info(f"Analysis complete. Impact: {output['enrollment_impact']}, Confidence: {output['confidence']:.2f}")
            return output

        except Exception as e:
            self.logger.error(f"Analysis failed: {str(e)}")
            raise
