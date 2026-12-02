#!/usr/bin/env python3
"""
Visualization Module for Rolling Predictions
Creates plots comparing predicted vs actual enrollment values
"""

import json
import sys
import os
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.dates import YearLocator
import seaborn as sns
import numpy as np
from typing import Dict, List, Optional

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 8)
plt.rcParams['font.size'] = 11


class PredictionVisualizer:
    """Create visualizations for enrollment predictions"""

    def __init__(self, predictions_file: str = None, enrollment_file: str = None):
        """
        Initialize the visualizer

        Args:
            predictions_file: Path to prediction results JSON
            enrollment_file: Path to actual enrollment CSV
        """
        if predictions_file is None:
            predictions_file = str(
                project_root / "rolling_predictions" / "data" / "prediction_results.json"
            )
        if enrollment_file is None:
            enrollment_file = str(
                project_root / "rolling_predictions" / "data" / "utd_enrollment_clean.csv"
            )

        self.predictions_file = predictions_file
        self.enrollment_file = enrollment_file

        # Load data
        self.predictions_data = self._load_predictions()
        self.enrollment_data = self._load_enrollment()

    def _load_predictions(self) -> Dict:
        """Load prediction results"""
        try:
            with open(self.predictions_file, 'r') as f:
                return json.load(f)
        except Exception as e:
            print(f"Error loading predictions: {e}")
            return {}

    def _load_enrollment(self) -> pd.DataFrame:
        """Load actual enrollment data"""
        try:
            return pd.read_csv(self.enrollment_file)
        except Exception as e:
            print(f"Error loading enrollment: {e}")
            return pd.DataFrame()

    def plot_predictions_vs_actual(self, output_file: str = None):
        """
        Create main plot comparing predictions to actual enrollment

        Args:
            output_file: Path to save the plot
        """
        if output_file is None:
            output_file = str(project_root / "rolling_predictions" / "outputs" / "prediction_plot.png")

        # Prepare data
        predictions = self.predictions_data.get('predictions', [])
        if not predictions:
            print("No predictions found to plot")
            return

        # Extract data for plotting
        years = []
        predicted_values = []
        actual_values = []
        confidence_scores = []

        for pred in predictions:
            if pred.get('actual_enrollment'):
                years.append(pred['year'])
                predicted_values.append(pred['predicted_enrollment'])
                actual_values.append(pred['actual_enrollment'])
                confidence_scores.append(pred.get('confidence', 0.5))

        # Also add historical data before predictions
        historical_years = []
        historical_values = []
        for year in range(2008, min(years) if years else 2009):
            year_data = self.enrollment_data[self.enrollment_data['year'] == year]
            if not year_data.empty:
                historical_years.append(year)
                historical_values.append(int(year_data.iloc[0]['actual_enrollment']))

        # Create figure with subplots
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), height_ratios=[3, 1])

        # Main plot: Predictions vs Actual
        ax1.set_title('UT Dallas Enrollment: Rolling Predictions vs Actual', fontsize=16, fontweight='bold')

        # Plot historical data
        if historical_years:
            ax1.plot(historical_years, historical_values, 'o-', color='gray',
                    label='Historical Data', linewidth=2, markersize=8)

        # Plot actual enrollment
        all_actual_years = historical_years + years
        all_actual_values = historical_values + actual_values
        ax1.plot(years, actual_values, 'o-', color='blue',
                label='Actual Enrollment', linewidth=2.5, markersize=8)

        # Plot predictions
        ax1.plot(years, predicted_values, 's--', color='red', alpha=0.7,
                label='Predicted Enrollment', linewidth=2, markersize=7)

        # Add confidence bands (simplified based on confidence scores)
        if confidence_scores:
            confidence_array = np.array(confidence_scores)
            predicted_array = np.array(predicted_values)

            # Create bands based on confidence (higher confidence = narrower band)
            upper_bound = predicted_array * (1 + 0.1 * (1 - confidence_array))
            lower_bound = predicted_array * (1 - 0.1 * (1 - confidence_array))

            ax1.fill_between(years, lower_bound, upper_bound, alpha=0.2, color='red',
                            label='Prediction Confidence Band')

        # Mark significant events
        # COVID-19 pandemic
        if 2020 in all_actual_years:
            ax1.axvline(x=2020, color='orange', linestyle=':', alpha=0.5, linewidth=1.5)
            ax1.text(2020, ax1.get_ylim()[1] * 0.95, 'COVID-19', rotation=90,
                    verticalalignment='bottom', color='orange', fontsize=10)

        # Formatting
        ax1.set_xlabel('Year', fontsize=12)
        ax1.set_ylabel('Enrollment (Number of Students)', fontsize=12)
        ax1.legend(loc='upper left', frameon=True, shadow=True)
        ax1.grid(True, alpha=0.3)

        # Format y-axis with thousands separator
        ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{int(x):,}'))

        # Set x-axis to show all years
        all_years = sorted(set(historical_years + years))
        ax1.set_xticks(all_years)
        ax1.set_xticklabels([str(y) for y in all_years], rotation=45)

        # Second plot: Prediction Error Over Time
        ax2.set_title('Prediction Error Over Time', fontsize=14, fontweight='bold')

        if years and predicted_values and actual_values:
            errors = [p - a for p, a in zip(predicted_values, actual_values)]
            error_percentages = [(p - a) / a * 100 for p, a in zip(predicted_values, actual_values)]

            # Bar plot of percentage errors
            colors = ['green' if abs(e) < 5 else 'yellow' if abs(e) < 10 else 'red'
                     for e in error_percentages]
            bars = ax2.bar(years, error_percentages, color=colors, alpha=0.7)

            # Add value labels on bars
            for bar, err in zip(bars, error_percentages):
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height,
                        f'{err:.1f}%', ha='center', va='bottom' if height > 0 else 'top',
                        fontsize=9)

            # Add reference lines
            ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
            ax2.axhline(y=5, color='green', linestyle='--', alpha=0.3, linewidth=0.5)
            ax2.axhline(y=-5, color='green', linestyle='--', alpha=0.3, linewidth=0.5)
            ax2.axhline(y=10, color='orange', linestyle='--', alpha=0.3, linewidth=0.5)
            ax2.axhline(y=-10, color='orange', linestyle='--', alpha=0.3, linewidth=0.5)

            ax2.set_xlabel('Year', fontsize=12)
            ax2.set_ylabel('Prediction Error (%)', fontsize=12)
            ax2.set_xticks(years)
            ax2.set_xticklabels([str(y) for y in years], rotation=45)
            ax2.grid(True, alpha=0.3)

            # Add legend for error bands
            green_patch = mpatches.Patch(color='green', alpha=0.7, label='< 5% error')
            yellow_patch = mpatches.Patch(color='yellow', alpha=0.7, label='5-10% error')
            red_patch = mpatches.Patch(color='red', alpha=0.7, label='> 10% error')
            ax2.legend(handles=[green_patch, yellow_patch, red_patch], loc='upper right')

        plt.tight_layout()

        # Save figure
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"Saved plot to {output_file}")

        # Also save as PDF for better quality
        pdf_file = output_file.replace('.png', '.pdf')
        plt.savefig(pdf_file, bbox_inches='tight')
        print(f"Saved PDF version to {pdf_file}")

        plt.show()

    def plot_error_analysis(self, output_file: str = None):
        """
        Create detailed error analysis plots

        Args:
            output_file: Path to save the plot
        """
        if output_file is None:
            output_file = str(project_root / "rolling_predictions" / "outputs" / "error_analysis.png")

        predictions = self.predictions_data.get('predictions', [])
        if not predictions:
            print("No predictions found for error analysis")
            return

        # Prepare data
        years = []
        errors = []
        error_percentages = []
        training_sizes = []
        confidence_scores = []

        for pred in predictions:
            if pred.get('actual_enrollment') and pred.get('error_percentage') is not None:
                years.append(pred['year'])
                errors.append(abs(pred['error']))
                error_percentages.append(abs(pred['error_percentage']))
                training_sizes.append(pred.get('training_size', 1))
                confidence_scores.append(pred.get('confidence', 0.5))

        if not years:
            print("No prediction errors to analyze")
            return

        # Create figure with multiple subplots
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Enrollment Prediction Error Analysis', fontsize=16, fontweight='bold')

        # 1. Absolute Error Over Time
        ax1 = axes[0, 0]
        ax1.plot(years, errors, 'o-', color='red', linewidth=2, markersize=8)
        ax1.set_title('Absolute Error Over Time')
        ax1.set_xlabel('Year')
        ax1.set_ylabel('Absolute Error (Students)')
        ax1.grid(True, alpha=0.3)
        ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{int(x):,}'))

        # 2. Error Percentage vs Training Size
        ax2 = axes[0, 1]
        scatter = ax2.scatter(training_sizes, error_percentages, c=confidence_scores,
                            cmap='RdYlGn', s=100, alpha=0.7)
        ax2.set_title('Prediction Accuracy vs Training Data Size')
        ax2.set_xlabel('Number of Training Years')
        ax2.set_ylabel('Absolute Error (%)')
        ax2.grid(True, alpha=0.3)
        plt.colorbar(scatter, ax=ax2, label='Confidence Score')

        # Add trend line
        if len(training_sizes) > 1:
            z = np.polyfit(training_sizes, error_percentages, 1)
            p = np.poly1d(z)
            ax2.plot(training_sizes, p(training_sizes), "r--", alpha=0.5, label='Trend')
            ax2.legend()

        # 3. Error Distribution
        ax3 = axes[1, 0]
        ax3.hist(error_percentages, bins=10, color='skyblue', edgecolor='black', alpha=0.7)
        ax3.axvline(np.mean(error_percentages), color='red', linestyle='--',
                   linewidth=2, label=f'Mean: {np.mean(error_percentages):.1f}%')
        ax3.axvline(np.median(error_percentages), color='green', linestyle='--',
                   linewidth=2, label=f'Median: {np.median(error_percentages):.1f}%')
        ax3.set_title('Error Distribution')
        ax3.set_xlabel('Absolute Error (%)')
        ax3.set_ylabel('Frequency')
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # 4. Cumulative Error
        ax4 = axes[1, 1]
        cumulative_error = np.cumsum(errors)
        ax4.plot(years, cumulative_error, 'o-', color='purple', linewidth=2, markersize=8)
        ax4.fill_between(years, 0, cumulative_error, alpha=0.3, color='purple')
        ax4.set_title('Cumulative Absolute Error')
        ax4.set_xlabel('Year')
        ax4.set_ylabel('Cumulative Error (Students)')
        ax4.grid(True, alpha=0.3)
        ax4.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{int(x):,}'))

        plt.tight_layout()

        # Save figure
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"Saved error analysis to {output_file}")

        plt.show()

    def create_summary_table(self, output_file: str = None):
        """
        Create a summary table of predictions

        Args:
            output_file: Path to save the table
        """
        if output_file is None:
            output_file = str(project_root / "rolling_predictions" / "outputs" / "summary_table.png")

        predictions = self.predictions_data.get('predictions', [])
        if not predictions:
            print("No predictions found for summary")
            return

        # Prepare data for table
        table_data = []
        for pred in predictions[:10]:  # Limit to first 10 for readability
            if pred.get('actual_enrollment'):
                table_data.append([
                    pred['year'],
                    f"{pred['predicted_enrollment']:,}",
                    f"{pred['actual_enrollment']:,}",
                    f"{pred.get('error', 0):+,}",
                    f"{pred.get('error_percentage', 0):+.1f}%",
                    f"{pred.get('confidence', 0):.2f}"
                ])

        if not table_data:
            print("No complete predictions for summary table")
            return

        # Create figure and table
        fig, ax = plt.subplots(figsize=(12, len(table_data) * 0.5 + 2))
        ax.axis('tight')
        ax.axis('off')

        # Create table
        columns = ['Year', 'Predicted', 'Actual', 'Error', 'Error %', 'Confidence']
        table = ax.table(cellText=table_data, colLabels=columns,
                        cellLoc='center', loc='center')

        # Style the table
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1.2, 1.5)

        # Color code based on error percentage
        for i, row in enumerate(table_data):
            error_pct = float(row[4].replace('%', '').replace('+', ''))
            if abs(error_pct) < 5:
                color = '#90EE90'  # Light green
            elif abs(error_pct) < 10:
                color = '#FFFFE0'  # Light yellow
            else:
                color = '#FFB6C1'  # Light red

            for j in range(len(columns)):
                table[(i + 1, j)].set_facecolor(color)

        # Header styling
        for j in range(len(columns)):
            table[(0, j)].set_facecolor('#4CAF50')
            table[(0, j)].set_text_props(weight='bold', color='white')

        plt.title('UT Dallas Enrollment Prediction Summary', fontsize=14, fontweight='bold', pad=20)

        # Save figure
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"Saved summary table to {output_file}")

        plt.show()


def main():
    """Main execution function"""
    print("\n" + "=" * 60)
    print("GENERATING PREDICTION VISUALIZATIONS")
    print("=" * 60)

    # Initialize visualizer
    visualizer = PredictionVisualizer()

    # Check if predictions exist
    if not visualizer.predictions_data:
        print("\n⚠️  No prediction results found!")
        print("Please run rolling_enrollment_predictor.py first to generate predictions.")
        return

    # Create visualizations
    print("\n1. Creating main prediction plot...")
    visualizer.plot_predictions_vs_actual()

    print("\n2. Creating error analysis plots...")
    visualizer.plot_error_analysis()

    print("\n3. Creating summary table...")
    visualizer.create_summary_table()

    print("\n✅ Visualization complete!")
    print("Plots saved in: rolling_predictions/outputs/")


if __name__ == "__main__":
    main()