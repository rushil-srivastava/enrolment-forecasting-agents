"""
Compare Rolling (Cumulative) vs Single-Year Predictions for any University
Creates comprehensive comparison visualizations
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json

def create_comparison_visualization(university_name="University of Texas at Dallas"):
    """Create detailed comparison between rolling and single-year predictions for any university

    Args:
        university_name: Name of the university to analyze
    """

    base_path = Path(__file__).parent.parent

    # Create directory names based on university name
    uni_dir_name = university_name.replace(" ", "_").replace("&", "")

    # Load rolling predictions (cumulative)
    rolling_path = base_path / f"outputs/{uni_dir_name}"
    if not rolling_path.exists() or not (rolling_path / "predictions.csv").exists():
        print(f"❌ Rolling predictions not found for {university_name}")
        print(f"   Looking in: {rolling_path}")
        return None, None, None

    rolling_df = pd.read_csv(rolling_path / "predictions.csv")

    # Standardize column names
    if 'error_pct' in rolling_df.columns and 'abs_error_pct' not in rolling_df.columns:
        rolling_df['abs_error_pct'] = rolling_df['error_pct'].abs()

    # Try to load statistics, but calculate if not found
    stats_path = rolling_path / "statistics.json"
    if stats_path.exists():
        with open(stats_path, 'r') as f:
            rolling_stats = json.load(f)
    else:
        # Calculate statistics from the dataframe
        rolling_stats = {
            'mape': rolling_df['abs_error_pct'].mean() if 'abs_error_pct' in rolling_df.columns else 0,
            'total_predictions': len(rolling_df),
            'best_error': rolling_df['abs_error_pct'].min() if 'abs_error_pct' in rolling_df.columns else 0,
            'worst_error': rolling_df['abs_error_pct'].max() if 'abs_error_pct' in rolling_df.columns else 0
        }

    # Load single-year predictions (agent-based)
    single_path = base_path / f"outputs/agent_single_year_{uni_dir_name}"
    if not single_path.exists() or not (single_path / "predictions.csv").exists():
        print(f"❌ Single-year predictions not found for {university_name}")
        print(f"   Looking in: {single_path}")
        return None, None, None

    single_df = pd.read_csv(single_path / "predictions.csv")

    # Try to load statistics, but calculate if not found
    stats_path = single_path / "statistics.json"
    if stats_path.exists():
        with open(stats_path, 'r') as f:
            single_stats = json.load(f)
    else:
        # Calculate statistics from the dataframe
        single_stats = {
            'mape': single_df['abs_error_pct'].mean() if 'abs_error_pct' in single_df.columns else 0,
            'total_predictions': len(single_df),
            'best_error': single_df['abs_error_pct'].min() if 'abs_error_pct' in single_df.columns else 0,
            'worst_error': single_df['abs_error_pct'].max() if 'abs_error_pct' in single_df.columns else 0
        }

    # Merge the dataframes for comparison
    comparison_df = rolling_df.merge(
        single_df[['year', 'predicted', 'abs_error_pct']],
        on='year',
        suffixes=('_rolling', '_single')
    )

    # Create the visualization
    fig = plt.figure(figsize=(18, 12))

    # Main title
    fig.suptitle(f'{university_name}: Rolling vs Single-Year Prediction Comparison',
                 fontsize=18, fontweight='bold', y=1.02)

    # Create 6 subplots
    gs = fig.add_gridspec(3, 3, height_ratios=[1.5, 1, 1], width_ratios=[1, 1, 1])

    # 1. Top panel: Enrollment predictions over time (spans all columns)
    ax1 = fig.add_subplot(gs[0, :])

    # Plot actual enrollment
    ax1.plot(comparison_df['year'], comparison_df['actual'], 'o-', color='blue',
             linewidth=3, markersize=8, label='Actual Enrollment', zorder=3)

    # Plot rolling predictions
    ax1.plot(comparison_df['year'], comparison_df['predicted_rolling'], 's--',
             color='green', linewidth=2, markersize=6, alpha=0.8,
             label=f'Mathematical Rolling (Cumulative Data) - MAPE: {rolling_stats["mape"]:.2f}%', zorder=2)

    # Plot single-year predictions
    ax1.plot(comparison_df['year'], comparison_df['predicted_single'], '^--',
             color='red', linewidth=2, markersize=6, alpha=0.8,
             label=f'Agent-based Single-Year (Previous Year Only) - MAPE: {single_stats["mape"]:.2f}%', zorder=2)

    # Add shaded regions for better visualization
    ax1.fill_between(comparison_df['year'], comparison_df['actual'],
                     comparison_df['predicted_rolling'], alpha=0.1, color='green')
    ax1.fill_between(comparison_df['year'], comparison_df['actual'],
                     comparison_df['predicted_single'], alpha=0.1, color='red')

    ax1.set_xlabel('Year', fontsize=12)
    ax1.set_ylabel('Enrollment', fontsize=12)
    ax1.set_title('Enrollment Predictions Comparison', fontsize=14, pad=10)
    ax1.legend(loc='upper left', fontsize=11)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(comparison_df['year'].min() - 0.5, comparison_df['year'].max() + 0.5)

    # 2. Middle Left: Error comparison by year
    ax2 = fig.add_subplot(gs[1, 0])

    x = np.arange(len(comparison_df))
    width = 0.35

    bars1 = ax2.bar(x - width/2, comparison_df['abs_error_pct_rolling'].abs(), width,
                    label='Rolling', color='green', alpha=0.7)
    bars2 = ax2.bar(x + width/2, comparison_df['abs_error_pct_single'], width,
                    label='Single-Year', color='red', alpha=0.7)

    # Color bars based on error magnitude
    for bars in [bars1, bars2]:
        errors = comparison_df['abs_error_pct_rolling'].abs() if bars == bars1 else comparison_df['abs_error_pct_single']
        for bar, error in zip(bars, errors):
            if error < 2:
                bar.set_facecolor('darkgreen')
            elif error < 5:
                bar.set_facecolor('orange')
            else:
                bar.set_facecolor('darkred')

    ax2.set_xlabel('Year Index', fontsize=10)
    ax2.set_ylabel('Absolute Error (%)', fontsize=10)
    ax2.set_title('Error by Year', fontsize=12)
    ax2.legend(loc='upper right', fontsize=9)
    ax2.grid(True, alpha=0.3, axis='y')

    # 3. Middle Center: Error difference (Single-Year - Rolling)
    ax3 = fig.add_subplot(gs[1, 1])

    error_diff = comparison_df['abs_error_pct_single'] - comparison_df['abs_error_pct_rolling'].abs()
    colors = ['green' if d < 0 else 'red' for d in error_diff]
    bars = ax3.bar(range(len(error_diff)), error_diff, color=colors, alpha=0.7)

    ax3.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
    ax3.set_xlabel('Year Index', fontsize=10)
    ax3.set_ylabel('Error Difference (%)', fontsize=10)
    ax3.set_title('Single-Year minus Rolling Error\n(Green = Single better, Red = Rolling better)', fontsize=11)
    ax3.grid(True, alpha=0.3, axis='y')

    # 4. Middle Right: Cumulative error over time
    ax4 = fig.add_subplot(gs[1, 2])

    cumulative_rolling = comparison_df['abs_error_pct_rolling'].abs().cumsum() / np.arange(1, len(comparison_df) + 1)
    cumulative_single = comparison_df['abs_error_pct_single'].cumsum() / np.arange(1, len(comparison_df) + 1)

    ax4.plot(comparison_df['year'], cumulative_rolling, 'o-', color='green',
             label='Rolling', linewidth=2, markersize=5)
    ax4.plot(comparison_df['year'], cumulative_single, 's-', color='red',
             label='Single-Year', linewidth=2, markersize=5)

    ax4.set_xlabel('Year', fontsize=10)
    ax4.set_ylabel('Cumulative Avg Error (%)', fontsize=10)
    ax4.set_title('Cumulative Average Error', fontsize=12)
    ax4.legend(loc='upper right', fontsize=9)
    ax4.grid(True, alpha=0.3)

    # 5. Bottom Left: Error distribution comparison
    ax5 = fig.add_subplot(gs[2, 0])

    # Create violin plot
    data_to_plot = [comparison_df['abs_error_pct_rolling'].abs().values,
                    comparison_df['abs_error_pct_single'].values]

    parts = ax5.violinplot(data_to_plot, positions=[1, 2], widths=0.6,
                           showmeans=True, showmedians=True)

    colors = ['green', 'red']
    for pc, color in zip(parts['bodies'], colors):
        pc.set_facecolor(color)
        pc.set_alpha(0.5)

    ax5.set_xticks([1, 2])
    ax5.set_xticklabels(['Rolling', 'Single-Year'])
    ax5.set_ylabel('Absolute Error (%)', fontsize=10)
    ax5.set_title('Error Distribution', fontsize=12)
    ax5.grid(True, alpha=0.3, axis='y')

    # 6. Bottom Center: Method advantages by year
    ax6 = fig.add_subplot(gs[2, 1])

    # Calculate which method was better each year
    better_method = ['Rolling' if abs(r) < abs(s) else 'Single-Year'
                    for r, s in zip(comparison_df['abs_error_pct_rolling'],
                                  comparison_df['abs_error_pct_single'])]

    rolling_wins = better_method.count('Rolling')
    single_wins = better_method.count('Single-Year')

    # Create pie chart
    sizes = [rolling_wins, single_wins]
    colors = ['green', 'red']
    explode = (0.05, 0.05)

    ax6.pie(sizes, labels=['Rolling', 'Single-Year'], colors=colors,
            explode=explode, autopct='%1.1f%%', startangle=90)
    ax6.set_title('Years Each Method Performed Better', fontsize=12)

    # 7. Bottom Right: Summary statistics table
    ax7 = fig.add_subplot(gs[2, 2])
    ax7.axis('off')

    # Create comparison table
    summary_data = {
        'Metric': [
            'MAPE (%)',
            'Median Error (%)',
            'Std Dev (%)',
            'Best Year (%)',
            'Worst Year (%)',
            'Years < 3% Error',
            'Years < 5% Error'
        ],
        'Rolling': [
            f"{rolling_stats['mape']:.2f}",
            f"{comparison_df['abs_error_pct_rolling'].abs().median():.2f}",
            f"{comparison_df['abs_error_pct_rolling'].abs().std():.2f}",
            f"{comparison_df['abs_error_pct_rolling'].abs().min():.2f}",
            f"{comparison_df['abs_error_pct_rolling'].abs().max():.2f}",
            f"{sum(comparison_df['abs_error_pct_rolling'].abs() < 3)}",
            f"{sum(comparison_df['abs_error_pct_rolling'].abs() < 5)}"
        ],
        'Single-Year': [
            f"{single_stats['mape']:.2f}",
            f"{comparison_df['abs_error_pct_single'].median():.2f}",
            f"{comparison_df['abs_error_pct_single'].std():.2f}",
            f"{comparison_df['abs_error_pct_single'].min():.2f}",
            f"{comparison_df['abs_error_pct_single'].max():.2f}",
            f"{sum(comparison_df['abs_error_pct_single'] < 3)}",
            f"{sum(comparison_df['abs_error_pct_single'] < 5)}"
        ]
    }

    table_df = pd.DataFrame(summary_data)

    # Create table
    table = ax7.table(cellText=table_df.values,
                     colLabels=table_df.columns,
                     cellLoc='center',
                     loc='center',
                     colWidths=[0.4, 0.3, 0.3])

    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.5)

    # Style the header
    for i in range(len(table_df.columns)):
        table[(0, i)].set_facecolor('#40466e')
        table[(0, i)].set_text_props(weight='bold', color='white')

    # Color code cells based on better performance
    for i in range(1, len(table_df) + 1):
        for j in range(1, 3):
            if i <= 5:  # For error metrics, lower is better
                val_rolling = float(table_df.iloc[i-1, 1].replace('%', ''))
                val_single = float(table_df.iloc[i-1, 2].replace('%', ''))
                if val_rolling < val_single:
                    table[(i, 1)].set_facecolor('#90EE90')
                    table[(i, 2)].set_facecolor('#FFB6C1')
                else:
                    table[(i, 1)].set_facecolor('#FFB6C1')
                    table[(i, 2)].set_facecolor('#90EE90')

    ax7.set_title('Performance Summary', fontsize=12)

    # Add overall conclusion
    winner = "Rolling (Cumulative)" if rolling_stats['mape'] < single_stats['mape'] else "Single-Year (Agent)"
    improvement = abs(rolling_stats['mape'] - single_stats['mape'])

    fig.text(0.5, 0.02, f"🏆 Better Overall Method: {winner} | Improvement: {improvement:.2f}%",
             ha='center', fontsize=12, fontweight='bold',
             bbox=dict(boxstyle="round,pad=0.5", facecolor="yellow", alpha=0.3))

    plt.tight_layout()

    # Save the plot with university-specific name
    output_filename = f"{uni_dir_name}_rolling_vs_single_comparison.png"
    output_path = base_path / "outputs" / output_filename
    plt.savefig(output_path, dpi=150, bbox_inches='tight')

    print(f"✅ Comparison visualization saved to: {output_path}")
    print(f"\n📊 Summary for {university_name}:")
    print(f"   Rolling (Cumulative) MAPE: {rolling_stats['mape']:.2f}%")
    print(f"   Single-Year (Agent) MAPE: {single_stats['mape']:.2f}%")
    print(f"   Winner: {winner}")
    print(f"   Improvement: {improvement:.2f}%")

    return comparison_df, rolling_stats, single_stats

if __name__ == "__main__":
    import sys

    # Allow university name to be passed as command line argument
    if len(sys.argv) > 1:
        university = " ".join(sys.argv[1:])
    else:
        university = "University of Texas at Dallas"  # Default

    comparison_df, rolling_stats, single_stats = create_comparison_visualization(university)