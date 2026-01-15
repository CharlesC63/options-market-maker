"""
Visualization Module for Options Market Making Simulator
Generates charts and dashboard displays using matplotlib and plotly.
"""

import numpy as np
from typing import List, Dict, Optional
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Rectangle
import warnings

# Try to import plotly for interactive charts
try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False


def plot_simulation_results(
    pnl_history: List[float],
    spot_history: List[float],
    delta_history: List[float],
    pnl_attribution: Dict[str, float],
    save_path: Optional[str] = None
):
    """
    Generate comprehensive simulation results visualization.
    """
    fig = plt.figure(figsize=(16, 12))
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.3, wspace=0.3)
    
    # 1. P&L Over Time
    ax1 = fig.add_subplot(gs[0, :2])
    ax1.plot(pnl_history, 'b-', linewidth=1.5, label='Portfolio P&L')
    ax1.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax1.fill_between(range(len(pnl_history)), pnl_history, 0,
                     where=[p >= 0 for p in pnl_history], alpha=0.3, color='green')
    ax1.fill_between(range(len(pnl_history)), pnl_history, 0,
                     where=[p < 0 for p in pnl_history], alpha=0.3, color='red')
    ax1.set_title('Portfolio P&L Over Time', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Time Step')
    ax1.set_ylabel('P&L ($)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. P&L Attribution Pie Chart
    ax2 = fig.add_subplot(gs[0, 2])
    attribution_data = {
        'Theta': abs(pnl_attribution.get('theta_pnl', 0)),
        'Gamma': abs(pnl_attribution.get('gamma_pnl', 0) + pnl_attribution.get('hedge_pnl', 0)),
        'Vega': abs(pnl_attribution.get('vega_pnl', 0)),
        'Spread': abs(pnl_attribution.get('spread_pnl', 0))
    }
    # Filter out zero values
    filtered_data = {k: v for k, v in attribution_data.items() if v > 0}
    if filtered_data:
        colors = ['#2ecc71', '#3498db', '#9b59b6', '#e74c3c']
        wedges, texts, autotexts = ax2.pie(
            filtered_data.values(), 
            labels=filtered_data.keys(),
            autopct='%1.1f%%',
            colors=colors[:len(filtered_data)],
            explode=[0.02] * len(filtered_data)
        )
        ax2.set_title('P&L Attribution', fontsize=14, fontweight='bold')
    
    # 3. Underlying Price Path
    ax3 = fig.add_subplot(gs[1, :2])
    ax3.plot(spot_history, 'k-', linewidth=1.5)
    ax3.set_title('Underlying Price Path', fontsize=14, fontweight='bold')
    ax3.set_xlabel('Time Step')
    ax3.set_ylabel('Price ($)')
    ax3.grid(True, alpha=0.3)
    
    # Add price statistics
    stats_text = f'Start: ${spot_history[0]:.2f}\nEnd: ${spot_history[-1]:.2f}\nRange: ${min(spot_history):.2f} - ${max(spot_history):.2f}'
    ax3.text(0.02, 0.98, stats_text, transform=ax3.transAxes, 
             verticalalignment='top', fontsize=9,
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # 4. Delta Exposure Over Time
    ax4 = fig.add_subplot(gs[1, 2])
    ax4.plot(delta_history, 'purple', linewidth=1.5)
    ax4.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax4.fill_between(range(len(delta_history)), delta_history, 0, alpha=0.3, color='purple')
    ax4.set_title('Portfolio Delta', fontsize=14, fontweight='bold')
    ax4.set_xlabel('Time Step')
    ax4.set_ylabel('Delta (shares)')
    ax4.grid(True, alpha=0.3)
    
    # 5. P&L Distribution
    ax5 = fig.add_subplot(gs[2, 0])
    if len(pnl_history) > 1:
        returns = np.diff(pnl_history)
        ax5.hist(returns, bins=50, color='steelblue', edgecolor='black', alpha=0.7)
        ax5.axvline(x=0, color='red', linestyle='--', linewidth=2)
        ax5.axvline(x=np.mean(returns), color='green', linestyle='-', linewidth=2, label=f'Mean: ${np.mean(returns):.2f}')
    ax5.set_title('P&L Distribution', fontsize=14, fontweight='bold')
    ax5.set_xlabel('Step P&L ($)')
    ax5.set_ylabel('Frequency')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    
    # 6. Cumulative P&L by Component
    ax6 = fig.add_subplot(gs[2, 1:])
    components = ['Theta', 'Gamma+Hedge', 'Vega', 'Spread']
    values = [
        pnl_attribution.get('theta_pnl', 0),
        pnl_attribution.get('gamma_pnl', 0) + pnl_attribution.get('hedge_pnl', 0),
        pnl_attribution.get('vega_pnl', 0),
        pnl_attribution.get('spread_pnl', 0)
    ]
    colors = ['#2ecc71' if v >= 0 else '#e74c3c' for v in values]
    bars = ax6.bar(components, values, color=colors, edgecolor='black')
    ax6.axhline(y=0, color='gray', linestyle='-', linewidth=0.5)
    ax6.set_title('P&L by Component', fontsize=14, fontweight='bold')
    ax6.set_ylabel('P&L ($)')
    
    # Add value labels on bars
    for bar, val in zip(bars, values):
        height = bar.get_height()
        ax6.annotate(f'${val:,.0f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3 if height >= 0 else -12),
                    textcoords="offset points",
                    ha='center', va='bottom' if height >= 0 else 'top',
                    fontweight='bold')
    
    plt.suptitle('Options Market Making Simulation Results', 
                 fontsize=16, fontweight='bold', y=0.98)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Chart saved to {save_path}")
    
    return fig


def plot_greeks_dashboard(
    snapshots: List[Dict],
    save_path: Optional[str] = None
):
    """
    Generate Greeks evolution dashboard.
    """
    if not snapshots:
        print("No snapshots to plot")
        return None
    
    timestamps = [s.get('timestamp', i) for i, s in enumerate(snapshots)]
    deltas = [s.get('delta', 0) for s in snapshots]
    gammas = [s.get('gamma', 0) for s in snapshots]
    thetas = [s.get('theta', 0) for s in snapshots]
    vegas = [s.get('vega', 0) for s in snapshots]
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Delta
    axes[0, 0].plot(timestamps, deltas, 'b-', linewidth=1.5)
    axes[0, 0].axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    axes[0, 0].fill_between(timestamps, deltas, 0, alpha=0.3)
    axes[0, 0].set_title('Portfolio Delta', fontsize=12, fontweight='bold')
    axes[0, 0].set_xlabel('Time (days)')
    axes[0, 0].set_ylabel('Delta (shares equivalent)')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Gamma
    axes[0, 1].plot(timestamps, gammas, 'g-', linewidth=1.5)
    axes[0, 1].axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    axes[0, 1].fill_between(timestamps, gammas, 0, alpha=0.3, color='green')
    axes[0, 1].set_title('Portfolio Gamma', fontsize=12, fontweight='bold')
    axes[0, 1].set_xlabel('Time (days)')
    axes[0, 1].set_ylabel('Gamma')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Theta
    axes[1, 0].plot(timestamps, thetas, 'r-', linewidth=1.5)
    axes[1, 0].axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    axes[1, 0].fill_between(timestamps, thetas, 0, alpha=0.3, color='red')
    axes[1, 0].set_title('Portfolio Theta (Daily)', fontsize=12, fontweight='bold')
    axes[1, 0].set_xlabel('Time (days)')
    axes[1, 0].set_ylabel('Theta ($/day)')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Vega
    axes[1, 1].plot(timestamps, vegas, 'm-', linewidth=1.5)
    axes[1, 1].axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    axes[1, 1].fill_between(timestamps, vegas, 0, alpha=0.3, color='magenta')
    axes[1, 1].set_title('Portfolio Vega', fontsize=12, fontweight='bold')
    axes[1, 1].set_xlabel('Time (days)')
    axes[1, 1].set_ylabel('Vega ($/1% vol)')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.suptitle('Portfolio Greeks Evolution', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def create_interactive_dashboard(
    pnl_history: List[float],
    spot_history: List[float],
    delta_history: List[float],
    pnl_attribution: Dict[str, float],
    save_path: Optional[str] = None
) -> Optional[str]:
    """
    Create an interactive Plotly dashboard.
    Returns HTML string if save_path is None.
    """
    if not PLOTLY_AVAILABLE:
        warnings.warn("Plotly not available. Install with: pip install plotly")
        return None
    
    # Create subplots
    fig = make_subplots(
        rows=3, cols=2,
        subplot_titles=(
            'Portfolio P&L', 'P&L Attribution',
            'Underlying Price', 'Portfolio Delta',
            'P&L Distribution', 'Cumulative P&L Components'
        ),
        specs=[
            [{"colspan": 1}, {"type": "pie"}],
            [{"colspan": 1}, {"colspan": 1}],
            [{"colspan": 1}, {"colspan": 1}]
        ],
        vertical_spacing=0.1,
        horizontal_spacing=0.1
    )
    
    time_axis = list(range(len(pnl_history)))
    
    # P&L Over Time
    fig.add_trace(
        go.Scatter(x=time_axis, y=pnl_history, mode='lines', name='P&L',
                   line=dict(color='blue', width=2),
                   fill='tozeroy', fillcolor='rgba(0,100,255,0.1)'),
        row=1, col=1
    )
    
    # P&L Attribution Pie
    attribution_labels = ['Theta', 'Gamma+Hedge', 'Vega', 'Spread']
    attribution_values = [
        abs(pnl_attribution.get('theta_pnl', 0)),
        abs(pnl_attribution.get('gamma_pnl', 0) + pnl_attribution.get('hedge_pnl', 0)),
        abs(pnl_attribution.get('vega_pnl', 0)),
        abs(pnl_attribution.get('spread_pnl', 0))
    ]
    fig.add_trace(
        go.Pie(labels=attribution_labels, values=attribution_values,
               marker_colors=['#2ecc71', '#3498db', '#9b59b6', '#e74c3c']),
        row=1, col=2
    )
    
    # Spot Price
    fig.add_trace(
        go.Scatter(x=time_axis, y=spot_history, mode='lines', name='Spot',
                   line=dict(color='black', width=2)),
        row=2, col=1
    )
    
    # Delta
    fig.add_trace(
        go.Scatter(x=time_axis, y=delta_history, mode='lines', name='Delta',
                   line=dict(color='purple', width=2),
                   fill='tozeroy', fillcolor='rgba(128,0,128,0.1)'),
        row=2, col=2
    )
    
    # P&L Distribution
    if len(pnl_history) > 1:
        returns = np.diff(pnl_history)
        fig.add_trace(
            go.Histogram(x=returns, nbinsx=50, name='Returns',
                        marker_color='steelblue'),
            row=3, col=1
        )
    
    # Component bars
    components = ['Theta', 'Gamma+Hedge', 'Vega', 'Spread']
    values = [
        pnl_attribution.get('theta_pnl', 0),
        pnl_attribution.get('gamma_pnl', 0) + pnl_attribution.get('hedge_pnl', 0),
        pnl_attribution.get('vega_pnl', 0),
        pnl_attribution.get('spread_pnl', 0)
    ]
    colors = ['green' if v >= 0 else 'red' for v in values]
    fig.add_trace(
        go.Bar(x=components, y=values, marker_color=colors, name='Components'),
        row=3, col=2
    )
    
    fig.update_layout(
        title_text='Options Market Making Simulation Dashboard',
        title_font_size=20,
        showlegend=False,
        height=900
    )
    
    if save_path:
        fig.write_html(save_path)
        print(f"Interactive dashboard saved to {save_path}")
        return save_path
    
    return fig.to_html()


def print_summary_table(result: 'SimulationResult'):
    """Print formatted summary table to console"""
    print("\n" + "="*70)
    print("                  OPTIONS MARKET MAKING SIMULATION RESULTS")
    print("="*70)
    
    print(f"\n{'PERFORMANCE METRICS':-^70}")
    print(f"  Final P&L:           ${result.final_pnl:>15,.2f}")
    print(f"  Sharpe Ratio:        {result.sharpe_ratio:>15.2f}")
    print(f"  Max Drawdown:        ${result.max_drawdown:>15,.2f}")
    
    print(f"\n{'TRADING ACTIVITY':-^70}")
    print(f"  Total Trades:        {result.total_trades:>15,d}")
    print(f"  Total Hedges:        {result.total_hedges:>15,d}")
    
    print(f"\n{'P&L ATTRIBUTION':-^70}")
    attr = result.pnl_attribution
    print(f"  Theta P&L:           ${attr.get('theta_pnl', 0):>15,.2f}  ({attr.get('theta_pct', 0):>5.1f}%)")
    print(f"  Gamma P&L:           ${attr.get('gamma_pnl', 0):>15,.2f}")
    print(f"  Hedge P&L:           ${attr.get('hedge_pnl', 0):>15,.2f}")
    gamma_total = attr.get('gamma_pnl', 0) + attr.get('hedge_pnl', 0)
    print(f"  Gamma+Hedge Total:   ${gamma_total:>15,.2f}  ({attr.get('gamma_pct', 0):>5.1f}%)")
    print(f"  Vega P&L:            ${attr.get('vega_pnl', 0):>15,.2f}  ({attr.get('vega_pct', 0):>5.1f}%)")
    print(f"  Spread P&L:          ${attr.get('spread_pnl', 0):>15,.2f}  ({attr.get('spread_pct', 0):>5.1f}%)")
    
    print(f"\n{'RISK UTILIZATION (MAX)':-^70}")
    print(f"  Delta Utilization:   {result.max_delta_util:>14.1f}%")
    print(f"  Gamma Utilization:   {result.max_gamma_util:>14.1f}%")
    print(f"  Vega Utilization:    {result.max_vega_util:>14.1f}%")
    
    print("\n" + "="*70)
