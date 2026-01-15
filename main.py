#!/usr/bin/env python3
"""
Options Market Making Simulator
================================
A professional-grade options market making simulation system.

Features:
- Black-Scholes pricing with full Greeks
- Inventory-based spread adjustment
- Real-time delta hedging
- P&L attribution (theta, gamma, vega, spread)
- Comprehensive visualization

Usage:
    python main.py                    # Run default simulation
    python main.py --days 5           # Run 5-day simulation
    python main.py --interactive      # Generate interactive dashboard
    python main.py --seed 42          # Reproducible simulation
"""

import argparse
import sys
import os

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.simulator import Simulator, SimulationConfig
from src.visualization import (
    plot_simulation_results,
    plot_greeks_dashboard,
    create_interactive_dashboard,
    print_summary_table
)


def parse_args():
    parser = argparse.ArgumentParser(
        description='Options Market Making Simulator',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                     Run with default settings
  python main.py --days 10           Run 10-day simulation
  python main.py --vol 0.30          Start with 30% volatility
  python main.py --output results    Save results to 'results' folder
  python main.py --interactive       Generate interactive HTML dashboard
        """
    )
    
    parser.add_argument('--days', type=float, default=5.0,
                        help='Simulation duration in days (default: 5)')
    parser.add_argument('--spot', type=float, default=450.0,
                        help='Initial spot price (default: 450)')
    parser.add_argument('--vol', type=float, default=0.20,
                        help='Initial volatility (default: 0.20)')
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed for reproducibility')
    parser.add_argument('--output', type=str, default=None,
                        help='Output directory for results')
    parser.add_argument('--interactive', action='store_true',
                        help='Generate interactive Plotly dashboard')
    parser.add_argument('--no-plots', action='store_true',
                        help='Skip generating plots')
    parser.add_argument('--quiet', action='store_true',
                        help='Minimal output')
    
    return parser.parse_args()


def run_simulation(args):
    """Run the market making simulation"""
    
    if not args.quiet:
        print("\n" + "="*60)
        print("       OPTIONS MARKET MAKING SIMULATOR")
        print("       Citadel/SIG-Style Market Making")
        print("="*60)
        print(f"\nConfiguration:")
        print(f"  Duration:     {args.days} days")
        print(f"  Initial Spot: ${args.spot:.2f}")
        print(f"  Volatility:   {args.vol*100:.0f}%")
        if args.seed:
            print(f"  Random Seed:  {args.seed}")
        print("\nStarting simulation...\n")
    
    # Configure simulation
    config = SimulationConfig(
        initial_spot=args.spot,
        base_volatility=args.vol,
        duration_days=args.days,
        seed=args.seed
    )
    
    # Create and run simulator
    sim = Simulator(config)
    
    def progress_callback(progress, pnl):
        if not args.quiet:
            bar_width = 40
            filled = int(bar_width * progress / 100)
            bar = '█' * filled + '░' * (bar_width - filled)
            print(f"\r  [{bar}] {progress:5.1f}% | P&L: ${pnl:>10,.0f}", end='', flush=True)
    
    result = sim.run(progress_callback=progress_callback)
    
    if not args.quiet:
        print("\n")  # New line after progress bar
    
    # Print summary
    print_summary_table(result)
    
    # Generate outputs
    if not args.no_plots:
        output_dir = args.output or 'output'
        os.makedirs(output_dir, exist_ok=True)
        
        # Main results chart
        fig = plot_simulation_results(
            result.pnl_history,
            result.spot_history,
            result.delta_history,
            result.pnl_attribution,
            save_path=os.path.join(output_dir, 'simulation_results.png')
        )
        
        # Greeks dashboard
        snapshots = [s.to_dict() for s in sim.snapshots]
        plot_greeks_dashboard(
            snapshots,
            save_path=os.path.join(output_dir, 'greeks_dashboard.png')
        )
        
        # Interactive dashboard
        if args.interactive:
            create_interactive_dashboard(
                result.pnl_history,
                result.spot_history,
                result.delta_history,
                result.pnl_attribution,
                save_path=os.path.join(output_dir, 'interactive_dashboard.html')
            )
        
        if not args.quiet:
            print(f"\nResults saved to '{output_dir}/' directory")
    
    return result


def main():
    args = parse_args()
    
    try:
        result = run_simulation(args)
        return 0
    except KeyboardInterrupt:
        print("\n\nSimulation interrupted by user")
        return 1
    except Exception as e:
        print(f"\nError: {e}")
        raise


if __name__ == "__main__":
    sys.exit(main())
