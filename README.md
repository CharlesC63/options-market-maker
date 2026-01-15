# Options Market Making Simulator

A professional-grade options market making simulation system that mirrors strategies used by firms like **SIG**, **Citadel Securities**, and other major options market makers.

## 🎯 Features

### Core Market Making Logic
- **Black-Scholes Pricing Engine** with complete Greeks calculation (Δ, Γ, Θ, ν, ρ)
- **Volatility Surface** with term structure and skew modeling
- **Implied Volatility Solver** using Newton-Raphson method

### Inventory Risk Management
- **Avellaneda-Stoikov style spread adjustment** based on inventory
- **Quote skewing** to encourage inventory reduction
- **Position limits** per strike and aggregate Greek limits
- **Risk utilization tracking** for delta, gamma, and vega

### Delta Hedging
- **Band-based hedging** to reduce transaction costs
- **Configurable hedge thresholds** and frequencies
- **Hedge P&L tracking** separate from options P&L

### P&L Attribution
- **Theta capture** - Time decay collection
- **Gamma scalping** - Profits from realized vs implied volatility
- **Vega P&L** - Impact from volatility surface moves  
- **Spread capture** - Edge from bid/ask spread
- **Realized volatility calculation** for gamma analysis

### Simulation Engine
- **Geometric Brownian Motion** with jump diffusion
- **Stochastic volatility** (Heston-like mean reversion)
- **Realistic order flow** simulation
- **Full option chain** quote generation

## 📁 Project Structure

```
options-market-maker/
├── main.py                 # CLI entry point
├── requirements.txt        # Dependencies
├── README.md              # This file
├── src/
│   ├── __init__.py        # Package exports
│   ├── pricing_engine.py  # Black-Scholes & Greeks
│   ├── market_maker.py    # Core MM logic
│   ├── pnl_attribution.py # P&L decomposition
│   ├── simulator.py       # Simulation engine
│   └── visualization.py   # Charts & dashboards
└── tests/
    └── (test files)
```

## 🚀 Quick Start

### Installation

```bash
# Clone or download the project
cd options-market-maker

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Running the Simulation

```bash
# Default 5-day simulation
python main.py

# Custom duration
python main.py --days 10

# With specific volatility
python main.py --vol 0.30

# Generate interactive dashboard
python main.py --interactive

# Reproducible simulation
python main.py --seed 42

# Save to specific directory
python main.py --output my_results
```

### Using as a Library

```python
from src.simulator import Simulator, SimulationConfig
from src.market_maker import MarketMaker
from src.pricing_engine import OptionContract, OptionType

# Configure simulation
config = SimulationConfig(
    initial_spot=450.0,
    base_volatility=0.20,
    duration_days=5.0,
    seed=42
)

# Run simulation
sim = Simulator(config)
result = sim.run()

# Access results
print(f"Final P&L: ${result.final_pnl:,.2f}")
print(f"Sharpe Ratio: {result.sharpe_ratio:.2f}")
print(f"P&L Attribution: {result.pnl_attribution}")
```

## 📊 Sample Output

```
======================================================================
                  OPTIONS MARKET MAKING SIMULATION RESULTS
======================================================================

-----------------------------PERFORMANCE METRICS-----------------------
  Final P&L:           $      3,247.50
  Sharpe Ratio:                   1.85
  Max Drawdown:        $        892.30

-----------------------------TRADING ACTIVITY--------------------------
  Total Trades:                    156
  Total Hedges:                     23

-----------------------------P&L ATTRIBUTION---------------------------
  Theta P&L:           $      1,850.00  ( 56.9%)
  Gamma P&L:           $        420.00
  Hedge P&L:           $        180.00
  Gamma+Hedge Total:   $        600.00  ( 18.5%)
  Vega P&L:            $       -150.00  ( -4.6%)
  Spread P&L:          $        947.50  ( 29.2%)

-----------------------------RISK UTILIZATION (MAX)--------------------
  Delta Utilization:            45.2%
  Gamma Utilization:            32.1%
  Vega Utilization:             28.7%
======================================================================
```

## 🔧 Configuration Options

### SimulationConfig Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `initial_spot` | 450.0 | Starting price of underlying |
| `annual_drift` | 0.05 | Expected annual return |
| `base_volatility` | 0.20 | ATM implied volatility |
| `duration_days` | 5.0 | Simulation length |
| `steps_per_day` | 78 | Time steps per trading day |
| `strikes` | [440..460] | Strike prices to quote |
| `expiries` | [7, 14, 30] | Days to expiration |
| `vol_of_vol` | 0.5 | Volatility of volatility |
| `jump_probability` | 0.01 | Chance of price jump |
| `order_intensity` | 0.3 | Orders per time step |

### Market Maker Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `base_spread_bps` | 15 | Base spread in basis points |
| `min_spread` | 0.02 | Minimum absolute spread |
| `quote_size` | 10 | Default quote size |
| `max_delta` | 500 | Maximum delta exposure |
| `max_gamma` | 50 | Maximum gamma exposure |
| `max_vega` | 2500 | Maximum vega exposure |
| `hedge_threshold` | 100 | Delta threshold to trigger hedge |

## 📈 Key Concepts

### Spread Adjustment Formula

The spread multiplier increases quadratically as Greek utilization approaches limits:

```
spread_mult = 1.0 + risk_aversion * max_util + 2.0 * max_util²
```

Where `max_util` is the maximum of delta, gamma, or vega utilization.

### Delta Hedging Logic

Hedges are triggered using a band-based approach:
- Hedge when |delta| > threshold
- Hedge back to target (usually 0)
- Respect minimum time between hedges

### P&L Attribution Formulas

- **Theta P&L** = Σ(position_theta × days_elapsed)
- **Gamma P&L** = 0.5 × portfolio_gamma × (ΔS)²
- **Vega P&L** = portfolio_vega × Δσ
- **Spread P&L** = Σ(trade_edge)

## 🧪 Testing

```bash
# Run tests
pytest tests/

# With coverage
pytest tests/ --cov=src --cov-report=html
```

## 📚 References

- Avellaneda, M., & Stoikov, S. (2008). High-frequency trading in a limit order book
- Black, F., & Scholes, M. (1973). The Pricing of Options and Corporate Liabilities
- Hull, J. (2018). Options, Futures, and Other Derivatives

## 📝 License

MIT License - Feel free to use for learning and portfolio projects.

## 🤝 Contributing

Contributions welcome! Please feel free to submit issues and pull requests.

---

**Note**: This is an educational simulation. Real market making involves additional complexities including:
- Order book dynamics and queue position
- Transaction costs and rebates
- Regulatory requirements
- Real-time data feeds
- Execution management systems
