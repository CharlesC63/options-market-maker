"""
Options Market Making Simulator
================================

A professional-grade options market making simulation system that implements:
- Black-Scholes pricing with full Greeks calculation
- Inventory-based spread widening (Avellaneda-Stoikov style)
- Real-time delta hedging with band-based triggers
- Comprehensive P&L attribution (theta, gamma, vega, spread)

This package mirrors the market making strategies used by firms like
SIG, Citadel Securities, and other major options market makers.
"""

from .pricing_engine import (
    BlackScholesEngine,
    OptionContract,
    OptionType,
    Greeks,
    VolatilitySurface
)

from .market_maker import (
    MarketMaker,
    Quote,
    Position,
    Fill,
    Side,
    PortfolioGreeks,
    InventoryManager,
    DeltaHedger
)

from .pnl_attribution import (
    PnLAttributor,
    PnLSnapshot,
    GammaScalpingMetrics
)

from .simulator import (
    Simulator,
    SimulationConfig,
    SimulationResult,
    PriceSimulator,
    OrderFlowSimulator
)

__version__ = "1.0.0"
__author__ = "Options Market Making Simulator"

__all__ = [
    # Pricing
    'BlackScholesEngine',
    'OptionContract',
    'OptionType',
    'Greeks',
    'VolatilitySurface',
    
    # Market Making
    'MarketMaker',
    'Quote',
    'Position',
    'Fill',
    'Side',
    'PortfolioGreeks',
    'InventoryManager',
    'DeltaHedger',
    
    # P&L Attribution
    'PnLAttributor',
    'PnLSnapshot',
    'GammaScalpingMetrics',
    
    # Simulation
    'Simulator',
    'SimulationConfig',
    'SimulationResult',
    'PriceSimulator',
    'OrderFlowSimulator',
]
