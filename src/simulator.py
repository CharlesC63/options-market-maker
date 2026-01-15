"""
Options Market Making Simulator
Simulates realistic market conditions and runs the market maker.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Callable
import time

from pricing_engine import OptionContract, OptionType, BlackScholesEngine, VolatilitySurface
from market_maker import MarketMaker, Side, Fill, Quote
from pnl_attribution import PnLAttributor, PnLSnapshot


@dataclass
class MarketState:
    """Current market state"""
    timestamp: float
    spot: float
    volatility: float
    
    def to_dict(self) -> dict:
        return {
            'timestamp': round(self.timestamp, 2),
            'spot': round(self.spot, 2),
            'volatility': round(self.volatility * 100, 2)
        }


@dataclass
class SimulationConfig:
    """Simulation configuration parameters"""
    # Underlying parameters
    initial_spot: float = 450.0
    annual_drift: float = 0.05
    base_volatility: float = 0.20
    
    # Simulation parameters
    duration_days: float = 5.0
    steps_per_day: int = 78  # ~5 min intervals for 6.5 hour trading day
    
    # Option chain
    strikes: List[float] = field(default_factory=lambda: [440, 445, 450, 455, 460])
    expiries: List[int] = field(default_factory=lambda: [7, 14, 30])
    
    # Market dynamics
    vol_mean_reversion: float = 2.0  # Mean reversion speed
    vol_of_vol: float = 0.5  # Volatility of volatility
    jump_probability: float = 0.01  # Probability of price jump
    jump_size: float = 0.02  # Average jump size (as fraction of spot)
    
    # Order flow
    order_intensity: float = 0.3  # Average orders per time step
    order_size_mean: int = 5
    order_size_std: int = 3
    
    # Random seed for reproducibility
    seed: Optional[int] = None


class PriceSimulator:
    """
    Simulates realistic price dynamics using:
    - Geometric Brownian Motion with jumps
    - Stochastic volatility (Heston-like)
    """
    
    def __init__(self, config: SimulationConfig):
        self.config = config
        self.rng = np.random.default_rng(config.seed)
        
        self.spot = config.initial_spot
        self.volatility = config.base_volatility
        self.dt = 1.0 / config.steps_per_day / 252  # Time step in years
    
    def step(self) -> tuple:
        """
        Simulate one time step.
        Returns (new_spot, new_vol, spot_return)
        """
        # Stochastic volatility update (CIR-like process)
        vol_shock = self.rng.normal(0, 1)
        dv = (self.config.vol_mean_reversion * 
              (self.config.base_volatility - self.volatility) * self.dt +
              self.config.vol_of_vol * np.sqrt(max(self.volatility, 0.01)) * 
              np.sqrt(self.dt) * vol_shock)
        self.volatility = max(0.05, min(self.volatility + dv, 1.0))
        
        # Price update with potential jump
        drift = self.config.annual_drift * self.dt
        diffusion = self.volatility * np.sqrt(self.dt) * self.rng.normal(0, 1)
        
        # Jump component
        jump = 0.0
        if self.rng.random() < self.config.jump_probability:
            jump = self.rng.normal(0, self.config.jump_size)
        
        spot_return = drift + diffusion + jump
        old_spot = self.spot
        self.spot = self.spot * np.exp(spot_return)
        
        return self.spot, self.volatility, self.spot - old_spot
    
    def reset(self):
        """Reset to initial state"""
        self.spot = self.config.initial_spot
        self.volatility = self.config.base_volatility


class OrderFlowSimulator:
    """Simulates realistic order flow hitting the market maker"""
    
    def __init__(self, config: SimulationConfig):
        self.config = config
        self.rng = np.random.default_rng(config.seed)
    
    def generate_orders(
        self, 
        quotes: List[Quote],
        market_state: MarketState
    ) -> List[dict]:
        """
        Generate simulated orders based on current quotes.
        Orders are more likely at better prices.
        """
        orders = []
        
        # Poisson number of orders
        n_orders = self.rng.poisson(self.config.order_intensity)
        
        for _ in range(n_orders):
            if not quotes:
                continue
            
            # Select a random quote
            quote = self.rng.choice(quotes)
            
            # Decide bid or ask
            side = Side.BID if self.rng.random() < 0.5 else Side.ASK
            
            # Size
            size = max(1, int(self.rng.normal(
                self.config.order_size_mean,
                self.config.order_size_std
            )))
            
            # Price aggressiveness based on moneyness
            moneyness = abs(np.log(quote.contract.strike / market_state.spot))
            
            # Near-the-money options trade more
            if moneyness < 0.02:  # ATM
                prob_trade = 0.7
            elif moneyness < 0.05:  # Near money
                prob_trade = 0.4
            else:  # OTM
                prob_trade = 0.2
            
            if self.rng.random() < prob_trade:
                orders.append({
                    'contract': quote.contract,
                    'side': side,
                    'size': min(size, quote.bid_size if side == Side.ASK else quote.ask_size),
                    'price': quote.bid_price if side == Side.ASK else quote.ask_price
                })
        
        return orders


@dataclass
class SimulationResult:
    """Results from a simulation run"""
    config: SimulationConfig
    final_pnl: float
    sharpe_ratio: float
    max_drawdown: float
    total_trades: int
    total_hedges: int
    
    # Time series
    pnl_history: List[float]
    spot_history: List[float]
    delta_history: List[float]
    
    # Attribution
    pnl_attribution: Dict[str, float]
    
    # Greeks utilization
    max_delta_util: float
    max_gamma_util: float
    max_vega_util: float
    
    def to_dict(self) -> dict:
        return {
            'final_pnl': round(self.final_pnl, 2),
            'sharpe_ratio': round(self.sharpe_ratio, 2),
            'max_drawdown': round(self.max_drawdown, 2),
            'total_trades': self.total_trades,
            'total_hedges': self.total_hedges,
            'pnl_attribution': self.pnl_attribution,
            'max_delta_util': round(self.max_delta_util, 1),
            'max_gamma_util': round(self.max_gamma_util, 1),
            'max_vega_util': round(self.max_vega_util, 1)
        }


class Simulator:
    """
    Main simulation orchestrator.
    Brings together price simulation, market maker, and P&L attribution.
    """
    
    def __init__(self, config: Optional[SimulationConfig] = None):
        self.config = config or SimulationConfig()
        
        # Components
        self.price_sim = PriceSimulator(self.config)
        self.order_flow = OrderFlowSimulator(self.config)
        self.market_maker = MarketMaker(
            underlying="SPY",
            base_spread_bps=15,
            min_spread=0.02,
            quote_size=10
        )
        self.pnl_attributor = PnLAttributor(self.market_maker.pricing)
        
        # State
        self.current_time = 0.0
        self.market_state: Optional[MarketState] = None
        
        # History
        self.pnl_history: List[float] = []
        self.spot_history: List[float] = []
        self.delta_history: List[float] = []
        self.snapshots: List[PnLSnapshot] = []
        
        # Stats
        self.max_delta_util = 0.0
        self.max_gamma_util = 0.0
        self.max_vega_util = 0.0
        self.hedge_count = 0
    
    def reset(self):
        """Reset simulation state"""
        self.price_sim.reset()
        self.market_maker = MarketMaker(
            underlying="SPY",
            base_spread_bps=15,
            min_spread=0.02,
            quote_size=10
        )
        self.pnl_attributor = PnLAttributor(self.market_maker.pricing)
        
        self.current_time = 0.0
        self.market_state = None
        
        self.pnl_history.clear()
        self.spot_history.clear()
        self.delta_history.clear()
        self.snapshots.clear()
        
        self.max_delta_util = 0.0
        self.max_gamma_util = 0.0
        self.max_vega_util = 0.0
        self.hedge_count = 0
    
    def step(self, callback: Optional[Callable] = None) -> dict:
        """
        Run one simulation step.
        Returns step results for real-time display.
        """
        # Update prices
        new_spot, new_vol, spot_change = self.price_sim.step()
        dt_days = 1.0 / self.config.steps_per_day
        self.current_time += dt_days
        
        # Update vol surface
        old_vol = self.market_maker.vol_surface.atm_vol
        self.market_maker.vol_surface.atm_vol = new_vol
        vol_change = (new_vol - old_vol) * 100  # In percentage points
        
        self.market_state = MarketState(
            timestamp=self.current_time,
            spot=new_spot,
            volatility=new_vol
        )
        
        # Record for P&L attribution
        self.pnl_attributor.record_price(self.current_time, new_spot)
        
        # Generate quotes
        quotes = self.market_maker.generate_chain(
            new_spot,
            self.config.strikes,
            self.config.expiries
        )
        
        # Process incoming orders
        orders = self.order_flow.generate_orders(quotes, self.market_state)
        fills = []
        
        for order in orders:
            fill = self.market_maker.execute_fill(
                order['contract'],
                order['side'],
                order['size'],
                order['price'],
                new_spot
            )
            fills.append(fill)
            self.pnl_attributor.attribute_spread(fill.edge_captured)
        
        # P&L Attribution
        self.pnl_attributor.attribute_theta(
            self.market_maker.positions,
            new_spot,
            self.market_maker.vol_surface,
            dt_days
        )
        
        self.pnl_attributor.attribute_gamma(
            self.market_maker.positions,
            new_spot,
            self.market_maker.vol_surface,
            spot_change
        )
        
        if abs(vol_change) > 0.001:
            self.pnl_attributor.attribute_vega(
                self.market_maker.positions,
                new_spot,
                self.market_maker.vol_surface,
                vol_change
            )
        
        # Check for delta hedging
        hedge_result = self.market_maker.check_and_hedge(new_spot, self.current_time)
        if hedge_result:
            shares, price = hedge_result
            self.pnl_attributor.attribute_hedge(shares, price, new_spot)
            self.hedge_count += 1
        
        # Record state
        portfolio_greeks = self.market_maker.calculate_portfolio_greeks(new_spot)
        utilization = self.market_maker.inventory.get_utilization(portfolio_greeks)
        
        self.max_delta_util = max(self.max_delta_util, utilization['delta'])
        self.max_gamma_util = max(self.max_gamma_util, utilization['gamma'])
        self.max_vega_util = max(self.max_vega_util, utilization['vega'])
        
        mtm = self.market_maker.get_mark_to_market(new_spot)
        self.pnl_history.append(mtm)
        self.spot_history.append(new_spot)
        self.delta_history.append(portfolio_greeks.delta)
        
        # Create snapshot
        snapshot = self.pnl_attributor.create_snapshot(
            self.current_time,
            new_spot,
            self.market_maker.positions,
            self.market_maker.vol_surface
        )
        self.snapshots.append(snapshot)
        
        step_result = {
            'time': self.current_time,
            'spot': new_spot,
            'volatility': new_vol,
            'mtm_pnl': mtm,
            'fills': len(fills),
            'hedged': hedge_result is not None,
            'delta': portfolio_greeks.delta,
            'gamma': portfolio_greeks.gamma,
            'utilization': utilization,
            'attribution': self.pnl_attributor.get_pnl_summary()
        }
        
        if callback:
            callback(step_result)
        
        return step_result
    
    def run(
        self, 
        progress_callback: Optional[Callable] = None
    ) -> SimulationResult:
        """
        Run full simulation.
        """
        self.reset()
        
        total_steps = int(self.config.duration_days * self.config.steps_per_day)
        
        for step_num in range(total_steps):
            self.step()
            
            if progress_callback and step_num % 10 == 0:
                progress = (step_num + 1) / total_steps * 100
                progress_callback(progress, self.pnl_history[-1] if self.pnl_history else 0)
        
        # Calculate results
        final_pnl = self.pnl_history[-1] if self.pnl_history else 0
        
        # Sharpe ratio (annualized)
        if len(self.pnl_history) > 1:
            returns = np.diff(self.pnl_history)
            sharpe = np.mean(returns) / np.std(returns) * np.sqrt(252 * self.config.steps_per_day) if np.std(returns) > 0 else 0
        else:
            sharpe = 0
        
        # Max drawdown
        peak = self.pnl_history[0]
        max_dd = 0
        for pnl in self.pnl_history:
            peak = max(peak, pnl)
            dd = peak - pnl
            max_dd = max(max_dd, dd)
        
        return SimulationResult(
            config=self.config,
            final_pnl=final_pnl,
            sharpe_ratio=sharpe,
            max_drawdown=max_dd,
            total_trades=len(self.market_maker.fills),
            total_hedges=self.hedge_count,
            pnl_history=self.pnl_history.copy(),
            spot_history=self.spot_history.copy(),
            delta_history=self.delta_history.copy(),
            pnl_attribution=self.pnl_attributor.get_pnl_summary(),
            max_delta_util=self.max_delta_util,
            max_gamma_util=self.max_gamma_util,
            max_vega_util=self.max_vega_util
        )


def run_quick_simulation():
    """Quick simulation for testing"""
    config = SimulationConfig(
        duration_days=1.0,
        steps_per_day=78,
        seed=42
    )
    
    sim = Simulator(config)
    result = sim.run(
        progress_callback=lambda p, pnl: print(f"Progress: {p:.0f}% | P&L: ${pnl:,.0f}")
    )
    
    print("\n" + "="*60)
    print("SIMULATION RESULTS")
    print("="*60)
    print(f"Final P&L: ${result.final_pnl:,.2f}")
    print(f"Sharpe Ratio: {result.sharpe_ratio:.2f}")
    print(f"Max Drawdown: ${result.max_drawdown:,.2f}")
    print(f"Total Trades: {result.total_trades}")
    print(f"Total Hedges: {result.total_hedges}")
    print(f"\nP&L Attribution:")
    for key, value in result.pnl_attribution.items():
        print(f"  {key}: {value}")
    
    return result


if __name__ == "__main__":
    run_quick_simulation()
