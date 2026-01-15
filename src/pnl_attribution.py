"""
P&L Attribution Engine
Decomposes market maker P&L into:
- Theta capture (time decay collection)
- Gamma scalping (hedging profits from realized vol vs implied vol)
- Vega P&L (from volatility surface moves)
- Spread capture (edge from bid/ask spread)
- Residual (unexplained)

This is exactly how prop trading firms attribute their book P&L.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional
import numpy as np

from pricing_engine import BlackScholesEngine, OptionContract, Greeks, VolatilitySurface


@dataclass
class PnLSnapshot:
    """Point-in-time P&L attribution snapshot"""
    timestamp: float
    spot: float
    
    # Cumulative P&L components
    theta_pnl: float = 0.0
    gamma_pnl: float = 0.0
    vega_pnl: float = 0.0
    spread_pnl: float = 0.0
    hedge_pnl: float = 0.0
    total_pnl: float = 0.0
    
    # Greeks at this point
    delta: float = 0.0
    gamma: float = 0.0
    theta: float = 0.0
    vega: float = 0.0
    
    def to_dict(self) -> dict:
        return {
            'timestamp': round(self.timestamp, 2),
            'spot': round(self.spot, 2),
            'theta_pnl': round(self.theta_pnl, 2),
            'gamma_pnl': round(self.gamma_pnl, 2),
            'vega_pnl': round(self.vega_pnl, 2),
            'spread_pnl': round(self.spread_pnl, 2),
            'hedge_pnl': round(self.hedge_pnl, 2),
            'total_pnl': round(self.total_pnl, 2),
            'delta': round(self.delta, 2),
            'gamma': round(self.gamma, 4),
            'theta': round(self.theta, 2),
            'vega': round(self.vega, 2)
        }


@dataclass
class GammaScalpingMetrics:
    """Metrics for gamma scalping analysis"""
    implied_vol: float
    realized_vol: float
    theoretical_gamma_pnl: float  # What gamma P&L should be given realized vol
    actual_gamma_pnl: float       # What we actually captured
    hedge_efficiency: float       # actual / theoretical
    
    def to_dict(self) -> dict:
        return {
            'implied_vol': round(self.implied_vol * 100, 2),
            'realized_vol': round(self.realized_vol * 100, 2),
            'theoretical_gamma_pnl': round(self.theoretical_gamma_pnl, 2),
            'actual_gamma_pnl': round(self.actual_gamma_pnl, 2),
            'hedge_efficiency': round(self.hedge_efficiency * 100, 1)
        }


class PnLAttributor:
    """
    Real-time P&L attribution engine.
    Tracks and decomposes P&L into its component sources.
    """
    
    def __init__(self, pricing_engine: BlackScholesEngine):
        self.pricing = pricing_engine
        self.snapshots: List[PnLSnapshot] = []
        
        # Running totals
        self.cumulative_theta = 0.0
        self.cumulative_gamma = 0.0
        self.cumulative_vega = 0.0
        self.cumulative_spread = 0.0
        self.cumulative_hedge = 0.0
        
        # For realized vol calculation
        self.price_history: List[tuple] = []  # (timestamp, price)
        self.last_spot: Optional[float] = None
        self.last_vol_level: Optional[float] = None
        
        # Hedge tracking
        self.hedge_trades: List[tuple] = []  # (timestamp, shares, price)
        self.hedge_position: int = 0
    
    def record_price(self, timestamp: float, spot: float):
        """Record a price observation for realized vol calculation"""
        self.price_history.append((timestamp, spot))
        self.last_spot = spot
    
    def calculate_realized_vol(self, lookback_periods: int = 20) -> float:
        """
        Calculate realized volatility from price history.
        Uses log returns and annualizes.
        """
        if len(self.price_history) < lookback_periods + 1:
            return 0.20  # Default assumption
        
        recent = self.price_history[-lookback_periods-1:]
        prices = [p[1] for p in recent]
        
        # Log returns
        returns = np.diff(np.log(prices))
        
        # Annualized volatility (assuming ~252 trading days)
        # Scale factor depends on observation frequency
        # For intraday, adjust based on observations per day
        daily_vol = np.std(returns) * np.sqrt(len(returns))
        annual_vol = daily_vol * np.sqrt(252)
        
        return max(0.05, min(annual_vol, 1.0))
    
    def attribute_theta(
        self,
        positions: Dict[str, 'Position'],
        spot: float,
        vol_surface: VolatilitySurface,
        time_elapsed_days: float
    ) -> float:
        """
        Calculate theta P&L from time decay.
        Theta P&L = portfolio_theta * days_elapsed
        """
        total_theta = 0.0
        
        for pos in positions.values():
            if pos.quantity == 0:
                continue
            
            contract = pos.contract
            vol = vol_surface.get_vol(spot, contract.strike, contract.time_to_expiry)
            greeks = self.pricing.calculate_greeks(contract, spot, vol)
            
            # Daily theta * position * 100 shares
            position_theta = greeks.theta * pos.quantity * 100
            total_theta += position_theta
        
        theta_pnl = total_theta * time_elapsed_days
        self.cumulative_theta += theta_pnl
        return theta_pnl
    
    def attribute_gamma(
        self,
        positions: Dict[str, 'Position'],
        spot: float,
        vol_surface: VolatilitySurface,
        spot_change: float
    ) -> float:
        """
        Calculate gamma P&L from spot movement.
        Gamma P&L = 0.5 * portfolio_gamma * (spot_change)^2
        
        This is the theoretical gamma P&L. Actual realization depends
        on hedging frequency and execution.
        """
        total_gamma = 0.0
        
        for pos in positions.values():
            if pos.quantity == 0:
                continue
            
            contract = pos.contract
            vol = vol_surface.get_vol(spot, contract.strike, contract.time_to_expiry)
            greeks = self.pricing.calculate_greeks(contract, spot, vol)
            
            # Gamma scaled by position
            position_gamma = greeks.gamma * pos.quantity * 100
            total_gamma += position_gamma
        
        # Gamma P&L formula: 0.5 * gamma * (dS)^2
        gamma_pnl = 0.5 * total_gamma * spot_change ** 2
        self.cumulative_gamma += gamma_pnl
        return gamma_pnl
    
    def attribute_vega(
        self,
        positions: Dict[str, 'Position'],
        spot: float,
        vol_surface: VolatilitySurface,
        vol_change_pct: float
    ) -> float:
        """
        Calculate vega P&L from volatility changes.
        Vega P&L = portfolio_vega * vol_change (in %)
        """
        total_vega = 0.0
        
        for pos in positions.values():
            if pos.quantity == 0:
                continue
            
            contract = pos.contract
            vol = vol_surface.get_vol(spot, contract.strike, contract.time_to_expiry)
            greeks = self.pricing.calculate_greeks(contract, spot, vol)
            
            position_vega = greeks.vega * pos.quantity * 100
            total_vega += position_vega
        
        vega_pnl = total_vega * vol_change_pct
        self.cumulative_vega += vega_pnl
        return vega_pnl
    
    def attribute_spread(self, edge_captured: float):
        """Record spread/edge P&L from market making"""
        self.cumulative_spread += edge_captured
    
    def attribute_hedge(self, shares: int, price: float, current_spot: float):
        """
        Track hedge P&L.
        When we hedge, we're locking in gamma P&L.
        """
        self.hedge_trades.append((len(self.price_history), shares, price))
        self.hedge_position += shares
        
        # Calculate P&L impact of this hedge
        # Previous hedges now have P&L vs current price
        hedge_pnl = 0.0
        for _, s, p in self.hedge_trades[:-1]:
            hedge_pnl += s * (current_spot - p)
        
        self.cumulative_hedge = hedge_pnl
    
    def calculate_hedge_pnl(self, current_spot: float) -> float:
        """Calculate total hedge P&L at current spot"""
        total = 0.0
        for _, shares, price in self.hedge_trades:
            total += shares * (current_spot - price)
        return total
    
    def create_snapshot(
        self,
        timestamp: float,
        spot: float,
        positions: Dict[str, 'Position'],
        vol_surface: VolatilitySurface
    ) -> PnLSnapshot:
        """Create a P&L attribution snapshot"""
        
        # Calculate current Greeks
        total_delta = 0.0
        total_gamma = 0.0
        total_theta = 0.0
        total_vega = 0.0
        
        for pos in positions.values():
            if pos.quantity == 0:
                continue
            
            contract = pos.contract
            vol = vol_surface.get_vol(spot, contract.strike, contract.time_to_expiry)
            greeks = self.pricing.calculate_greeks(contract, spot, vol)
            mult = pos.quantity * 100
            
            total_delta += greeks.delta * mult
            total_gamma += greeks.gamma * mult
            total_theta += greeks.theta * mult
            total_vega += greeks.vega * mult
        
        # Add hedge delta
        total_delta += self.hedge_position
        
        snapshot = PnLSnapshot(
            timestamp=timestamp,
            spot=spot,
            theta_pnl=self.cumulative_theta,
            gamma_pnl=self.cumulative_gamma,
            vega_pnl=self.cumulative_vega,
            spread_pnl=self.cumulative_spread,
            hedge_pnl=self.calculate_hedge_pnl(spot),
            total_pnl=(self.cumulative_theta + self.cumulative_gamma + 
                      self.cumulative_vega + self.cumulative_spread +
                      self.calculate_hedge_pnl(spot)),
            delta=total_delta,
            gamma=total_gamma,
            theta=total_theta,
            vega=total_vega
        )
        
        self.snapshots.append(snapshot)
        return snapshot
    
    def analyze_gamma_scalping(
        self,
        positions: Dict[str, 'Position'],
        spot: float,
        vol_surface: VolatilitySurface
    ) -> GammaScalpingMetrics:
        """
        Analyze gamma scalping performance.
        Compares realized vol to implied vol to determine
        if gamma trading is profitable.
        """
        implied_vol = vol_surface.atm_vol
        realized_vol = self.calculate_realized_vol()
        
        # Theoretical gamma P&L
        # If realized > implied, long gamma profits
        # P&L ~ 0.5 * gamma * S^2 * (realized^2 - implied^2) * T
        total_gamma = 0.0
        for pos in positions.values():
            if pos.quantity == 0:
                continue
            vol = vol_surface.get_vol(spot, pos.contract.strike, pos.contract.time_to_expiry)
            greeks = self.pricing.calculate_greeks(pos.contract, spot, vol)
            total_gamma += greeks.gamma * pos.quantity * 100
        
        # Variance difference (annualized)
        var_diff = realized_vol ** 2 - implied_vol ** 2
        
        # Theoretical daily gamma P&L
        theoretical = 0.5 * total_gamma * spot ** 2 * var_diff / 252
        
        # Actual is what we captured through hedging
        actual = self.cumulative_gamma + self.calculate_hedge_pnl(spot)
        
        efficiency = actual / theoretical if abs(theoretical) > 1 else 1.0
        
        return GammaScalpingMetrics(
            implied_vol=implied_vol,
            realized_vol=realized_vol,
            theoretical_gamma_pnl=theoretical,
            actual_gamma_pnl=actual,
            hedge_efficiency=efficiency
        )
    
    def get_pnl_summary(self) -> Dict[str, float]:
        """Get summary of P&L attribution"""
        hedge_pnl = self.calculate_hedge_pnl(self.last_spot) if self.last_spot else 0
        total = (self.cumulative_theta + self.cumulative_gamma + 
                self.cumulative_vega + self.cumulative_spread + hedge_pnl)
        
        return {
            'theta_pnl': round(self.cumulative_theta, 2),
            'gamma_pnl': round(self.cumulative_gamma, 2),
            'vega_pnl': round(self.cumulative_vega, 2),
            'spread_pnl': round(self.cumulative_spread, 2),
            'hedge_pnl': round(hedge_pnl, 2),
            'total_pnl': round(total, 2),
            'theta_pct': round(self.cumulative_theta / total * 100, 1) if total != 0 else 0,
            'gamma_pct': round((self.cumulative_gamma + hedge_pnl) / total * 100, 1) if total != 0 else 0,
            'vega_pct': round(self.cumulative_vega / total * 100, 1) if total != 0 else 0,
            'spread_pct': round(self.cumulative_spread / total * 100, 1) if total != 0 else 0
        }
    
    def reset(self):
        """Reset all attribution tracking"""
        self.snapshots.clear()
        self.cumulative_theta = 0.0
        self.cumulative_gamma = 0.0
        self.cumulative_vega = 0.0
        self.cumulative_spread = 0.0
        self.cumulative_hedge = 0.0
        self.price_history.clear()
        self.hedge_trades.clear()
        self.hedge_position = 0
        self.last_spot = None
        self.last_vol_level = None
