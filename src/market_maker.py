"""
Options Market Maker Engine
Core logic for quote generation, inventory management, and spread adjustment.
Implements strategies used by professional market makers like SIG and Citadel.
"""

import time
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
from enum import Enum

from pricing_engine import BlackScholesEngine, OptionContract, OptionType, Greeks, VolatilitySurface


class Side(Enum):
    BID = "bid"
    ASK = "ask"


@dataclass
class Quote:
    """Two-sided market quote"""
    contract: OptionContract
    bid_price: float
    ask_price: float
    bid_size: int
    ask_size: int
    theo_price: float
    implied_vol: float
    timestamp: float = field(default_factory=time.time)
    
    @property
    def spread(self) -> float:
        return self.ask_price - self.bid_price
    
    @property
    def mid(self) -> float:
        return (self.bid_price + self.ask_price) / 2
    
    @property
    def edge_bps(self) -> float:
        """Edge captured per side in basis points"""
        if self.theo_price <= 0:
            return 0
        return (self.spread / 2) / self.theo_price * 10000


@dataclass
class Position:
    """Position in a single option contract"""
    contract: OptionContract
    quantity: int = 0
    avg_price: float = 0.0
    realized_pnl: float = 0.0
    
    def update(self, fill_qty: int, fill_price: float):
        """Update position after a fill"""
        if self.quantity == 0:
            self.avg_price = fill_price
            self.quantity = fill_qty
        elif (self.quantity > 0) == (fill_qty > 0):
            # Adding to position
            total_cost = self.quantity * self.avg_price + fill_qty * fill_price
            self.quantity += fill_qty
            self.avg_price = total_cost / self.quantity if self.quantity != 0 else 0
        else:
            # Reducing/closing position
            close_qty = min(abs(fill_qty), abs(self.quantity))
            pnl_per_contract = (fill_price - self.avg_price) if self.quantity > 0 else (self.avg_price - fill_price)
            self.realized_pnl += close_qty * pnl_per_contract * 100  # 100 shares per contract
            
            remaining = abs(fill_qty) - close_qty
            self.quantity += fill_qty
            if remaining > 0:
                self.avg_price = fill_price


@dataclass
class Fill:
    """Trade execution record"""
    contract: OptionContract
    side: Side
    quantity: int
    price: float
    timestamp: float
    is_hedge: bool = False
    theo_price: float = 0.0
    
    @property
    def edge_captured(self) -> float:
        """Edge captured on this fill (positive = good)"""
        if self.side == Side.BID:
            return (self.theo_price - self.price) * self.quantity * 100
        return (self.price - self.theo_price) * self.quantity * 100


@dataclass
class PortfolioGreeks:
    """Aggregate portfolio Greeks"""
    delta: float = 0.0
    gamma: float = 0.0
    theta: float = 0.0
    vega: float = 0.0
    
    @property
    def dollar_delta(self) -> float:
        return self.delta
    
    def gamma_pnl_1pct(self, spot: float) -> float:
        """P&L from gamma for 1% spot move"""
        return 0.5 * self.gamma * (spot * 0.01) ** 2


class InventoryManager:
    """
    Inventory risk management with spread adjustment.
    Implements Avellaneda-Stoikov style inventory control.
    """
    
    def __init__(
        self,
        max_delta: float = 500,
        max_gamma: float = 50,
        max_vega: float = 2500,
        max_position: int = 50,
        inventory_skew_factor: float = 0.0002,
        risk_aversion: float = 0.1
    ):
        self.max_delta = max_delta
        self.max_gamma = max_gamma
        self.max_vega = max_vega
        self.max_position = max_position
        self.inventory_skew_factor = inventory_skew_factor
        self.risk_aversion = risk_aversion
    
    def calculate_spread_multiplier(self, greeks: PortfolioGreeks) -> float:
        """Calculate spread widening based on Greek utilization"""
        delta_util = abs(greeks.delta) / self.max_delta
        gamma_util = abs(greeks.gamma) / self.max_gamma
        vega_util = abs(greeks.vega) / self.max_vega
        
        max_util = max(delta_util, gamma_util, vega_util)
        
        # Quadratic spread widening as limits approach
        # At 50% utilization: 1.25x spread
        # At 80% utilization: 2.28x spread
        # At 100% utilization: 3x spread
        return 1.0 + self.risk_aversion * max_util + 2.0 * max_util ** 2
    
    def calculate_quote_skew(self, greeks: PortfolioGreeks, base_spread: float) -> float:
        """
        Calculate quote skew to encourage inventory reduction.
        Positive skew = raise both bid and ask (encourage selling)
        """
        return -greeks.delta * self.inventory_skew_factor * base_spread
    
    def check_position_limit(self, current_qty: int, fill_qty: int) -> bool:
        """Check if fill would breach position limits"""
        new_qty = current_qty + fill_qty
        return abs(new_qty) <= self.max_position
    
    def get_utilization(self, greeks: PortfolioGreeks) -> Dict[str, float]:
        """Get current Greek utilization as percentages"""
        return {
            'delta': abs(greeks.delta) / self.max_delta * 100,
            'gamma': abs(greeks.gamma) / self.max_gamma * 100,
            'vega': abs(greeks.vega) / self.max_vega * 100
        }


class DeltaHedger:
    """
    Real-time delta hedging logic.
    Implements band-based hedging to reduce transaction costs.
    """
    
    def __init__(
        self,
        hedge_threshold: float = 100,
        hedge_band: float = 0.2,
        target_delta: float = 0.0,
        min_hedge_interval: float = 0.5
    ):
        self.hedge_threshold = hedge_threshold
        self.hedge_band = hedge_band
        self.target_delta = target_delta
        self.min_hedge_interval = min_hedge_interval
        self.last_hedge_time = 0
        self.hedge_history: List[Tuple[float, int, float]] = []  # (timestamp, shares, price)
    
    def should_hedge(self, portfolio_delta: float, current_time: float) -> Tuple[bool, int]:
        """
        Determine if hedging is needed.
        Returns (should_hedge, shares_to_trade) where negative = sell
        """
        if current_time - self.last_hedge_time < self.min_hedge_interval:
            return False, 0
        
        delta_deviation = portfolio_delta - self.target_delta
        
        # Only hedge if outside band
        if abs(delta_deviation) < self.hedge_threshold * (1 - self.hedge_band):
            return False, 0
        
        if abs(delta_deviation) >= self.hedge_threshold:
            shares = -int(round(delta_deviation))
            return True, shares
        
        return False, 0
    
    def record_hedge(self, timestamp: float, shares: int, price: float):
        """Record a hedge execution"""
        self.last_hedge_time = timestamp
        self.hedge_history.append((timestamp, shares, price))
    
    def get_hedge_pnl(self, current_price: float) -> float:
        """Calculate realized + unrealized P&L from hedging"""
        total_shares = 0
        total_cost = 0
        
        for _, shares, price in self.hedge_history:
            total_shares += shares
            total_cost += shares * price
        
        if total_shares == 0:
            return -total_cost  # All closed, return realized
        
        return total_shares * current_price - total_cost


class MarketMaker:
    """
    Main market making engine combining pricing, inventory, and hedging.
    """
    
    def __init__(
        self,
        underlying: str = "SPY",
        base_spread_bps: float = 15,
        min_spread: float = 0.02,
        quote_size: int = 10,
        risk_free_rate: float = 0.05
    ):
        self.underlying = underlying
        self.base_spread_bps = base_spread_bps
        self.min_spread = min_spread
        self.quote_size = quote_size
        
        # Components
        self.pricing = BlackScholesEngine(risk_free_rate)
        self.vol_surface = VolatilitySurface()
        self.inventory = InventoryManager()
        self.hedger = DeltaHedger()
        
        # State
        self.positions: Dict[str, Position] = {}
        self.stock_position: int = 0
        self.fills: List[Fill] = []
        self.quotes: Dict[str, Quote] = {}
        self.cash: float = 0
    
    def get_position(self, contract: OptionContract) -> Position:
        """Get or create position for contract"""
        key = contract.key
        if key not in self.positions:
            self.positions[key] = Position(contract)
        return self.positions[key]
    
    def calculate_portfolio_greeks(self, spot: float) -> PortfolioGreeks:
        """Calculate aggregate portfolio Greeks"""
        total = PortfolioGreeks()
        
        for pos in self.positions.values():
            if pos.quantity == 0:
                continue
            
            vol = self.vol_surface.get_vol(spot, pos.contract.strike, pos.contract.time_to_expiry)
            greeks = self.pricing.calculate_greeks(pos.contract, spot, vol)
            
            # Scale by position (100 shares per contract)
            mult = pos.quantity * 100
            total.delta += greeks.delta * mult
            total.gamma += greeks.gamma * mult
            total.theta += greeks.theta * mult
            total.vega += greeks.vega * mult
        
        # Add stock delta
        total.delta += self.stock_position
        
        return total
    
    def generate_quote(self, contract: OptionContract, spot: float) -> Quote:
        """Generate a two-sided quote"""
        vol = self.vol_surface.get_vol(spot, contract.strike, contract.time_to_expiry)
        theo = self.pricing.price(contract, spot, vol)
        
        # Base spread
        base_spread = max(theo * self.base_spread_bps / 10000, self.min_spread)
        
        # Inventory adjustments
        portfolio_greeks = self.calculate_portfolio_greeks(spot)
        spread_mult = self.inventory.calculate_spread_multiplier(portfolio_greeks)
        skew = self.inventory.calculate_quote_skew(portfolio_greeks, base_spread)
        
        # Final prices
        half_spread = base_spread * spread_mult / 2
        bid = max(0.01, round(theo - half_spread + skew, 2))
        ask = round(theo + half_spread + skew, 2)
        
        # Size adjustment based on position
        pos = self.get_position(contract)
        bid_size = max(1, self.quote_size - pos.quantity // 2)
        ask_size = max(1, self.quote_size + pos.quantity // 2)
        
        quote = Quote(
            contract=contract,
            bid_price=bid,
            ask_price=ask,
            bid_size=bid_size,
            ask_size=ask_size,
            theo_price=theo,
            implied_vol=vol
        )
        
        self.quotes[contract.key] = quote
        return quote
    
    def execute_fill(self, contract: OptionContract, side: Side, 
                     quantity: int, price: float, spot: float,
                     is_hedge: bool = False) -> Fill:
        """Execute a trade"""
        vol = self.vol_surface.get_vol(spot, contract.strike, contract.time_to_expiry)
        theo = self.pricing.price(contract, spot, vol)
        
        fill = Fill(
            contract=contract,
            side=side,
            quantity=quantity,
            price=price,
            timestamp=time.time(),
            is_hedge=is_hedge,
            theo_price=theo
        )
        
        # Update position
        pos = self.get_position(contract)
        fill_qty = quantity if side == Side.BID else -quantity
        pos.update(fill_qty, price)
        
        # Update cash
        if side == Side.BID:
            self.cash -= quantity * price * 100
        else:
            self.cash += quantity * price * 100
        
        self.fills.append(fill)
        return fill
    
    def execute_stock_hedge(self, shares: int, price: float, timestamp: float):
        """Execute stock hedge"""
        self.stock_position += shares
        self.cash -= shares * price
        self.hedger.record_hedge(timestamp, shares, price)
    
    def check_and_hedge(self, spot: float, current_time: float) -> Optional[Tuple[int, float]]:
        """Check if hedging needed and execute"""
        portfolio_greeks = self.calculate_portfolio_greeks(spot)
        should_hedge, shares = self.hedger.should_hedge(portfolio_greeks.delta, current_time)
        
        if should_hedge and shares != 0:
            self.execute_stock_hedge(shares, spot, current_time)
            return shares, spot
        return None
    
    def get_mark_to_market(self, spot: float) -> float:
        """Calculate total portfolio value"""
        total = self.cash
        
        # Option positions
        for pos in self.positions.values():
            if pos.quantity == 0:
                continue
            vol = self.vol_surface.get_vol(spot, pos.contract.strike, pos.contract.time_to_expiry)
            price = self.pricing.price(pos.contract, spot, vol)
            total += pos.quantity * price * 100
        
        # Stock position
        total += self.stock_position * spot
        
        return total
    
    def get_realized_pnl(self) -> float:
        """Get total realized P&L from options"""
        return sum(pos.realized_pnl for pos in self.positions.values())
    
    def get_edge_captured(self) -> float:
        """Get total edge captured from market making"""
        return sum(f.edge_captured for f in self.fills if not f.is_hedge)
    
    def generate_chain(self, spot: float, strikes: List[float], 
                       expiries: List[int]) -> List[Quote]:
        """Generate quotes for option chain"""
        quotes = []
        for expiry in expiries:
            for strike in strikes:
                for opt_type in [OptionType.CALL, OptionType.PUT]:
                    contract = OptionContract(self.underlying, strike, expiry, opt_type)
                    quotes.append(self.generate_quote(contract, spot))
        return quotes
