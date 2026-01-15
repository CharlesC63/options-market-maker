"""
Tests for Options Market Making Simulator
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import pytest
import numpy as np
from pricing_engine import (
    BlackScholesEngine, OptionContract, OptionType, Greeks, VolatilitySurface
)
from market_maker import MarketMaker, Side, InventoryManager, PortfolioGreeks
from pnl_attribution import PnLAttributor
from simulator import Simulator, SimulationConfig


class TestBlackScholesEngine:
    """Tests for Black-Scholes pricing engine"""
    
    def setup_method(self):
        self.engine = BlackScholesEngine(risk_free_rate=0.05)
        self.atm_call = OptionContract("SPY", 450, 30, OptionType.CALL)
        self.atm_put = OptionContract("SPY", 450, 30, OptionType.PUT)
    
    def test_call_price_positive(self):
        """Call price should be positive"""
        price = self.engine.price(self.atm_call, 450, 0.20)
        assert price > 0
    
    def test_put_call_parity(self):
        """Put-call parity should hold"""
        spot = 450
        vol = 0.20
        call_price = self.engine.price(self.atm_call, spot, vol)
        put_price = self.engine.price(self.atm_put, spot, vol)
        
        # Put-Call Parity: C - P = S - K*e^(-rT)
        T = self.atm_call.time_to_expiry
        r = self.engine.risk_free_rate
        K = self.atm_call.strike
        
        lhs = call_price - put_price
        rhs = spot - K * np.exp(-r * T)
        
        assert abs(lhs - rhs) < 0.01
    
    def test_atm_delta_approximately_half(self):
        """ATM call delta should be approximately 0.5"""
        greeks = self.engine.calculate_greeks(self.atm_call, 450, 0.20)
        assert 0.45 < greeks.delta < 0.55
    
    def test_gamma_positive(self):
        """Gamma should always be positive"""
        greeks = self.engine.calculate_greeks(self.atm_call, 450, 0.20)
        assert greeks.gamma > 0
    
    def test_theta_negative_for_long(self):
        """Long options should have negative theta"""
        greeks = self.engine.calculate_greeks(self.atm_call, 450, 0.20)
        assert greeks.theta < 0
    
    def test_vega_positive(self):
        """Vega should be positive"""
        greeks = self.engine.calculate_greeks(self.atm_call, 450, 0.20)
        assert greeks.vega > 0
    
    def test_implied_volatility_recovery(self):
        """Should recover IV from price"""
        true_vol = 0.25
        price = self.engine.price(self.atm_call, 450, true_vol)
        recovered_vol = self.engine.implied_volatility(self.atm_call, 450, price)
        
        assert recovered_vol is not None
        assert abs(recovered_vol - true_vol) < 0.001


class TestVolatilitySurface:
    """Tests for volatility surface"""
    
    def test_atm_vol_matches_input(self):
        """ATM vol should match input"""
        surface = VolatilitySurface(atm_vol=0.25)
        vol = surface.get_vol(450, 450, 30/365)
        assert abs(vol - 0.25) < 0.02  # Allow for term adjustment
    
    def test_skew_increases_otm_put_vol(self):
        """OTM puts should have higher IV (smile)"""
        surface = VolatilitySurface(atm_vol=0.20, skew=0.1)
        atm_vol = surface.get_vol(450, 450, 30/365)
        otm_put_vol = surface.get_vol(450, 430, 30/365)  # OTM put strike
        
        assert otm_put_vol > atm_vol


class TestInventoryManager:
    """Tests for inventory risk management"""
    
    def setup_method(self):
        self.manager = InventoryManager(max_delta=500, max_gamma=50, max_vega=2500)
    
    def test_spread_increases_with_exposure(self):
        """Spread should widen with increased Greek exposure"""
        low_greeks = PortfolioGreeks(delta=100)
        high_greeks = PortfolioGreeks(delta=400)
        
        low_mult = self.manager.calculate_spread_multiplier(low_greeks)
        high_mult = self.manager.calculate_spread_multiplier(high_greeks)
        
        assert high_mult > low_mult
    
    def test_skew_reduces_inventory(self):
        """Quote skew should encourage inventory reduction"""
        long_greeks = PortfolioGreeks(delta=200)
        skew = self.manager.calculate_quote_skew(long_greeks, 0.10)
        
        # Positive delta -> negative skew (lower bids/asks to encourage selling)
        assert skew < 0


class TestMarketMaker:
    """Tests for market maker"""
    
    def setup_method(self):
        self.mm = MarketMaker(underlying="SPY")
    
    def test_quote_has_positive_spread(self):
        """Quotes should have positive bid-ask spread"""
        contract = OptionContract("SPY", 450, 30, OptionType.CALL)
        quote = self.mm.generate_quote(contract, 450)
        
        assert quote.ask_price > quote.bid_price
        assert quote.spread > 0
    
    def test_theo_between_bid_ask(self):
        """Theoretical price should be between bid and ask"""
        contract = OptionContract("SPY", 450, 30, OptionType.CALL)
        quote = self.mm.generate_quote(contract, 450)
        
        assert quote.bid_price < quote.theo_price < quote.ask_price
    
    def test_fill_updates_position(self):
        """Fills should update position"""
        contract = OptionContract("SPY", 450, 30, OptionType.CALL)
        
        self.mm.execute_fill(contract, Side.BID, 5, 10.0, 450)
        pos = self.mm.get_position(contract)
        
        assert pos.quantity == 5
        assert pos.avg_price == 10.0


class TestSimulator:
    """Tests for simulation engine"""
    
    def test_simulation_runs(self):
        """Simulation should run without errors"""
        config = SimulationConfig(
            duration_days=0.5,
            steps_per_day=10,
            seed=42
        )
        sim = Simulator(config)
        result = sim.run()
        
        assert result is not None
        assert len(result.pnl_history) > 0
    
    def test_reproducible_with_seed(self):
        """Same seed should produce same results"""
        config = SimulationConfig(duration_days=0.5, steps_per_day=10, seed=123)
        
        sim1 = Simulator(config)
        result1 = sim1.run()
        
        sim2 = Simulator(config)
        result2 = sim2.run()
        
        assert result1.final_pnl == result2.final_pnl


class TestPnLAttribution:
    """Tests for P&L attribution"""
    
    def test_theta_attribution_negative_for_short(self):
        """Short positions should have positive theta P&L"""
        engine = BlackScholesEngine()
        attributor = PnLAttributor(engine)
        
        # Create short position (would collect theta)
        contract = OptionContract("SPY", 450, 30, OptionType.CALL)
        positions = {contract.key: type('Position', (), {
            'contract': contract,
            'quantity': -10  # Short
        })()}
        
        surface = VolatilitySurface()
        theta_pnl = attributor.attribute_theta(positions, 450, surface, 1.0)
        
        # Short position should collect (positive) theta
        assert theta_pnl > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
