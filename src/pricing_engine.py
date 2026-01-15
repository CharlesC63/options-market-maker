"""
Options Pricing Engine with Black-Scholes and Greeks Calculations
Professional-grade implementation for market making simulation.
"""

import numpy as np
from scipy.stats import norm
from dataclasses import dataclass
from enum import Enum
from typing import Optional


class OptionType(Enum):
    CALL = "call"
    PUT = "put"


@dataclass
class Greeks:
    """Container for option Greeks"""
    delta: float
    gamma: float
    theta: float  # Per day
    vega: float   # Per 1% vol move
    rho: float    # Per 1% rate move
    
    def to_dict(self) -> dict:
        return {
            'delta': round(self.delta, 6),
            'gamma': round(self.gamma, 6),
            'theta': round(self.theta, 4),
            'vega': round(self.vega, 4),
            'rho': round(self.rho, 4)
        }
    
    def scale(self, multiplier: float) -> 'Greeks':
        """Scale all Greeks by a multiplier"""
        return Greeks(
            delta=self.delta * multiplier,
            gamma=self.gamma * multiplier,
            theta=self.theta * multiplier,
            vega=self.vega * multiplier,
            rho=self.rho * multiplier
        )
    
    def __add__(self, other: 'Greeks') -> 'Greeks':
        return Greeks(
            delta=self.delta + other.delta,
            gamma=self.gamma + other.gamma,
            theta=self.theta + other.theta,
            vega=self.vega + other.vega,
            rho=self.rho + other.rho
        )


@dataclass
class OptionContract:
    """Represents an option contract"""
    underlying: str
    strike: float
    expiry_days: float
    option_type: OptionType
    
    @property
    def time_to_expiry(self) -> float:
        return max(self.expiry_days / 365.0, 1/365)
    
    @property
    def key(self) -> str:
        return f"{self.underlying}_{self.strike}_{self.expiry_days}_{self.option_type.value}"
    
    def __hash__(self):
        return hash(self.key)
    
    def __eq__(self, other):
        if not isinstance(other, OptionContract):
            return False
        return self.key == other.key
    
    def age_by(self, days: float) -> 'OptionContract':
        """Return new contract aged by specified days"""
        return OptionContract(
            self.underlying,
            self.strike,
            max(0, self.expiry_days - days),
            self.option_type
        )


class BlackScholesEngine:
    """Black-Scholes pricing engine for European options."""
    
    def __init__(self, risk_free_rate: float = 0.05):
        self.risk_free_rate = risk_free_rate
    
    def _d1(self, S: float, K: float, T: float, r: float, sigma: float) -> float:
        return (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    
    def _d2(self, d1: float, sigma: float, T: float) -> float:
        return d1 - sigma * np.sqrt(T)
    
    def price(self, contract: OptionContract, spot: float, volatility: float) -> float:
        S, K, T, r, sigma = spot, contract.strike, contract.time_to_expiry, self.risk_free_rate, volatility
        d1 = self._d1(S, K, T, r, sigma)
        d2 = self._d2(d1, sigma, T)
        
        if contract.option_type == OptionType.CALL:
            return max(0, S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2))
        return max(0, K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1))
    
    def calculate_greeks(self, contract: OptionContract, spot: float, volatility: float) -> Greeks:
        S, K, T, r, sigma = spot, contract.strike, contract.time_to_expiry, self.risk_free_rate, volatility
        d1 = self._d1(S, K, T, r, sigma)
        d2 = self._d2(d1, sigma, T)
        pdf_d1 = norm.pdf(d1)
        
        # Delta
        delta = norm.cdf(d1) if contract.option_type == OptionType.CALL else norm.cdf(d1) - 1
        
        # Gamma (same for calls and puts)
        gamma = pdf_d1 / (S * sigma * np.sqrt(T))
        
        # Theta (daily)
        if contract.option_type == OptionType.CALL:
            theta = (-(S * pdf_d1 * sigma) / (2 * np.sqrt(T)) - r * K * np.exp(-r * T) * norm.cdf(d2)) / 365
        else:
            theta = (-(S * pdf_d1 * sigma) / (2 * np.sqrt(T)) + r * K * np.exp(-r * T) * norm.cdf(-d2)) / 365
        
        # Vega (per 1% vol move)
        vega = S * np.sqrt(T) * pdf_d1 / 100
        
        # Rho (per 1% rate move)
        if contract.option_type == OptionType.CALL:
            rho = K * T * np.exp(-r * T) * norm.cdf(d2) / 100
        else:
            rho = -K * T * np.exp(-r * T) * norm.cdf(-d2) / 100
        
        return Greeks(delta, gamma, theta, vega, rho)
    
    def implied_volatility(self, contract: OptionContract, spot: float, 
                           market_price: float, precision: float = 1e-6) -> Optional[float]:
        sigma = np.sqrt(2 * np.pi / contract.time_to_expiry) * market_price / spot
        sigma = max(0.01, min(sigma, 2.0))
        
        for _ in range(100):
            price = self.price(contract, spot, sigma)
            vega_abs = self.calculate_greeks(contract, spot, sigma).vega * 100
            if abs(vega_abs) < 1e-10:
                return None
            diff = market_price - price
            if abs(diff) < precision:
                return sigma
            sigma = max(0.001, min(sigma + diff / vega_abs, 5.0))
        return None


class VolatilitySurface:
    """Volatility surface with term structure and skew."""
    
    def __init__(self, atm_vol: float = 0.20, skew: float = 0.1, term_slope: float = 0.02):
        self.atm_vol = atm_vol
        self.skew = skew
        self.term_slope = term_slope
        self._shift = 0.0
    
    def get_vol(self, spot: float, strike: float, tte: float) -> float:
        moneyness = np.log(strike / spot)
        skew_adj = -self.skew * moneyness / 0.10
        term_adj = self.term_slope * (np.sqrt(tte) - np.sqrt(30/365))
        return max(0.05, min(self.atm_vol + skew_adj + term_adj + self._shift, 1.0))
    
    def shift(self, delta: float):
        self._shift += delta
    
    def reset(self):
        self._shift = 0.0
