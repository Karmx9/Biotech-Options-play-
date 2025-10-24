"""
Real-Time Put-Call Parity Violation Scanner
Detects arbitrage opportunities in options chains
"""

import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from scipy.stats import norm
import warnings
warnings.filterwarnings('ignore')

class ParityScanner:
    def __init__(self, api_key, risk_free_rate=0.045):
        """
        Initialize scanner with API credentials
        
        Args:
            api_key: Your broker API key (Tradier, Polygon, TDA, IBKR)
            risk_free_rate: Current risk-free rate (default 4.5%)
        """
        self.api_key = api_key
        self.rfr = risk_free_rate
        self.base_url = "https://api.tradier.com/v1"  # Using Tradier as example
        
    def get_option_chain(self, symbol, expiration=None):
        """Fetch options chain for a symbol"""
        headers = {
            'Authorization': f'Bearer {self.api_key}',
            'Accept': 'application/json'
        }
        
        # Get expirations if not specified
        if not expiration:
            exp_url = f"{self.base_url}/markets/options/expirations"
            params = {'symbol': symbol}
            r = requests.get(exp_url, params=params, headers=headers)
            expirations = r.json()['expirations']['date']
            expiration = expirations[0]  # Nearest expiration
        
        # Get option chain
        chain_url = f"{self.base_url}/markets/options/chains"
        params = {
            'symbol': symbol,
            'expiration': expiration,
            'greeks': 'true'
        }
        
        response = requests.get(chain_url, params=params, headers=headers)
        return response.json()
    
    def get_stock_price(self, symbol):
        """Get current stock price"""
        headers = {
            'Authorization': f'Bearer {self.api_key}',
            'Accept': 'application/json'
        }
        
        url = f"{self.base_url}/markets/quotes"
        params = {'symbols': symbol}
        
        response = requests.get(url, params=params, headers=headers)
        data = response.json()
        
        return data['quotes']['quote']['last']
    
    def calculate_parity_violation(self, stock_price, strike, call_bid, call_ask, 
                                   put_bid, put_ask, dte, dividend_yield=0):
        """
        Calculate put-call parity violation
        
        Returns:
            dict with violation amount and trade type
        """
        # Time to expiration in years
        t = dte / 365.0
        
        # Present value of strike
        pv_strike = strike * np.exp(-self.rfr * t)
        
        # Present value of dividends (if any)
        pv_div = stock_price * (1 - np.exp(-dividend_yield * t))
        
        # Theoretical parity
        # C - P = S - PV(K) - PV(Div)
        theoretical_diff = stock_price - pv_strike - pv_div
        
        # Actual market prices (use mid-points)
        call_mid = (call_bid + call_ask) / 2
        put_mid = (put_bid + put_ask) / 2
        actual_diff = call_mid - put_mid
        
        # Violation amount
        violation = actual_diff - theoretical_diff
        
        # Account for bid-ask spread costs
        spread_cost = (call_ask - call_bid) / 2 + (put_ask - put_bid) / 2
        
        # Net violation after transaction costs
        net_violation = abs(violation) - spread_cost
        
        result = {
            'strike': strike,
            'stock_price': stock_price,
            'call_bid': call_bid,
            'call_ask': call_ask,
            'put_bid': put_bid,
            'put_ask': put_ask,
            'theoretical_diff': theoretical_diff,
            'actual_diff': actual_diff,
            'violation': violation,
            'spread_cost': spread_cost,
            'net_violation': net_violation,
            'profitable': net_violation > 0.05,  # Min $5 profit per contract
            'dte': dte
        }
        
        # Determine trade type
        if net_violation > 0.05:
            if violation > 0:  # Calls overpriced relative to puts
                result['trade_type'] = 'REVERSAL'
                result['trade_details'] = {
                    'short_stock': stock_price,
                    'buy_call': call_ask,
                    'sell_put': put_bid,
                    'max_profit': net_violation * 100  # Per contract
                }
            else:  # Puts overpriced relative to calls
                result['trade_type'] = 'CONVERSION'
                result['trade_details'] = {
                    'long_stock': stock_price,
                    'sell_call': call_bid,
                    'buy_put': put_ask,
                    'max_profit': net_violation * 100
                }
        else:
            result['trade_type'] = 'NONE'
            result['trade_details'] = None
            
        return result
    
    def scan_chain_for_arbitrage(self, symbol, min_dte=7, max_dte=60):
        """
        Scan entire options chain for arbitrage opportunities
        
        Args:
            symbol: Stock ticker
            min_dte: Minimum days to expiration
            max_dte: Maximum days to expiration
            
        Returns:
            DataFrame of arbitrage opportunities
        """
        print(f"Scanning {symbol} for arbitrage opportunities...")
        
        # Get stock price
        stock_price = self.get_stock_price(symbol)
        print(f"Current stock price: ${stock_price:.2f}")
        
        # Get options chain
        chain_data = self.get_option_chain(symbol)
        
        opportunities = []
        
        # Parse options chain
        if 'options' in chain_data and chain_data['options']:
            options = chain_data['options']['option']
            
            # Group by strike and expiration
            strikes = {}
            for opt in options:
                exp = opt['expiration']
                strike = opt['strike']
                opt_type = opt['option_type']
                
                # Calculate DTE
                exp_date = datetime.strptime(exp, '%Y-%m-%d')
                dte = (exp_date - datetime.now()).days
                
                if dte < min_dte or dte > max_dte:
                    continue
                
                key = (strike, exp)
                if key not in strikes:
                    strikes[key] = {'dte': dte}
                
                if opt_type == 'call':
                    strikes[key]['call_bid'] = opt['bid']
                    strikes[key]['call_ask'] = opt['ask']
                    strikes[key]['call_volume'] = opt.get('volume', 0)
                    strikes[key]['call_oi'] = opt.get('open_interest', 0)
                else:
                    strikes[key]['put_bid'] = opt['bid']
                    strikes[key]['put_ask'] = opt['ask']
                    strikes[key]['put_volume'] = opt.get('volume', 0)
                    strikes[key]['put_oi'] = opt.get('open_interest', 0)
            
            # Check each strike for parity violations
            for (strike, exp), data in strikes.items():
                # Must have both call and put data
                if all(k in data for k in ['call_bid', 'call_ask', 'put_bid', 'put_ask']):
                    # Skip if no liquidity
                    if (data.get('call_oi', 0) < 10 or data.get('put_oi', 0) < 10):
                        continue
                    
                    result = self.calculate_parity_violation(
                        stock_price=stock_price,
                        strike=strike,
                        call_bid=data['call_bid'],
                        call_ask=data['call_ask'],
                        put_bid=data['put_bid'],
                        put_ask=data['put_ask'],
                        dte=data['dte']
                    )
                    
                    if result['profitable']:
                        result['symbol'] = symbol
                        result['expiration'] = exp
                        result['call_oi'] = data.get('call_oi', 0)
                        result['put_oi'] = data.get('put_oi', 0)
                        opportunities.append(result)
        
        if opportunities:
            df = pd.DataFrame(opportunities)
            df = df.sort_values('net_violation', ascending=False)
            return df
        else:
            print(f"No arbitrage opportunities found for {symbol}")
            return pd.DataFrame()
    
    def calculate_box_spread(self, symbol, strike_low, strike_high, expiration):
        """
        Calculate box spread arbitrage
        Box = (Long Call Low + Short Put Low) + (Short Call High + Long Put High)
        """
        chain = self.get_option_chain(symbol, expiration)
        stock_price = self.get_stock_price(symbol)
        
        # Find the specific strikes
        options = chain['options']['option']
        
        low_call = low_put = high_call = high_put = None
        
        for opt in options:
            if opt['strike'] == strike_low:
                if opt['option_type'] == 'call':
                    low_call = opt
                else:
                    low_put = opt
            elif opt['strike'] == strike_high:
                if opt['option_type'] == 'call':
                    high_call = opt
                else:
                    high_put = opt
        
        if not all([low_call, low_put, high_call, high_put]):
            return {'error': 'Missing options data'}
        
        # Calculate box cost
        box_cost = (low_call['ask'] - low_put['bid']) - (high_call['bid'] - high_put['ask'])
        
        # Theoretical box value (always = difference in strikes)
        box_value = strike_high - strike_low
        
        # Profit
        profit = box_value - box_cost
        
        return {
            'symbol': symbol,
            'expiration': expiration,
            'strike_low': strike_low,
            'strike_high': strike_high,
            'box_cost': box_cost,
            'box_value': box_value,
            'profit_per_contract': profit * 100,
            'profitable': profit > 0.10,  # Min $10 profit
            'trade_details': {
                'buy_low_call': low_call['ask'],
                'sell_low_put': low_put['bid'],
                'sell_high_call': high_call['bid'],
                'buy_high_put': high_put['ask']
            }
        }


# Usage Example
if __name__ == "__main__":
    # Initialize scanner (replace with your API key)
    API_KEY = "your_api_key_here"
    scanner = ParityScanner(API_KEY)
    
    # Scan a biotech stock
    symbol = "SAVA"  # Example biotech
    
    # Find parity violations
    arb_opps = scanner.scan_chain_for_arbitrage(symbol, min_dte=7, max_dte=45)
    
    if not arb_opps.empty:
        print("\n" + "="*80)
        print(f"ARBITRAGE OPPORTUNITIES FOUND FOR {symbol}")
        print("="*80)
        
        for idx, opp in arb_opps.iterrows():
            print(f"\nStrike: ${opp['strike']:.2f} | Expiration: {opp['expiration']} | DTE: {opp['dte']}")
            print(f"Trade Type: {opp['trade_type']}")
            print(f"Net Violation: ${opp['net_violation']:.2f} per share")
            print(f"Max Profit: ${opp['trade_details']['max_profit']:.2f} per contract")
            print(f"Liquidity - Call OI: {opp['call_oi']} | Put OI: {opp['put_oi']}")
            print("-"*80)
    
    # Example box spread check
    print("\nChecking box spread...")
    box = scanner.calculate_box_spread(symbol, strike_low=50, strike_high=55, expiration='2025-11-21')
    
    if box.get('profitable'):
        print(f"\nBOX SPREAD ARBITRAGE FOUND!")
        print(f"Profit: ${box['profit_per_contract']:.2f} per contract")
        print(f"Trade Details: {box['trade_details']}")
