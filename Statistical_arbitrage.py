"""
Post-Catalyst Statistical Arbitrage Detector
Identifies mispricing patterns after biotech catalyst events
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import requests
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

class CatalystArbDetector:
    def __init__(self, api_key):
        self.api_key = api_key
        self.base_url = "https://api.tradier.com/v1"
        
    def get_historical_iv(self, symbol, days_back=90):
        """Get historical IV data to establish baseline"""
        headers = {
            'Authorization': f'Bearer {self.api_key}',
            'Accept': 'application/json'
        }
        
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days_back)
        
        url = f"{self.base_url}/markets/history"
        params = {
            'symbol': symbol,
            'start': start_date.strftime('%Y-%m-%d'),
            'end': end_date.strftime('%Y-%m-%d')
        }
        
        response = requests.get(url, params=params, headers=headers)
        
        # Calculate historical volatility from price history
        if response.status_code == 200:
            data = response.json()
            if 'history' in data and data['history']:
                df = pd.DataFrame(data['history']['day'])
                df['returns'] = df['close'].pct_change()
                hv = df['returns'].std() * np.sqrt(252)  # Annualized
                return hv
        
        return None
    
    def get_current_iv_by_expiration(self, symbol):
        """Get IV across all expirations to detect term structure"""
        headers = {
            'Authorization': f'Bearer {self.api_key}',
            'Accept': 'application/json'
        }
        
        # Get all expirations
        exp_url = f"{self.base_url}/markets/options/expirations"
        params = {'symbol': symbol}
        r = requests.get(exp_url, params=params, headers=headers)
        
        if r.status_code != 200:
            return None
        
        expirations = r.json()['expirations']['date']
        
        iv_structure = []
        
        for exp in expirations[:6]:  # Check first 6 expirations
            chain_url = f"{self.base_url}/markets/options/chains"
            params = {
                'symbol': symbol,
                'expiration': exp,
                'greeks': 'true'
            }
            
            response = requests.get(chain_url, params=params, headers=headers)
            
            if response.status_code == 200:
                data = response.json()
                if 'options' in data and data['options']:
                    options = data['options']['option']
                    
                    # Get ATM IV
                    stock_price = self.get_stock_price(symbol)
                    atm_options = [o for o in options if abs(o['strike'] - stock_price) < 2]
                    
                    if atm_options:
                        avg_iv = np.mean([o.get('greeks', {}).get('mid_iv', 0) for o in atm_options if o.get('greeks')])
                        
                        exp_date = datetime.strptime(exp, '%Y-%m-%d')
                        dte = (exp_date - datetime.now()).days
                        
                        iv_structure.append({
                            'expiration': exp,
                            'dte': dte,
                            'iv': avg_iv
                        })
        
        return pd.DataFrame(iv_structure)
    
    def get_stock_price(self, symbol):
        """Get current stock price and volume"""
        headers = {
            'Authorization': f'Bearer {self.api_key}',
            'Accept': 'application/json'
        }
        
        url = f"{self.base_url}/markets/quotes"
        params = {'symbols': symbol}
        
        response = requests.get(url, params=params, headers=headers)
        data = response.json()
        quote = data['quotes']['quote']
        
        return {
            'price': quote['last'],
            'volume': quote.get('volume', 0),
            'avg_volume': quote.get('average_volume', 0),
            'change_pct': quote.get('change_percentage', 0)
        }
    
    def detect_volatility_crush_opportunity(self, symbol, pre_event_iv=None):
        """
        Detect if IV is still elevated post-catalyst
        Signal: Sell straddles/strangles if IV > HV + 30%
        """
        # Get current IV structure
        iv_structure = self.get_current_iv_by_expiration(symbol)
        
        if iv_structure is None or iv_structure.empty:
            return None
        
        # Get historical volatility
        hv = self.get_historical_iv(symbol)
        
        if hv is None:
            return None
        
        # Get stock info
        stock_info = self.get_stock_price(symbol)
        
        # Check if there's abnormal volume (catalyst likely occurred)
        volume_ratio = stock_info['volume'] / stock_info['avg_volume'] if stock_info['avg_volume'] > 0 else 1
        
        opportunities = []
        
        for idx, row in iv_structure.iterrows():
            current_iv = row['iv']
            dte = row['dte']
            
            # Calculate IV percentile (relative to HV)
            iv_premium = (current_iv - hv) / hv * 100
            
            # Signals for volatility crush trade
            signal_strength = 0
            reasons = []
            
            # Signal 1: IV significantly higher than HV
            if iv_premium > 30:
                signal_strength += 3
                reasons.append(f"IV {iv_premium:.1f}% above HV")
            
            # Signal 2: High volume (catalyst occurred)
            if volume_ratio > 2:
                signal_strength += 2
                reasons.append(f"Volume {volume_ratio:.1f}x average")
            
            # Signal 3: Front month IV > back month (backwardation)
            if idx > 0:
                prev_iv = iv_structure.iloc[idx-1]['iv']
                if current_iv < prev_iv:
                    signal_strength += 2
                    reasons.append("IV term structure inverted")
            
            # Signal 4: Near-term expiration (7-30 days optimal)
            if 7 <= dte <= 30:
                signal_strength += 1
                reasons.append(f"Optimal DTE ({dte} days)")
            
            if signal_strength >= 4:  # Minimum threshold
                opportunities.append({
                    'symbol': symbol,
                    'expiration': row['expiration'],
                    'dte': dte,
                    'current_iv': current_iv,
                    'historical_iv': hv,
                    'iv_premium': iv_premium,
                    'stock_price': stock_info['price'],
                    'volume_ratio': volume_ratio,
                    'signal_strength': signal_strength,
                    'reasons': reasons,
                    'trade_type': 'SELL_STRADDLE',
                    'recommendation': 'Sell ATM straddle/strangle'
                })
        
        return opportunities
    
    def detect_strike_arbitrage(self, symbol):
        """
        Detect strikes that haven't adjusted post-catalyst
        Find vertical spreads with mispriced strikes
        """
        headers = {
            'Authorization': f'Bearer {self.api_key}',
            'Accept': 'application/json'
        }
        
        stock_info = self.get_stock_price(symbol)
        stock_price = stock_info['price']
        
        # Get nearest expiration
        exp_url = f"{self.base_url}/markets/options/expirations"
        params = {'symbol': symbol}
        r = requests.get(exp_url, params=params, headers=headers)
        
        if r.status_code != 200:
            return None
        
        expiration = r.json()['expirations']['date'][0]
        
        # Get full chain
        chain_url = f"{self.base_url}/markets/options/chains"
        params = {
            'symbol': symbol,
            'expiration': expiration,
            'greeks': 'true'
        }
        
        response = requests.get(chain_url, params=params, headers=headers)
        
        if response.status_code != 200:
            return None
        
        options = response.json()['options']['option']
        
        # Separate calls and puts
        calls = sorted([o for o in options if o['option_type'] == 'call'], 
                      key=lambda x: x['strike'])
        puts = sorted([o for o in options if o['option_type'] == 'put'], 
                     key=lambda x: x['strike'])
        
        opportunities = []
        
        # Check call verticals
        for i in range(len(calls) - 1):
            lower = calls[i]
            upper = calls[i + 1]
            
            if lower.get('open_interest', 0) < 10 or upper.get('open_interest', 0) < 10:
                continue
            
            strike_diff = upper['strike'] - lower['strike']
            
            # Theoretical max value of vertical spread
            max_value = strike_diff
            
            # Market cost
            cost = lower['ask'] - upper['bid']
            
            # Intrinsic value
            lower_intrinsic = max(0, stock_price - lower['strike'])
            upper_intrinsic = max(0, stock_price - upper['strike'])
            
            intrinsic_spread = lower_intrinsic - upper_intrinsic
            
            # If intrinsic value is close to max value, but market price is cheap
            if intrinsic_spread > strike_diff * 0.7 and cost < intrinsic_spread * 0.85:
                profit_potential = intrinsic_spread - cost
                
                if profit_potential > 0.15:  # Min $15 profit per spread
                    opportunities.append({
                        'symbol': symbol,
                        'expiration': expiration,
                        'type': 'CALL_VERTICAL',
                        'long_strike': lower['strike'],
                        'short_strike': upper['strike'],
                        'cost': cost,
                        'max_value': max_value,
                        'intrinsic_value': intrinsic_spread,
                        'profit_potential': profit_potential * 100,
                        'roi': (profit_potential / cost * 100) if cost > 0 else 0,
                        'trade': f"Buy {lower['strike']}C @ {lower['ask']}, Sell {upper['strike']}C @ {upper['bid']}"
                    })
        
        # Check put verticals (similar logic)
        for i in range(len(puts) - 1):
            lower = puts[i]
            upper = puts[i + 1]
            
            if lower.get('open_interest', 0) < 10 or upper.get('open_interest', 0) < 10:
                continue
            
            strike_diff = upper['strike'] - lower['strike']
            max_value = strike_diff
            
            # For put spreads: sell higher strike, buy lower strike
            cost = upper['ask'] - lower['bid']
            
            upper_intrinsic = max(0, upper['strike'] - stock_price)
            lower_intrinsic = max(0, lower['strike'] - stock_price)
            
            intrinsic_spread = upper_intrinsic - lower_intrinsic
            
            if intrinsic_spread > strike_diff * 0.7 and cost < intrinsic_spread * 0.85:
                profit_potential = intrinsic_spread - cost
                
                if profit_potential > 0.15:
                    opportunities.append({
                        'symbol': symbol,
                        'expiration': expiration,
                        'type': 'PUT_VERTICAL',
                        'long_strike': upper['strike'],
                        'short_strike': lower['strike'],
                        'cost': cost,
                        'max_value': max_value,
                        'intrinsic_value': intrinsic_spread,
                        'profit_potential': profit_potential * 100,
                        'roi': (profit_potential / cost * 100) if cost > 0 else 0,
                        'trade': f"Buy {upper['strike']}P @ {upper['ask']}, Sell {lower['strike']}P @ {lower['bid']}"
                    })
        
        return opportunities
    
    def detect_calendar_arbitrage(self, symbol):
        """
        Detect calendar spread opportunities when front-month crushed but back-month elevated
        """
        iv_structure = self.get_current_iv_by_expiration(symbol)
        
        if iv_structure is None or len(iv_structure) < 2:
            return None
        
        stock_info = self.get_stock_price(symbol)
        stock_price = stock_info['price']
        
        opportunities = []
        
        # Compare front month vs back month IV
        for i in range(len(iv_structure) - 1):
            front = iv_structure.iloc[i]
            back = iv_structure.iloc[i + 1]
            
            # Signal: Front month crushed, back month still elevated
            iv_diff = back['iv'] - front['iv']
            
            if iv_diff > 0.15:  # 15% IV difference
                opportunities.append({
                    'symbol': symbol,
                    'front_expiration': front['expiration'],
                    'back_expiration': back['expiration'],
                    'front_dte': front['dte'],
                    'back_dte': back['dte'],
                    'front_iv': front['iv'],
                    'back_iv': back['iv'],
                    'iv_difference': iv_diff,
                    'stock_price': stock_price,
                    'trade_type': 'CALENDAR_SPREAD',
                    'recommendation': f"Sell {front['dte']}DTE, Buy {back['dte']}DTE at ATM strike ${stock_price:.0f}",
                    'rationale': f"Back month IV {iv_diff*100:.1f}% higher than front month"
                })
        
        return opportunities
    
    def comprehensive_scan(self, symbol):
        """
        Run all arbitrage detection methods
        Returns prioritized list of opportunities
        """
        print(f"\n{'='*80}")
        print(f"COMPREHENSIVE ARBITRAGE SCAN: {symbol}")
        print(f"{'='*80}\n")
        
        results = {
            'symbol': symbol,
            'scan_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'opportunities': []
        }
        
        # Get stock context
        stock_info = self.get_stock_price(symbol)
        print(f"Stock Price: ${stock_info['price']:.2f}")
        print(f"Daily Change: {stock_info['change_pct']:.2f}%")
        print(f"Volume Ratio: {stock_info['volume'] / stock_info['avg_volume']:.2f}x\n")
        
        # 1. Volatility Crush Opportunities
        print("Scanning for Volatility Crush Opportunities...")
        vol_crush = self.detect_volatility_crush_opportunity(symbol)
        if vol_crush:
            results['opportunities'].extend(vol_crush)
            print(f"✓ Found {len(vol_crush)} volatility crush opportunities")
        else:
            print("✗ No volatility crush opportunities found")
        
        # 2. Strike Arbitrage
        print("\nScanning for Strike Mispricing...")
        strike_arb = self.detect_strike_arbitrage(symbol)
        if strike_arb:
            results['opportunities'].extend(strike_arb)
            print(f"✓ Found {len(strike_arb)} vertical spread opportunities")
        else:
            print("✗ No strike arbitrage found")
        
        # 3. Calendar Spread Arbitrage
        print("\nScanning for Calendar Spread Opportunities...")
        calendar_arb = self.detect_calendar_arbitrage(symbol)
        if calendar_arb:
            results['opportunities'].extend(calendar_arb)
            print(f"✓ Found {len(calendar_arb)} calendar spread opportunities")
        else:
            print("✗ No calendar arbitrage found")
        
        return results


# Usage Example
if __name__ == "__main__":
    API_KEY = "your_api_key_here"
    detector = CatalystArbDetector(API_KEY)
    
    # Scan a biotech that just had a catalyst
    symbol = "SAVA"
    
    # Run comprehensive scan
    results = detector.comprehensive_scan(symbol)
    
    # Display opportunities
    if results['opportunities']:
        print(f"\n{'='*80}")
        print("ACTIONABLE OPPORTUNITIES")
        print(f"{'='*80}\n")
        
        for i, opp in enumerate(results['opportunities'], 1):
            print(f"Opportunity #{i}")
            print(f"Type: {opp.get('trade_type', opp.get('type', 'N/A'))}")
            
            if 'recommendation' in opp:
                print(f"Action: {opp['recommendation']}")
            
            if 'profit_potential' in opp:
                print(f"Profit Potential: ${o
