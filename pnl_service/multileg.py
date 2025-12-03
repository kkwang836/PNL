import pandas as pd
import numpy as np
import empyrical as emp
from functools import reduce
from .core import PNL_Template, logger  # 從 core 引入

class MultiLegPNL(PNL_Template):
    """
    Multi-leg Strategy PNL Calculator
    """
    def __init__(self, legs_data: list, initial_cash: int=1000000):
        """
        Args:
            legs_data (list): List of dicts containing leg info.
                              Format:
                              [
                                  {'df': df_strategy_A, 'trade_val': None, 'name': 'Strategy A'},
                                  {'df': df_hedge_B,    'trade_val': 200,  'name': 'Hedge B'},
                              ]
            initial_cash (float): Initial capital
        """
        self.initial_cash = initial_cash
        self.legs_config = legs_data
        
        # 預先處理並驗證數據
        sanitized_legs = self.legs_data_sanitized
        all_indexes = [d['df'].index for d in sanitized_legs]
        
        if not all_indexes:
            raise ValueError("沒有提供有效的數據腳位 (No legs provided)")

        combined_index = reduce(lambda x, y: x.union(y), all_indexes).sort_values()

        self.df = pd.DataFrame(index=combined_index)
        self.processed_legs = []
        
        for i, leg in enumerate(sanitized_legs):
            df_leg = leg['df'].reindex(combined_index)
            df_leg['price'] = df_leg['price'].ffill().bfill()
            df_leg['buysell'] = df_leg['buysell'].fillna(0)
            df_leg['sz'] = df_leg['sz'].fillna(0)
            
            self.processed_legs.append({
                'df': df_leg,
                'trade_val': leg.get('trade_val', None),
                'name': leg.get('name', f'Leg_{i+1}')
            })

        # 初始化繼承所需的變數
        self.daily_returns = pd.Series(dtype=float)
        self.equity_curve = pd.Series(dtype=float)
        self._calculation_done = False
        
        # Metrics initialization
        self.annual_ret = 0.0
        self.annual_vol = 0.0
        self.sharpe = 0.0
        self.max_dd = 0.0
        self.calmar = 0.0
        self.trade_count = 0
        self.total_return_pct = 0.0
        self.daily_win_rate = 0.0

    @property
    def legs_data_sanitized(self):
        """簡單的驗證與轉換輸入格式"""
        sanitized = []
        for item in self.legs_config:
            df = item['df'].copy()
            if not isinstance(df.index, pd.DatetimeIndex):
                df.index = pd.to_datetime(df.index)
            sanitized.append({
                'df': df,
                'trade_val': item.get('trade_val'),
                'name': item.get('name')
            })
        return sanitized

    def _calculate_single_leg_pnl(self, df, trade_value_per_sz):
        """計算單一腳位的 Position, CashFlow, MarketValue"""
        if trade_value_per_sz is not None:
            trade_value = df['buysell'] * df['sz'] * trade_value_per_sz   
            actual_trade_size = (trade_value / df['price']).replace([np.inf, -np.inf], 0).fillna(0)
            position = actual_trade_size.cumsum()
            cash_flow = -trade_value
            market_value = position * df['price']
        else:
            position = (df['buysell'] * df['sz']).cumsum()
            cash_flow = -df['buysell'] * df['sz'] * df['price']
            market_value = position * df['price']

        return position, cash_flow, market_value

    def _calculate_equity_curve(self) -> pd.Series:
        """核心計算邏輯：遍歷所有腳位並加總"""
        total_cash_flow = pd.Series(0.0, index=self.df.index)
        total_market_value = pd.Series(0.0, index=self.df.index)
        
        for leg in self.processed_legs:
            df = leg['df']
            trade_val = leg['trade_val']
            name = leg['name']
            
            pos, cf, mv = self._calculate_single_leg_pnl(df, trade_val)
            
            # 儲存個別腳位的詳細數據到 self.df
            self.df[f'{name}_pos'] = pos
            self.df[f'{name}_mv'] = mv
            
            total_cash_flow += cf.fillna(0)
            total_market_value += mv.fillna(0)

        self.df['cash_flow'] = total_cash_flow
        self.df['cash'] = self.initial_cash + self.df['cash_flow'].cumsum()
        self.df['market_value'] = total_market_value
        self.df['equity'] = self.df['cash'] + self.df['market_value']
        self.equity_curve = self.df['equity']

        self.equity_curve = self.equity_curve.fillna(self.initial_cash)
        minute_return_series = self.equity_curve.pct_change()
        minute_return_series.iloc[0] = 0
        minute_return_series = minute_return_series.fillna(0)

        return minute_return_series

    def _calculate_metrics(self):
        """計算指標，並加總所有腳位的交易次數"""
        if self.daily_returns.empty:
            return

        self.annual_ret = emp.annual_return(self.daily_returns)
        self.annual_vol = emp.annual_volatility(self.daily_returns)
        self.sharpe = emp.sharpe_ratio(self.daily_returns)
        self.max_dd = emp.max_drawdown(self.daily_returns)
        self.calmar = emp.calmar_ratio(self.daily_returns) if self.max_dd != 0 else np.nan
        self.total_return_pct = (1 + self.daily_returns).prod() - 1
        self.daily_win_rate = (self.daily_returns > 0).mean()

        total_trades = 0
        for leg in self.processed_legs:
            total_trades += (leg['df']['buysell'] != 0).sum()
        self.trade_count = total_trades

    def show_metrics(self):
        super().show_metrics()

        if not self._calculation_done:
            return

        print("--- Individual Leg Breakdown ---")
        for leg in self.processed_legs:
            count = (leg['df']['buysell'] != 0).sum()
            print(f"Leg [{leg['name']}] Trades: {int(count)}")
        print("--------------------------------\n")