import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
import empyrical as emp
import unicodedata
import logging

# 設定 Logger
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class PNL_Template:
    def __init__(self, df, initial_cash=1000000, trade_value_per_sz=None):
        self.initial_cash = initial_cash
        self.df = df.copy()
        
        # 確保 index 為 datetime
        if not isinstance(self.df.index, pd.DatetimeIndex):
            self.df.index = pd.to_datetime(self.df.index)
            
        self.trade_value_per_sz = trade_value_per_sz
        self.daily_returns = pd.Series(dtype=float)
        self.equity_curve = pd.Series(dtype=float)
        
        # Metrics
        self.annual_ret = 0.0
        self.annual_vol = 0.0
        self.sharpe = 0.0
        self.max_dd = 0.0
        self.calmar = 0.0
        self.trade_count = 0
        self.total_return_pct = 0.0
        self.daily_win_rate = 0.0
        self._calculation_done = False

    def _calculate_equity_curve(self) -> pd.Series:
        df = self.df
        
        if self.trade_value_per_sz is not None:
            trade_value = df['buysell'] * df['sz'] * self.trade_value_per_sz
            actual_trade_size = (trade_value / df['price']).replace([np.inf, -np.inf], 0).fillna(0)
            df['position'] = actual_trade_size.cumsum()
            df['cash_flow'] = -trade_value
            df['cash'] = self.initial_cash + df['cash_flow'].cumsum()
            df['market_value'] = df['position'] * df['price']
            df['equity'] = df['cash'] + df['market_value']
        else:
            df['position'] = (df['buysell'] * df['sz']).cumsum()
            df['cash_flow'] = -df['buysell'] * df['sz'] * df['price']
            df['cash'] = self.initial_cash + df['cash_flow'].cumsum()
            df['market_value'] = df['position'] * df['price']
            df['equity'] = df['cash'] + df['market_value']

        self.equity_curve = df['equity']
        minute_return_series = self.equity_curve.pct_change()
        minute_return_series.iloc[0] = 0

        return minute_return_series

    def _calculate_base_data(self) -> bool:
        minute_return_series = self._calculate_equity_curve()
        daily_returns = (1 + minute_return_series).resample('1D').prod() - 1
        daily_returns = daily_returns.replace([np.inf, -np.inf], np.nan).dropna()
        self.daily_returns = daily_returns

        if self.daily_returns.empty:
            logger.warning("⚠️ 計算後無有效的每日報酬數據 (No valid daily returns)。")
            return False

        return True

    def _calculate_metrics(self):
        if self.daily_returns.empty:
            return

        self.annual_ret = emp.annual_return(self.daily_returns)
        self.annual_vol = emp.annual_volatility(self.daily_returns)
        self.sharpe = emp.sharpe_ratio(self.daily_returns)
        self.max_dd = emp.max_drawdown(self.daily_returns)
        self.calmar = emp.calmar_ratio(self.daily_returns) if self.max_dd != 0 else np.nan
        self.total_return_pct = (1 + self.daily_returns).prod() - 1
        self.daily_win_rate = (self.daily_returns > 0).mean()
        self.trade_count = (self.df['buysell'] != 0).sum()

    def _calculation(self):
        if not self._calculate_base_data():
            return
        self._calculate_metrics()
        self._calculation_done = True

    @staticmethod
    def drawdown_underwater(returns: pd.Series) -> pd.Series:
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.cummax()
        drawdown = (cumulative / running_max) - 1.0
        return drawdown

    def plot(self, show=True, filename=None):
        """
        繪製權益曲線與回撤圖
        Args:
            show (bool): 是否顯示圖表
            filename (str): 若有路徑，則存檔圖片
        """
        if not self._calculation_done or self.daily_returns.empty:
            logger.warning("⚠️ 無數據可供繪圖，請先執行 .run()")
            return

        # 使用 Context Manager 避免影響全域設定
        with sns.axes_style("whitegrid"):
            plt.rcParams['axes.unicode_minus'] = False
            
            # 先繪製 Heatmap (作為獨立圖表顯示)
            self._plot_monthly_heatmap()

            cumulative_returns = (1 + self.daily_returns).cumprod() - 1
            drawdown = self.drawdown_underwater(self.daily_returns)

            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True, gridspec_kw={'height_ratios': [3, 1]})
            
            # Equity Curve
            ax1.plot(cumulative_returns.index, cumulative_returns, label='Strategy Equity', color='#1f77b4', linewidth=1.5)
            ax1.fill_between(cumulative_returns.index, 0, cumulative_returns, where=(cumulative_returns >= 0), color='green', alpha=0.1)
            ax1.fill_between(cumulative_returns.index, 0, cumulative_returns, where=(cumulative_returns < 0), color='red', alpha=0.1)
            ax1.set_title('Cumulative Returns Strategy', fontsize=14, fontweight='bold')
            ax1.set_ylabel('Return (%)', fontsize=12)
            ax1.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
            ax1.legend(loc='upper left')
            ax1.grid(True, linestyle='--', alpha=0.6)

            # Drawdown
            ax2.fill_between(drawdown.index, drawdown, 0, color='#d62728', alpha=0.4, label='Drawdown')
            ax2.plot(drawdown.index, drawdown, color='#d62728', linewidth=1)
            ax2.set_title('Drawdown', fontsize=12, fontweight='bold')
            ax2.set_ylabel('Drawdown (%)', fontsize=10)
            ax2.set_xlabel('Date', fontsize=10)
            ax2.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
            ax2.grid(True, linestyle='--', alpha=0.6)

            plt.tight_layout()
            
            if filename:
                fig.savefig(filename)
                logger.info(f"圖表已儲存至: {filename}")
            
            if show:
                plt.show()
                
            return fig

    def _plot_monthly_heatmap(self):
        """內部方法：繪製月度熱力圖"""
        monthly_ret = self.daily_returns.resample('ME').apply(lambda x: (1 + x).prod() - 1)
        monthly_ret_df = pd.DataFrame(monthly_ret)
        monthly_ret_df.columns = ['Returns']
        monthly_ret_df['Year'] = monthly_ret_df.index.year
        monthly_ret_df['Month'] = monthly_ret_df.index.month
        pivot_table = monthly_ret_df.pivot(index='Year', columns='Month', values='Returns') 
        
        plt.figure(figsize=(10, len(pivot_table)*0.5 + 1.5))
        sns.heatmap(pivot_table, annot=True, fmt=".2%", center=0, cmap="RdYlGn", cbar=False)
        plt.title('Monthly Returns Heatmap', fontsize=14, fontweight='bold')
        plt.ylabel('Year')
        plt.xlabel('Month')
        plt.tight_layout()
        plt.show() # Heatmap 通常獨立顯示

    @staticmethod
    def _get_display_width(s):
        """計算字串顯示寬度 (包含中文字處理)"""
        width = 0
        for char in s:
            if unicodedata.east_asian_width(char) in ('F', 'W', 'A'):
                width += 2
            else:
                width += 1
        return width

    def show_metrics(self):
        if not self._calculation_done:
            logger.warning("⚠️ 請先運行 .run() 方法進行計算。")
            return

        metrics = [
            ("Total Return (總報酬)", f"{self.total_return_pct:+.5%}"),
            ("Annual Return (年化報酬)", f"{self.annual_ret:+.5%}"),
            ("Annual Volatility (年化波動)", f"{self.annual_vol:.5%}"),
            ("Sharpe Ratio (夏普值)", f"{self.sharpe:.4f}"),
            ("Max Drawdown (最大回撤)", f"{self.max_dd:.2%}"),
            ("Calmar Ratio (卡瑪值)", f"{self.calmar:.4f}"),
            ("Daily Win Rate (日勝率)", f"{self.daily_win_rate:.2%}"),
            ("Total Trades (總交易次數)", f"{int(self.trade_count):,}")
        ]

        VALUE_START_POS = 40
        TOTAL_WIDTH = 55

        print("\n" + "=" * TOTAL_WIDTH)
        print(f"{'Strategy Performance Report':^{TOTAL_WIDTH}}")
        print("=" * TOTAL_WIDTH)

        padding_header = VALUE_START_POS - self._get_display_width("Metric")
        print(f"Metric{' ' * padding_header}Value")
        print("-" * TOTAL_WIDTH)

        for name, value in metrics:
            w_name = self._get_display_width(name)
            padding = VALUE_START_POS - w_name
            if padding < 1: padding = 1
            print(f"{name}{' ' * padding}{value}")

        print("=" * TOTAL_WIDTH + "\n")

    def run(self):
        logger.info("🔄 正在計算回測數據...")
        self._calculation()
        if not self._calculation_done:
            logger.error("❌ 計算失敗。")
            return
        logger.info("✅ 計算完成！")
        self.show_metrics()
        self.plot()

    def get_daily_returns(self) -> pd.Series:
        if not self._calculation_done:
            self._calculation()
        return self.daily_returns