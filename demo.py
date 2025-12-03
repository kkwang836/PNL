import pandas as pd
import numpy as np
# 直接從您的套件引入
from pnl_service import PNL_Template, MultiLegPNL

# 1. 建立假數據
dates = pd.date_range(start="2023-01-01", periods=100, freq="D")
df = pd.DataFrame(index=dates)
df['price'] = np.random.normal(100, 2, 100).cumsum()
df['buysell'] = np.random.choice([-1, 0, 1], 100)
df['sz'] = 1

# 2. 單一策略回測
print("=== Single Strategy ===")
pnl = PNL_Template(df, initial_cash=100_000)
# pnl.run() 會執行計算、顯示報表並畫圖
pnl.run()

# 3. 多腳位策略回測
print("\n=== Multi-Leg Strategy ===")
df2 = df.copy()
df2['price'] = df['price'] * 0.9 # 另一個相關的資產

legs = [
    {'df': df, 'name': 'Strategy_A', 'trade_val': None},
    {'df': df2, 'name': 'Hedge_B', 'trade_val': None}
]

multi_pnl = MultiLegPNL(legs, initial_cash=100_000)
multi_pnl.run()

# 4. 如果您只想存圖而不顯示 (適合伺服器跑批次)
# multi_pnl.plot(show=False, filename="strategy_result.png")