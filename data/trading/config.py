# data/trading/config.py

GROUPS = {
    "Tech": ["AAPL", "MSFT", "AMZN", "GOOGL", "META"],
    "Finance": ["BAC", "WFC", "C", "USB", "TFC"],
    "Energy": ["XOM", "CVX", "COP", "EOG", "MPC"],
    "Healthcare": ["JNJ", "ABBV", "MRK", "ABT", "MDT"],
}

GROUP_ORDER = list(GROUPS.keys())

# Flat ticker list used by download/preprocess
TICKERS = [t for g in GROUP_ORDER for t in GROUPS[g]]

# Time + feature constants
NY_TZ = "America/New_York"
SESSION_MIN_PER_DAY = 390  # 09:30..15:59 (regular session minutes)
SESSION_START_HHMM = (9, 30)  # local NY time
PRICE_SCALE = 100.0  # close_scaled = close / 100

# 23 close-only features: current + lagged closes
# last 10 mins (1..10), last 10 hours in trading minutes (60..600), last 2 days (390, 780)
LAGS = [0] + list(range(1, 11)) + [60 * i for i in range(1, 11)] + [390, 780]
MAX_LAG = max(LAGS)  # 780

# Data directory
TRAIN_NPZ = "data/trading/processed_data/train.npz"
EVAL_NPZ = "data/trading/processed_data/eval.npz"
