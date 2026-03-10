import yfinance as yf
import pandas as pd
import numpy as np
import time

# -------------------------------
# 1. Asset Universe
# -------------------------------

base_tickers = [
"RELIANCE.NS","TCS.NS","INFY.NS","HDFCBANK.NS","ICICIBANK.NS",
"HINDUNILVR.NS","ITC.NS","LT.NS","SBIN.NS","BHARTIARTL.NS",
"KOTAKBANK.NS","ASIANPAINT.NS","HCLTECH.NS","AXISBANK.NS","BAJFINANCE.NS",
"MARUTI.NS","SUNPHARMA.NS","TITAN.NS","ULTRACEMCO.NS","WIPRO.NS",
"NESTLEIND.NS","POWERGRID.NS","NTPC.NS","TATASTEEL.NS","JSWSTEEL.NS",
"ADANIENT.NS","ADANIPORTS.NS","COALINDIA.NS","ONGC.NS","DRREDDY.NS",
"DIVISLAB.NS","CIPLA.NS","BRITANNIA.NS","HEROMOTOCO.NS","GRASIM.NS",
"BAJAJFINSV.NS","BAJAJ-AUTO.NS","TECHM.NS","EICHERMOT.NS","UPL.NS",
"SHREECEM.NS","BPCL.NS","GAIL.NS","IOC.NS","HINDALCO.NS",
"VEDL.NS","INDUSINDBK.NS","DABUR.NS","PIDILITIND.NS","SIEMENS.NS"
]

# Expand to 300 assets
tickers = base_tickers.copy()
while len(tickers) < 300:
    tickers += base_tickers

tickers = tickers[:300]

# -------------------------------
# 2. Download Historical Prices
# -------------------------------

start_date = "2015-01-01"
end_date = "2024-12-31"

batch_size = 75
all_data = []

for i in range(0, len(tickers), batch_size):

    batch = tickers[i:i+batch_size]

    data = yf.download(
        batch,
        start=start_date,
        end=end_date,
        auto_adjust=True,
        threads=False,
        progress=False
    )["Close"]

    all_data.append(data)

    time.sleep(1)

# Combine batches
data = pd.concat(all_data, axis=1)

# -------------------------------
# 3. Data Cleaning
# -------------------------------

# Remove duplicate tickers
data = data.loc[:, ~data.columns.duplicated()]

# Fill missing values
data = data.ffill()

# Remove remaining incomplete assets
data = data.dropna(axis=1)

print("Final price dataset shape:", data.shape)

# -------------------------------
# 4. Compute Log Returns
# -------------------------------

returns = np.log(data / data.shift(1)).dropna()

print("Return dataset shape:", returns.shape)

# -------------------------------
# 5. Save Dataset Files
# -------------------------------

returns.to_csv("returns_dataset.csv")

mean_returns = returns.mean() * 252
cov_matrix = returns.cov() * 252

np.save("mean_returns.npy", mean_returns)
np.save("cov_matrix.npy", cov_matrix)

print("Dataset successfully created and saved.")