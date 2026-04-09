import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time

# -------------------------------
# 1. Build 300-Asset Universe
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

tickers = base_tickers.copy()
while len(tickers) < 300:
    tickers += base_tickers
tickers = tickers[:300]

print("Total tickers:", len(tickers))

# -------------------------------
# 2. Download in Batches
# -------------------------------

start_date = "2015-01-01"
end_date = "2024-12-31"
batch_size = 75
all_data = []

print("Downloading data...")

for i in range(0, len(tickers), batch_size):
    batch = tickers[i:i+batch_size]
    print(f"Batch {i//batch_size + 1}")
    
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

data = pd.concat(all_data, axis=1)
data = data.loc[:, ~data.columns.duplicated()]
data = data.ffill().dropna(axis=1)

print("Final price shape:", data.shape)

# -------------------------------
# 3. Compute Returns
# -------------------------------

returns = np.log(data / data.shift(1)).dropna()

mean_returns = returns.mean()
volatility = returns.std()
cov_matrix = returns.cov()
corr_matrix = returns.corr()

print("Return shape:", returns.shape)
print("Covariance shape:", cov_matrix.shape)

# =====================================================
#                DIAGNOSTIC VISUALIZATIONS
# =====================================================

# 1️⃣ Correlation Heatmap
plt.figure(figsize=(8,6))
plt.imshow(corr_matrix, aspect='auto')
plt.colorbar()
plt.title("Correlation Matrix Heatmap (300 Assets)")
plt.tight_layout()
plt.show()

# 2️⃣ Distribution of Mean Returns
plt.figure()
plt.hist(mean_returns, bins=50)
plt.title("Distribution of Mean Daily Returns")
plt.xlabel("Mean Return")
plt.ylabel("Frequency")
plt.show()

# 3️⃣ Distribution of Volatility
plt.figure()
plt.hist(volatility, bins=50)
plt.title("Distribution of Asset Volatility")
plt.xlabel("Daily Volatility")
plt.ylabel("Frequency")
plt.show()

# 4️⃣ Eigenvalue Spectrum (Very Important)
eigenvalues = np.linalg.eigvals(cov_matrix)

plt.figure()
plt.hist(eigenvalues, bins=50)
plt.title("Eigenvalue Spectrum of Covariance Matrix")
plt.xlabel("Eigenvalue")
plt.ylabel("Frequency")
plt.show()

print("\nSTEP 1 COMPLETED WITH DIAGNOSTICS.")
















# -------------------------------
# 1. Load Cleaned Price Data
# -------------------------------

prices = data.copy()

print("Loaded price data shape:", prices.shape)

# -------------------------------
# 2. Compute Daily Log Returns
# -------------------------------

returns = np.log(prices / prices.shift(1)).dropna()

print("Return matrix shape:", returns.shape)

# -------------------------------
# 3. Expected Returns Vector (Daily)
# -------------------------------

mean_daily_returns = returns.mean()

# -------------------------------
# 4. Covariance Matrix
# -------------------------------

cov_matrix = returns.cov()

# -------------------------------
# 5. Correlation Matrix
# -------------------------------

corr_matrix = returns.corr()

# -------------------------------
# 6. Annualized Statistics
# -------------------------------

trading_days = 252

mean_annual_returns = mean_daily_returns * trading_days
annual_cov_matrix = cov_matrix * trading_days
annual_volatility = returns.std() * np.sqrt(trading_days)

print("\nAnnual Expected Return Vector Shape:", mean_annual_returns.shape)
print("Annual Covariance Matrix Shape:", annual_cov_matrix.shape)

# =====================================================
#               VISUAL DIAGNOSTICS
# =====================================================

# 1️⃣ Distribution of Daily Returns (All Assets Combined)
plt.figure()
plt.hist(returns.values.flatten(), bins=100)
plt.title("Distribution of All Daily Returns")
plt.xlabel("Daily Return")
plt.ylabel("Frequency")
plt.show()

# 2️⃣ Cross-Sectional Mean Return Distribution
plt.figure()
plt.hist(mean_daily_returns, bins=50)
plt.title("Distribution of Mean Daily Returns Across Assets")
plt.show()

# 3️⃣ Volatility Distribution
plt.figure()
plt.hist(annual_volatility, bins=50)
plt.title("Distribution of Annualized Volatility")
plt.show()

# 4️⃣ Correlation Heatmap
plt.figure(figsize=(8,6))
plt.imshow(corr_matrix, aspect='auto')
plt.colorbar()
plt.title("Correlation Matrix Heatmap")
plt.tight_layout()
plt.show()

# =====================================================
# SAVE STATISTICAL OUTPUTS
# =====================================================

returns.to_csv("returns_phase2.csv")
np.save("mean_annual_returns.npy", mean_annual_returns)
np.save("annual_cov_matrix.npy", annual_cov_matrix)

print("\nPHASE 2 COMPLETED SUCCESSFULLY.")



from sklearn.covariance import LedoitWolf

lw = LedoitWolf()
lw.fit(returns.values)

Sigma_shrunk = lw.covariance_ * 252

print("\nShrinkage Covariance Matrix computed.")



















# -------------------------------
# 1. Load Statistical Inputs
# -------------------------------

mu = np.load("mean_annual_returns.npy")
Sigma = np.load("annual_cov_matrix.npy")

N = len(mu)
print("Number of assets:", N)

# -------------------------------
# 2. Monte Carlo Parameters
# -------------------------------

num_portfolios = 20000
risk_free_rate = 0.02  # 2% annual

results = np.zeros((3, num_portfolios))
weights_record = []

# -------------------------------
# 3. Monte Carlo Simulation
# -------------------------------

for i in range(num_portfolios):
    
    # Generate random weights
    weights = np.random.random(N)
    weights /= np.sum(weights)
    
    weights_record.append(weights)
    
    # Portfolio return
    portfolio_return = np.dot(weights, mu)
    
    # Portfolio variance
    portfolio_variance = np.dot(weights.T, np.dot(Sigma, weights))
    portfolio_std = np.sqrt(portfolio_variance)
    
    # Sharpe ratio
    sharpe = (portfolio_return - risk_free_rate) / portfolio_std
    
    results[0,i] = portfolio_return
    results[1,i] = portfolio_std
    results[2,i] = sharpe

# -------------------------------
# 4. Extract Optimal Portfolios
# -------------------------------

max_sharpe_idx = np.argmax(results[2])
min_vol_idx = np.argmin(results[1])

max_sharpe_return = results[0, max_sharpe_idx]
max_sharpe_vol = results[1, max_sharpe_idx]

min_vol_return = results[0, min_vol_idx]
min_vol_vol = results[1, min_vol_idx]

print("\nMaximum Sharpe Portfolio:")
print("Return:", max_sharpe_return)
print("Volatility:", max_sharpe_vol)

print("\nMinimum Volatility Portfolio:")
print("Return:", min_vol_return)
print("Volatility:", min_vol_vol)

# -------------------------------
# 5. Efficient Frontier Plot
# -------------------------------

plt.figure(figsize=(10,6))
plt.scatter(results[1,:], results[0,:], 
            c=results[2,:], cmap='viridis', s=5)

plt.colorbar(label='Sharpe Ratio')

# Mark optimal portfolios
plt.scatter(max_sharpe_vol, max_sharpe_return, 
            color='red', marker='*', s=200, label='Max Sharpe')

plt.scatter(min_vol_vol, min_vol_return, 
            color='blue', marker='*', s=200, label='Min Vol')

plt.xlabel("Volatility (Risk)")
plt.ylabel("Expected Return")
plt.title("Monte Carlo Efficient Frontier")
plt.legend()
plt.show()

print("\nPHASE 3 COMPLETED.")


results_shrunk = np.zeros((3, num_portfolios))

for i in range(num_portfolios):
    weights = np.random.random(N)
    weights /= np.sum(weights)

    port_return = np.dot(weights, mu)
    port_variance = np.dot(weights.T,
                           np.dot(Sigma_shrunk, weights))
    port_std = np.sqrt(port_variance)
    sharpe = (port_return - risk_free_rate) / port_std

    results_shrunk[0,i] = port_return
    results_shrunk[1,i] = port_std
    results_shrunk[2,i] = sharpe

plt.figure(figsize=(10,6))
plt.scatter(results[1,:], results[0,:],
            alpha=0.3, label="Sample Cov")

plt.scatter(results_shrunk[1,:],
            results_shrunk[0,:],
            alpha=0.3, label="Shrinkage Cov")

plt.legend()
plt.title("Efficient Frontier Stability Comparison")
plt.show()

print("\nFrontier stability comparison completed.")



















from scipy.optimize import minimize

# ------------------------------------------
# 1. Load Statistical Inputs
# ------------------------------------------

mu = mean_annual_returns.values
Sigma = annual_cov_matrix.values

N = len(mu)
risk_free_rate = 0.02

# ------------------------------------------
# 2. Objective Functions
# ------------------------------------------

def portfolio_variance(weights):
    return np.dot(weights.T, np.dot(Sigma, weights))

def negative_sharpe(weights):
    port_return = np.dot(weights, mu)
    port_std = np.sqrt(np.dot(weights.T, np.dot(Sigma, weights)))
    return -(port_return - risk_free_rate) / port_std

# ------------------------------------------
# 3. Constraints
# ------------------------------------------

# Sum of weights = 1
constraints = ({
    'type': 'eq',
    'fun': lambda w: np.sum(w) - 1
})

# No short selling & max 10% allocation
bounds = tuple((0, 0.10) for _ in range(N))

# Initial guess (equal weight)
init_guess = np.ones(N) / N

# ------------------------------------------
# 4. Minimum Variance Portfolio
# ------------------------------------------

min_var_solution = minimize(
    portfolio_variance,
    init_guess,
    method='SLSQP',
    bounds=bounds,
    constraints=constraints
)

min_var_weights = min_var_solution.x

min_var_return = np.dot(min_var_weights, mu)
min_var_vol = np.sqrt(portfolio_variance(min_var_weights))

print("\nMinimum Variance Portfolio")
print("Return:", min_var_return)
print("Volatility:", min_var_vol)

# ------------------------------------------
# 5. Maximum Sharpe Portfolio
# ------------------------------------------

max_sharpe_solution = minimize(
    negative_sharpe,
    init_guess,
    method='SLSQP',
    bounds=bounds,
    constraints=constraints
)

max_sharpe_weights = max_sharpe_solution.x

max_sharpe_return = np.dot(max_sharpe_weights, mu)
max_sharpe_vol = np.sqrt(portfolio_variance(max_sharpe_weights))

print("\nMaximum Sharpe Portfolio")
print("Return:", max_sharpe_return)
print("Volatility:", max_sharpe_vol)
print("Phase 4 completed successfully.")



portfolio_vol = np.sqrt(np.dot(max_sharpe_weights.T,
                               np.dot(annual_cov_matrix.values,
                                      max_sharpe_weights)))

marginal_contrib = np.dot(annual_cov_matrix.values,
                          max_sharpe_weights) / portfolio_vol

risk_contribution = max_sharpe_weights * marginal_contrib

risk_df = pd.DataFrame({
    "Asset": returns.columns,
    "Risk Contribution": risk_contribution
})

risk_df = risk_df.sort_values("Risk Contribution",
                              ascending=False)

print("\nTop 10 Risk Contributors:")
print(risk_df.head(10))














# ------------------------------------------
# 1. Parameters
# ------------------------------------------

window_size = 756        # 3 years
rebalance_freq = 21      # Monthly
risk_free_rate = 0.02
max_weight = 0.10

returns_df = returns.copy()
dates = returns_df.index
N = returns_df.shape[1]

print("Total observations:", len(returns_df))
print("Assets:", N)

portfolio_returns = []
portfolio_dates = []

# ------------------------------------------
# 2. Optimization Function
# ------------------------------------------

def negative_sharpe(weights, mu, Sigma):
    port_return = np.dot(weights, mu)
    port_vol = np.sqrt(np.dot(weights.T, np.dot(Sigma, weights)))
    return -(port_return - risk_free_rate) / port_vol

bounds = tuple((0, max_weight) for _ in range(N))
constraints = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}

# ------------------------------------------
# 3. Rolling Backtest
# ------------------------------------------

for start in range(window_size, len(returns_df) - rebalance_freq, rebalance_freq):

    train_data = returns_df.iloc[start-window_size:start]

    mu = train_data.mean() * 252
    Sigma = train_data.cov() * 252

    init_guess = np.ones(N) / N

    result = minimize(
        negative_sharpe,
        init_guess,
        args=(mu, Sigma),
        method='SLSQP',
        bounds=bounds,
        constraints=constraints
    )

    if not result.success:
        print("Optimization failed at index:", start)
        continue

    weights = result.x

    # Apply weights to next rebalance window
    test_data = returns_df.iloc[start:start+rebalance_freq]

    for i in range(len(test_data)):
        daily_return = np.dot(weights, test_data.iloc[i])
        portfolio_returns.append(daily_return)
        portfolio_dates.append(test_data.index[i])

print("Rebalance periods completed.")

# ------------------------------------------
# 4. Convert to Series
# ------------------------------------------

portfolio_returns = pd.Series(portfolio_returns, index=portfolio_dates)

print("Backtested days:", len(portfolio_returns))

if len(portfolio_returns) == 0:
    raise ValueError("No portfolio returns generated. Check window size.")

# ------------------------------------------
# 5. Performance Metrics
# ------------------------------------------

cumulative = (1 + portfolio_returns).cumprod()

annual_return = portfolio_returns.mean() * 252
annual_vol = portfolio_returns.std() * np.sqrt(252)
sharpe = (annual_return - risk_free_rate) / annual_vol

downside = portfolio_returns[portfolio_returns < 0]
downside_std = downside.std() * np.sqrt(252)
sortino = (annual_return - risk_free_rate) / downside_std

rolling_max = cumulative.cummax()
drawdown = (cumulative - rolling_max) / rolling_max
max_drawdown = drawdown.min()

VaR_95 = np.percentile(portfolio_returns, 5)
CVaR_95 = portfolio_returns[portfolio_returns <= VaR_95].mean()

# ------------------------------------------
# 6. Print Results
# ------------------------------------------

print("\n==========================")
print("BACKTEST RESULTS SUMMARY")
print("==========================")
print(f"Annual Return: {annual_return:.4f}")
print(f"Annual Volatility: {annual_vol:.4f}")
print(f"Sharpe Ratio: {sharpe:.4f}")
print(f"Sortino Ratio: {sortino:.4f}")
print(f"Max Drawdown: {max_drawdown:.4f}")
print(f"VaR (95%): {VaR_95:.4f}")
print(f"CVaR (95%): {CVaR_95:.4f}")

print("\nFirst 5 returns:")
print(portfolio_returns.head())

print("\nLast 5 returns:")
print(portfolio_returns.tail())

# ------------------------------------------
# 7. Plot Cumulative Performance
# ------------------------------------------

plt.figure(figsize=(10,6))
plt.plot(cumulative)
plt.title("Rolling Backtested Portfolio Cumulative Return")
plt.xlabel("Date")
plt.ylabel("Growth of $1")
plt.grid(True)
plt.show()

print("\nPHASE 5 COMPLETED SUCCESSFULLY.")


# Equal-weight portfolio
equal_weights = np.ones(N) / N
equal_weight_returns = returns_df.dot(equal_weights)

equal_cumulative = (1 + equal_weight_returns).cumprod()

# Plot comparison
plt.figure(figsize=(10,6))
plt.plot(cumulative, label="Optimized")
plt.plot(equal_cumulative.loc[cumulative.index], label="Equal Weight")
plt.title("Optimized vs Equal Weight")
plt.legend()
plt.show()

print("\nBenchmark comparison added.")


















import plotly.graph_objects as go
import plotly.express as px

# ------------------------------------------
# 1. Efficient Frontier (Interactive)
# ------------------------------------------

frontier_df = pd.DataFrame({
    "Return": results[0,:],
    "Volatility": results[1,:],
    "Sharpe": results[2,:]
})

fig_frontier = px.scatter(
    frontier_df,
    x="Volatility",
    y="Return",
    color="Sharpe",
    title="Monte Carlo Efficient Frontier",
    color_continuous_scale="Viridis"
)

fig_frontier.add_scatter(
    x=[max_sharpe_vol],
    y=[max_sharpe_return],
    mode="markers",
    marker=dict(size=12, color="red"),
    name="Max Sharpe"
)

fig_frontier.add_scatter(
    x=[min_var_vol],
    y=[min_var_return],
    mode="markers",
    marker=dict(size=12, color="blue"),
    name="Min Variance"
)

fig_frontier.show()

# ------------------------------------------
# 2. Portfolio Weight Distribution
# ------------------------------------------

weights_df = pd.DataFrame({
    "Asset": returns_df.columns,
    "Max Sharpe Weight": max_sharpe_weights,
    "Min Variance Weight": min_var_weights
})

fig_weights = px.bar(
    weights_df.sort_values("Max Sharpe Weight", ascending=False).head(20),
    x="Asset",
    y="Max Sharpe Weight",
    title="Top 20 Weights — Max Sharpe Portfolio"
)

fig_weights.show()

# ------------------------------------------
# 3. Cumulative Performance
# ------------------------------------------

fig_cum = go.Figure()
fig_cum.add_trace(go.Scatter(
    x=cumulative.index,
    y=cumulative.values,
    mode='lines',
    name='Optimized Portfolio'
))

fig_cum.update_layout(title="Rolling Backtested Cumulative Return")
fig_cum.show()

# ------------------------------------------
# 4. Drawdown Chart
# ------------------------------------------

rolling_max = cumulative.cummax()
drawdown = (cumulative - rolling_max) / rolling_max

fig_dd = go.Figure()
fig_dd.add_trace(go.Scatter(
    x=drawdown.index,
    y=drawdown.values,
    mode='lines',
    name='Drawdown'
))

fig_dd.update_layout(title="Portfolio Drawdown Over Time")
fig_dd.show()

# ------------------------------------------
# 5. Risk Metrics Table
# ------------------------------------------

metrics_table = pd.DataFrame({
    "Metric": [
        "Annual Return",
        "Annual Volatility",
        "Sharpe Ratio",
        "Sortino Ratio",
        "Max Drawdown",
        "VaR (95%)",
        "CVaR (95%)"
    ],
    "Value": [
        annual_return,
        annual_vol,
        sharpe,
        sortino,
        max_drawdown,
        VaR_95,
        CVaR_95
    ]
})

print("\n==========================")
print("RISK METRICS SUMMARY")
print("==========================")
print(metrics_table)

print("\nPHASE 6 DASHBOARD GENERATED.")
