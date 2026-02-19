# XLK Monthly Return Prediction with Walk-Forward Validation

This project builds and evaluates a neural network model to predict **next-month returns of XLK (Technology Select Sector SPDR ETF)** using lagged sector and volatility signals.

The focus of this project is not just prediction accuracy — but **proper time-series validation, leakage prevention, and realistic backtesting**.

---

## Objective

Predict next month's return of XLK using:

- SPY (S&P 500 ETF)
- XLI (Industrial Sector ETF)
- VIX (CBOE Volatility Index)

All features are **lagged by one month** to ensure no data leakage.

---

## Methodology

### 1. Data Collection
- Daily prices downloaded via `yfinance`
- Converted to monthly prices using month-end resampling
- Monthly log returns computed

### 2. Feature Engineering
- Target: XLK monthly return
- Features: SPY, XLI, VIX monthly returns
- Features shifted by 1 month:
  
  Predict XLKₜ using signals from month t−1

This ensures realistic forecasting.

### 3. Model
- Feedforward neural network
- Architecture:
  - Dense(64, ReLU)
  - Dense(32, ReLU)
  - Dense(1)
- Optimizer: Adam
- Loss: Mean Squared Error

### 4. Validation (Key Contribution)

Instead of a single train/test split, this project uses:

**Expanding Window Walk-Forward Validation**

For each month:
- Train on all historical data up to month t−1
- Predict month t
- Move forward
- Repeat

This simulates real-world deployment.

---

## Walk-Forward Results (Out-of-Sample)

| Metric | Result |
|--------|--------|
| MAE | ~3.7% |
| RMSE | ~5.0% |
| R² | ~13% |
| Directional Accuracy | ~74% |

Directional accuracy was validated against a shuffled-target test to confirm absence of data leakage.

---

## Strategy Backtest

Simple strategy:
- Long XLK if predicted return > 0
- Otherwise hold cash

Performance compared against buy-and-hold.

---

## Why This Project Is Important

Many financial ML projects suffer from:

- Data leakage
- Improper alignment of features
- Unrealistic validation splits
- Overstated R² results

This project explicitly addresses those issues by:

- Shifting features before model training
- Verifying alignment
- Running shuffle tests to detect leakage
- Using walk-forward evaluation