import numpy as np
import pandas as pd

def create_monthly_returns(price_data):
    monthly_prices = price_data.resample("M").last()
    monthly_returns = np.log(monthly_prices).diff().dropna()
    monthly_returns.columns = ["SPY", "XLI", "Tech", "VIX"]
    return monthly_returns

def create_lagged_features(monthly_returns):
    X = monthly_returns.drop(columns="Tech").shift(1)
    y = monthly_returns["Tech"]

    data = pd.concat([X, y], axis=1).dropna()
    X = data.drop(columns="Tech")
    y = data["Tech"]

    return X, y
