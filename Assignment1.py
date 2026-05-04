
# Commodity Price Predictor

import pandas as pd
import numpy as np
import yfinance as yf
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt

# 1. Load Data

def load_data(ticker="GLD", start="2015-01-01", end="2024-01-01"):
    data = yf.download(ticker, start=start, end=end)
    return data[['Close']]

# 2. Feature Engineering

def create_features(df):
    df = df.copy()

    # Lag features (previous days)
    df['lag1'] = df['Close'].shift(1)
    df['lag2'] = df['Close'].shift(2)
    df['lag3'] = df['Close'].shift(3)

    # Moving averages
    df['ma7'] = df['Close'].rolling(window=7).mean()
    df['ma14'] = df['Close'].rolling(window=14).mean()

    # Target (next day price)
    df['target'] = df['Close'].shift(-1)

    df.dropna(inplace=True)
    return df

# 3. Train Model

def train_model(df):
    X = df[['lag1', 'lag2', 'lag3', 'ma7', 'ma14']]
    y = df['target']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, shuffle=False, test_size=0.2
    )

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    print(f"RMSE: {rmse:.2f}")

    return model, X_test, y_test, predictions

# 4. Plot Results

def plot_results(y_test, predictions):
    plt.figure(figsize=(10, 5))
    plt.plot(y_test.values, label="Actual")
    plt.plot(predictions, label="Predicted")
    plt.legend()
    plt.title("Commodity Price Prediction")
    plt.show()

# 5. Predict Next Value

def predict_next(model, df):
    latest = df.iloc[-1][['lag1', 'lag2', 'lag3', 'ma7', 'ma14']]
    prediction = model.predict([latest])[0]
    print(f"Next Day Predicted Price: {prediction:.2f}")

# MAIN

if __name__ == "__main__":
    data = load_data()
    df = create_features(data)
    model, X_test, y_test, predictions = train_model(df)
    plot_results(y_test, predictions)
    predict_next(model, df)