import json
import os
from datetime import datetime
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier, XGBRegressor

from download_prices import OUTPUT_DIR, TICKERS, update_prices


def _is_stale(file_path: str) -> bool:
    """Returns True if the CSV file is missing or was not modified today."""
    if not os.path.exists(file_path):
        return True
    file_date = datetime.fromtimestamp(os.path.getmtime(file_path)).date()
    return file_date < datetime.now().date()


def _compute_rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(window=window).mean()
    loss = (-delta.clip(upper=0)).rolling(window=window).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _build_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    data["Date"] = pd.to_datetime(data["Date"])
    data = data.sort_values("Date").reset_index(drop=True)

    close = data["Close"].astype(float)
    volume = data["Volume"].astype(float)

    data["return_1d"] = close.pct_change()
    data["return_5d"] = close.pct_change(5)
    data["ma_5"] = close.rolling(5).mean()
    data["ma_20"] = close.rolling(20).mean()
    data["price_to_ma5"] = close / data["ma_5"] - 1
    data["price_to_ma20"] = close / data["ma_20"] - 1
    data["volatility_10"] = data["return_1d"].rolling(10).std()
    data["rsi_14"] = _compute_rsi(close, 14)
    data["volume_change"] = volume.pct_change().replace([np.inf, -np.inf], np.nan)

    return data


def predict_stock(ticker: str, horizon_days: int = 7, auto_update: bool = True) -> dict:
    """Predicts stock direction and approximate price after `horizon_days`."""
    ticker = ticker.upper().strip()
    if ticker not in TICKERS:
        raise ValueError(f"Unsupported ticker '{ticker}'. Available: {', '.join(TICKERS)}")

    file_name = f"{ticker}_prices.csv"
    file_path = os.path.join(OUTPUT_DIR, file_name)

    if auto_update and _is_stale(file_path):
        update_prices(ticker=ticker)

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Price file not found: {file_path}")

    raw_df = pd.read_csv(file_path)
    df = _build_features(raw_df)

    feature_cols = [
        "return_1d",
        "return_5d",
        "price_to_ma5",
        "price_to_ma20",
        "volatility_10",
        "rsi_14",
        "volume_change",
    ]

    # Targets for horizon_days ahead
    df["future_close"] = df["Close"].shift(-horizon_days)
    df["target_return"] = (df["future_close"] / df["Close"]) - 1
    df["target_dir"] = (df["target_return"] > 0).astype(int)

    # Latest row for actual prediction (has features, no future_close yet)
    latest_rows = df.dropna(subset=feature_cols)
    latest = latest_rows.iloc[-1]
    X_latest = latest_rows[feature_cols].iloc[[-1]].astype(float)
    train_df = df.dropna(subset=feature_cols + ["target_return", "target_dir"]).copy()
    X = train_df[feature_cols]
    y_dir = train_df["target_dir"]
    y_ret = train_df["target_return"]

    # Chronological split (80% train / 20% test) to avoid data leakage
    split_idx = int(len(train_df) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_dir_train, y_dir_test = y_dir.iloc[:split_idx], y_dir.iloc[split_idx:]
    y_ret_train = y_ret.iloc[:split_idx]

    clf = XGBClassifier(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.05,
        random_state=42,
        eval_metric="logloss",
    )
    clf.fit(X_train, y_dir_train)
    dir_preds = clf.predict(X_test)
    direction_accuracy = round(float(accuracy_score(y_dir_test, dir_preds)) * 100, 1)

    reg = XGBRegressor(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.05,
        random_state=42,
    )
    reg.fit(X_train, y_ret_train)

    # Predict on the latest available trading day
    clf.fit(X, y_dir)
    reg.fit(X, y_ret)

    pred_return = float(reg.predict(X_latest)[0])
    last_close = round(float(latest["Close"]), 2)
    predicted_price = round(last_close * (1 + pred_return), 2)
    predicted_change_pct = round(pred_return * 100, 2)

    # Align predicted_direction with predicted_change_pct so report never contradicts itself
    pred_dir = "UP" if predicted_change_pct >= 0 else "DOWN"
    prob_up = float(clf.predict_proba(X_latest)[0][1])
    confidence = round((prob_up if pred_dir == "UP" else 1 - prob_up) * 100, 1)

    return {
        "source_file": file_name,
        "ticker": ticker,
        "as_of_date": latest["Date"].strftime("%Y-%m-%d"),
        "last_close": last_close,
        "horizon_days": horizon_days,
        "predicted_direction": pred_dir,
        "predicted_price": predicted_price,
        "predicted_change_pct": predicted_change_pct,
        "confidence_pct": confidence,
        "direction_accuracy_pct": direction_accuracy,
        "model": "XGBoost",
    }


if __name__ == "__main__":
    result = predict_stock("TSLA", horizon_days=7)
    print(json.dumps(result, indent=2))