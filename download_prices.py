import os
import yfinance as yf

TICKERS = ["AAPL", "AMZN", "ERIC", "GOOG", "TSLA"]
OUTPUT_DIR = os.path.join("data", "prices")


def update_prices(ticker=None, period="2y"):
    """Deletes the old CSV file and saves fresh prices from yfinance."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    target_tickers = [ticker] if ticker else TICKERS

    for t in target_tickers:
        print(f"Updating {t}...", flush=True)
        df = yf.download(t, period=period, interval="1d", progress=False)

        if df.empty:
            print(f"[WARNING] No new data returned for {t}. Keeping existing file.")
            continue

        # Flatten MultiIndex columns if yfinance returns them
        if hasattr(df.columns, "levels"):
            df.columns = [col[0] for col in df.columns]

        file_path = os.path.join(OUTPUT_DIR, f"{t}_prices.csv")

        # Explicitly delete the old file before saving the new one
        if os.path.exists(file_path):
            os.remove(file_path)

        df.to_csv(file_path, mode="w")
        print(f"Replaced old data -> Saved {len(df)} rows to {file_path}")


if __name__ == "__main__":
    update_prices()