"""Example: build enhanced daily candles from local flexdata store."""
from datetime import time
import photondata as fd


def main():
    symbols = ["AAPL", "MSFT"]
    start = "2020-01-01"
    fd.download(symbols, timeframe="5m", start=start, extended_hours=True)
    df_default = fd.enhanced_daily(symbols, start=start)
    print("default mode shape:", df_default.shape)
    print(df_default.head(3))
    df_asof = fd.enhanced_daily(symbols, start=start, mode="asof")
    print("asof mode shape:", df_asof.shape)
    custom = fd.enhanced_daily("AAPL", start=start, timepoints={"lunch": time(12, 30)})
    print("custom columns:", [c for c in custom.columns if c in {"lunch"}])


if __name__ == "__main__":
    main()
