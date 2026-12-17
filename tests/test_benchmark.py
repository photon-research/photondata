import pandas as pd
from photondata.benchmark import run_benchmark
from photondata.storage import ParquetStore


def _bars(symbol: str, n: int = 40) -> pd.DataFrame:
    t = pd.bdate_range("2024-01-01", periods=n)
    return pd.DataFrame({
        "time": t,
        "symbol": symbol,
        "open": 100.0,
        "high": 101.0,
        "low": 99.0,
        "close": 100.0,
        "volume": 1000.0,
    })


def test_run_benchmark_read_only(tmp_path):
    store = ParquetStore(tmp_path)
    for sym in ["AAPL", "MSFT"]:
        df = _bars(sym)
        store.write_symbol("polygon", sym, df, "1d", True)
        store.write_symbol("polygon", sym, df, "1d", False)
    out = run_benchmark(
        path=str(tmp_path),
        source="polygon",
        symbols=["AAPL", "MSFT"],
        start="2024-01-01",
        end="2024-12-31",
        timeframe="1d",
        top=2,
        window=20,
        skip_download=True,
        show_progress=False,
    )
    assert {"step", "seconds", "details"}.issubset(out.columns)
    assert "get_stacked" in out["step"].tolist()
    assert "sql_count" in out["step"].tolist()
