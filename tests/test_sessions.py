"""Tests for sessions.py — filter_session, filter_equities_session_utc, helpers."""
import pandas as pd
import pytest
from datetime import time
from photondata.sessions import (
    filter_session, filter_equities_session_utc,
    resolve_db_symbol, root_from_db_symbol, _to_et_time,
    is_us_equity_trading_day,
)


def _rth_1m_utc(n: int = 10) -> pd.DataFrame:
    """UTC tz-naive 1m bars starting at 14:30 UTC (= 9:30 ET) with DatetimeIndex."""
    idx = pd.date_range("2024-01-08 14:30:00", periods=n, freq="1min")
    return pd.DataFrame({"open": 1.0, "close": 1.0, "volume": 100.0}, index=idx)


def _rth_1m_time_col(n: int = 10) -> pd.DataFrame:
    """Same data but 'time' as a plain column instead of index."""
    idx = pd.date_range("2024-01-08 14:30:00", periods=n, freq="1min")
    df = pd.DataFrame({"time": idx, "open": 1.0, "close": 1.0, "volume": 100.0})
    return df.reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# filter_session
# ─────────────────────────────────────────────────────────────────────────────

class TestFilterSession:
    def test_full_returns_all(self):
        df = _rth_1m_utc(20)
        result = filter_session(df, "ES", session="full")
        assert len(result) == 20

    def test_rth_keeps_session_bars(self):
        df = _rth_1m_utc(10)
        result = filter_session(df, "ES", session="rth")
        assert len(result) == 10  # all bars are within RTH (9:30–16:00)

    def test_eth_excludes_session_bars(self):
        df = _rth_1m_utc(10)
        result = filter_session(df, "ES", session="eth")
        assert len(result) == 0  # all bars are RTH → none pass ETH filter

    def test_invalid_session_raises(self):
        df = _rth_1m_utc()
        with pytest.raises(ValueError, match="Unknown session"):
            filter_session(df, "ES", session="bogus")

    def test_unknown_ticker_returns_all(self):
        """Ticker with no session definition → all bars returned (with a warning)."""
        df = _rth_1m_utc(5)
        result = filter_session(df, "UNKNOWNTICKER", session="rth")
        assert len(result) == 5

    def test_time_column_variant(self):
        """filter_session should also work when df has 'time' column (not DatetimeIndex)."""
        df = _rth_1m_time_col(10)
        # _to_et_time is called internally; "time" column path
        result = filter_session(df, "ES", session="rth")
        assert len(result) == 10

    def test_time_column_no_index_no_col_raises(self):
        """DataFrame with no DatetimeIndex and no 'time' column → ValueError."""
        df = pd.DataFrame({"open": [1.0], "close": [1.0]})
        with pytest.raises(ValueError, match="DatetimeIndex or 'time' column"):
            filter_session(df, "ES", session="rth")


# ─────────────────────────────────────────────────────────────────────────────
# filter_equities_session_utc
# ─────────────────────────────────────────────────────────────────────────────

class TestFilterEquitiesSessionUtc:
    def test_full_returns_all(self):
        df = _rth_1m_utc(10)
        assert len(filter_equities_session_utc(df, session="full")) == 10

    def test_empty_returns_empty(self):
        df = pd.DataFrame(columns=["open", "close"])
        result = filter_equities_session_utc(df.set_index(pd.DatetimeIndex([])), session="rth")
        assert result.empty

    def test_rth_keeps_only_rth_bars(self):
        # Mix: 5 RTH bars + 5 pre-market bars
        rth = pd.date_range("2024-01-08 14:30:00", periods=5, freq="1min")   # 9:30 ET
        pre = pd.date_range("2024-01-08 12:00:00", periods=5, freq="1min")   # 7:00 ET
        idx = rth.append(pre).sort_values()
        df = pd.DataFrame({"open": 1.0, "close": 1.0, "volume": 100.0}, index=idx)
        result = filter_equities_session_utc(df, session="rth")
        assert len(result) == 5
        # All kept bars are at 14:30+ UTC (9:30+ ET)
        assert (result.index >= pd.Timestamp("2024-01-08 14:30:00")).all()

    def test_eth_excludes_rth_bars(self):
        rth = pd.date_range("2024-01-08 14:30:00", periods=5, freq="1min")
        pre = pd.date_range("2024-01-08 12:00:00", periods=5, freq="1min")
        idx = rth.append(pre).sort_values()
        df = pd.DataFrame({"open": 1.0, "close": 1.0, "volume": 100.0}, index=idx)
        result = filter_equities_session_utc(df, session="eth")
        assert len(result) == 5
        assert (result.index < pd.Timestamp("2024-01-08 14:30:00")).all()

    def test_invalid_session_raises(self):
        df = _rth_1m_utc()
        with pytest.raises(ValueError, match="Unknown session"):
            filter_equities_session_utc(df, session="overnight")

    def test_time_column_variant(self):
        """filter_equities_session_utc with 'time' column instead of DatetimeIndex."""
        df = _rth_1m_time_col(5)
        result = filter_equities_session_utc(df, session="rth")
        assert len(result) == 5

    def test_no_index_no_time_column_raises(self):
        df = pd.DataFrame({"open": [1.0], "close": [1.0]})
        with pytest.raises(ValueError, match="DatetimeIndex"):
            filter_equities_session_utc(df, session="rth")

    def test_multiindex_path(self):
        """MultiIndex (time, symbol) is supported."""
        idx = pd.date_range("2024-01-08 14:30:00", periods=5, freq="1min")
        df = pd.DataFrame({"open": 1.0, "close": 1.0}, index=idx)
        df["symbol"] = "AAPL"
        df = df.reset_index().rename(columns={"index": "time"})
        df = df.set_index(["time", "symbol"])
        result = filter_equities_session_utc(df, session="rth")
        assert len(result) == 5

    def test_tz_aware_index_handled(self):
        """tz-aware DatetimeIndex (UTC) → should correctly filter."""
        idx = pd.date_range("2024-01-08 14:30:00", periods=5, freq="1min", tz="UTC")
        df = pd.DataFrame({"open": 1.0, "close": 1.0}, index=idx)
        result = filter_equities_session_utc(df, session="rth")
        assert len(result) == 5


# ─────────────────────────────────────────────────────────────────────────────
# Misc symbol helpers
# ─────────────────────────────────────────────────────────────────────────────

class TestSymbolHelpers:
    def test_resolve_db_symbol_known(self):
        assert resolve_db_symbol("ES") == "ES.n.0"

    def test_resolve_db_symbol_unknown_formats_generically(self):
        assert resolve_db_symbol("UNKNOWN") == "UNKNOWN.n.0"

    def test_root_from_db_symbol_known(self):
        assert root_from_db_symbol("ES.n.0") == "ES"

    def test_root_from_db_symbol_unknown_splits_dot(self):
        assert root_from_db_symbol("XY.n.0") == "XY"


class TestUsEquityTradingDay:
    @pytest.mark.parametrize(
        ("date", "expected"),
        [
            ("2003-09-10", True),  # historical boundary used by flexdata
            ("2024-03-29", False),  # Good Friday: federal-open, XNYS-closed
            ("2024-10-14", True),   # Columbus Day: federal-closed, XNYS-open
            ("2024-11-11", True),   # Veterans Day: federal-closed, XNYS-open
            ("2024-11-12", True),   # ordinary weekday
            ("2024-11-09", False),  # weekend
            ("2049-01-04", True),   # future boundary within the supported span
        ],
    )
    def test_uses_xnys_sessions(self, date, expected):
        assert is_us_equity_trading_day(pd.Timestamp(date)) is expected

    def test_sessions_are_cached(self):
        import photondata.sessions as sessions

        sessions._XNYS_SESSIONS = None
        first = sessions._get_xnys_sessions()
        assert sessions._get_xnys_sessions() is first
