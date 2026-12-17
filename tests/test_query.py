"""Tests for query.py and FlexData.universe() / sql() — uses synthetic parquet data."""
import numpy as np
import pandas as pd
import pytest
from photondata.storage import ParquetStore
from photondata.core import FlexData
from photondata import query as Q


def _make_bars(symbol, n=200, start="2019-01-01", base_price=100, base_volume=10_000):
    """Synthetic bars with deterministic ranking behavior."""
    dates = pd.bdate_range(start, periods=n, freq="B")
    rng = np.random.default_rng(hash(symbol) % 2**32)
    close = base_price + rng.standard_normal(n).cumsum() * 0.5
    close = np.maximum(close, 1.0)
    return pd.DataFrame({
        "time": dates, "symbol": symbol,
        "open": close, "high": close * 1.01, "low": close * 0.99,
        "close": close,
        "volume": (base_volume + rng.standard_normal(n) * 1000).clip(100).astype(float),
    })


@pytest.fixture
def populated_store(tmp_path):
    """Store with 10 symbols having different price*volume profiles."""
    store = ParquetStore(tmp_path)
    symbols = [f"SYM{i:02d}" for i in range(10)]
    for i, sym in enumerate(symbols):
        df = _make_bars(sym, n=200, base_price=10 * (i + 1), base_volume=1000 * (10 - i))
        store.write_symbol("polygon", sym, df, "1d", False)
        store.write_symbol("polygon", sym, df, "1d", True)
    return store, tmp_path, symbols


@pytest.fixture
def db_populated(populated_store):
    store, path, symbols = populated_store
    return FlexData(str(path)), symbols


class TestRawSQL:
    def test_sql_count(self, populated_store):
        store, path, symbols = populated_store
        glob = store.glob_path("polygon", "1d", False)
        result = Q.sql(glob, "SELECT symbol, count(*) as cnt FROM data GROUP BY symbol ORDER BY symbol")
        assert len(result) == 10
        assert (result["cnt"] == 200).all()

    def test_sql_filter(self, populated_store):
        store, path, _ = populated_store
        glob = store.glob_path("polygon", "1d", False)
        result = Q.sql(glob, "SELECT * FROM data WHERE symbol = 'SYM00' LIMIT 5")
        assert len(result) == 5
        assert (result["symbol"] == "SYM00").all()

    def test_sql_raises_if_no_files(self, tmp_path):
        glob = str(tmp_path / "polygon" / "bars" / "1d" / "raw" / "*.parquet")
        with pytest.raises(FileNotFoundError, match="No parquet files"):
            Q.sql(glob, "SELECT 1")

    def test_fetch_symbols_data_empty_input(self, populated_store):
        store, path, _ = populated_store
        glob = store.glob_path("polygon", "1d", False)
        out = Q.fetch_symbols_data(glob, [])
        assert out.empty


class TestRanking:
    def test_top_n(self, populated_store):
        store, path, _ = populated_store
        glob = store.glob_path("polygon", "1d", False)
        df = Q.universe_top_n(glob, n=3, window=20, method="mean", min_price=0.0)
        assert not df.empty
        per_date = df.groupby("time")["symbol"].nunique()
        assert (per_date <= 3).all()

    def test_top_n_allowed_symbols_filters_before_ranking(self, populated_store):
        store, path, _ = populated_store
        glob = store.glob_path("polygon", "1d", False)
        df = Q.universe_top_n(
            glob,
            n=3,
            window=20,
            method="mean",
            min_price=0.0,
            allowed_symbols=["SYM00", "SYM01"],
        )
        assert set(df["symbol"].unique()) == {"SYM00", "SYM01"}
        assert df.groupby("time").size().max() <= 2

    def test_public_universe_helpers_return_ohlcv_columns_when_ranked_empty(self, populated_store, tmp_path):
        store, _, _ = populated_store
        glob = store.glob_path("polygon", "1d", False)
        expected_cols = ["time", "symbol", "open", "high", "low", "close", "volume"]

        top_n = Q.universe_top_n(glob, n=3, allowed_symbols=[])
        quantile = Q.universe_quantile(glob, 0.0, 0.5, allowed_symbols=[])
        rank_range = Q.universe_rank_range(glob, 1, 3, allowed_symbols=[])
        no_files = Q.universe_top_n(str(tmp_path / "missing" / "*.parquet"), n=3)

        assert top_n.empty
        assert quantile.empty
        assert rank_range.empty
        assert no_files.empty
        assert top_n.columns.tolist() == expected_cols
        assert quantile.columns.tolist() == expected_cols
        assert rank_range.columns.tolist() == expected_cols
        assert no_files.columns.tolist() == expected_cols

    def test_ranked_pairs_min_history_sessions_filters_until_enough_bars(self, populated_store):
        store, _, _ = populated_store
        glob = store.glob_path("polygon", "1d", False)
        out = Q.ranked_pairs(
            glob,
            top=3,
            window=5,
            method="mean",
            min_price=0.0,
            min_periods=1,
            min_history_sessions=20,
        )
        assert pd.to_datetime(out["time"]).min() >= pd.Timestamp("2019-01-28")

    def test_ranked_pairs_min_valid_bars_pct_requires_window_coverage(self, tmp_path):
        store = ParquetStore(tmp_path)
        dates = pd.bdate_range("2024-01-01", periods=10)
        df = pd.DataFrame({
            "time": dates,
            "symbol": "A",
            "open": 10.0,
            "high": 10.0,
            "low": 10.0,
            "close": [10, 10, 10, 10, 10, 0.5, 10, 10, 10, 10],
            "volume": 1000.0,
        })
        store.write_symbol("polygon", "A", df, "1d", False)
        out = Q.ranked_pairs(
            store.glob_path("polygon", "1d", False),
            top=1,
            window=5,
            method="mean",
            min_price=1.0,
            min_periods=1,
            min_valid_bars_pct=1.0,
        )
        assert pd.Timestamp("2024-01-09") not in set(pd.to_datetime(out["time"]))

    def test_ranked_pairs_min_valid_bars_pct_treats_null_volume_as_invalid(self, tmp_path):
        store = ParquetStore(tmp_path)
        dates = pd.bdate_range("2024-01-01", periods=8)
        df = pd.DataFrame({
            "time": dates,
            "symbol": "A",
            "open": 10.0,
            "high": 10.0,
            "low": 10.0,
            "close": 10.0,
            "volume": [1000.0, 1000.0, None, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0],
        })
        store.write_symbol("polygon", "A", df, "1d", False)
        out = Q.ranked_pairs(
            store.glob_path("polygon", "1d", False),
            top=1,
            window=3,
            method="mean",
            min_price=1.0,
            min_periods=1,
            min_valid_bars_pct=1.0,
        )
        assert pd.Timestamp("2024-01-04") not in set(pd.to_datetime(out["time"]))

    def test_ranked_pairs_exclude_otc_filters_otc_rows(self, tmp_path):
        store = ParquetStore(tmp_path)
        dates = pd.bdate_range("2024-01-01", periods=6)
        base = pd.DataFrame({
            "time": dates,
            "open": 10.0,
            "high": 10.0,
            "low": 10.0,
            "close": 10.0,
            "volume": 1000.0,
        })
        store.write_symbol("polygon", "A", base.assign(symbol="A", otc=False), "1d", False)
        store.write_symbol("polygon", "B", base.assign(symbol="B", volume=5000.0, otc=True), "1d", False)
        out = Q.ranked_pairs(
            store.glob_path("polygon", "1d", False),
            top=2,
            window=3,
            method="mean",
            min_price=1.0,
            min_periods=1,
            exclude_otc=True,
        )
        assert set(out["symbol"].unique()) == {"A"}

    def test_ranked_pairs_exclude_otc_without_otc_column_preserves_membership(self, tmp_path):
        store = ParquetStore(str(tmp_path))
        dates = pd.bdate_range("2024-01-01", periods=6)
        a = pd.DataFrame({
            "time": dates,
            "symbol": "A",
            "open": 10.0,
            "high": 10.0,
            "low": 10.0,
            "close": [10.0, 10.0, 0.5, 10.0, 10.0, 10.0],
            "volume": [1000, 1000, 1000, 1, 1, 1],
        })
        b = pd.DataFrame({
            "time": dates,
            "symbol": "B",
            "open": 10.0,
            "high": 10.0,
            "low": 10.0,
            "close": 10.0,
            "volume": [100, 100, 100, 100, 100, 100],
        })
        store.write_symbol("polygon", "A", a, "1d", False)
        store.write_symbol("polygon", "B", b, "1d", False)
        glob = store.glob_path("polygon", "1d", False)

        without_otc_filter = Q.ranked_pairs(
            glob,
            top=1,
            window=3,
            method="mean",
            by="volume",
            min_price=1.0,
            min_periods=1,
            exclude_otc=False,
        )
        with_otc_filter = Q.ranked_pairs(
            glob,
            top=1,
            window=3,
            method="mean",
            by="volume",
            min_price=1.0,
            min_periods=1,
            exclude_otc=True,
        )

        pd.testing.assert_frame_equal(
            with_otc_filter.reset_index(drop=True),
            without_otc_filter.reset_index(drop=True),
            check_dtype=False,
        )

    def test_ranked_diagnostics_exclude_otc_without_otc_column_reports_requested_not_applied(self, tmp_path):
        store = ParquetStore(str(tmp_path))
        dates = pd.bdate_range("2024-01-01", periods=6)
        a = pd.DataFrame({
            "time": dates,
            "symbol": "A",
            "open": 10.0,
            "high": 10.0,
            "low": 10.0,
            "close": [10.0, 10.0, 0.5, 10.0, 10.0, 10.0],
            "volume": [1000, 1000, 1000, 1, 1, 1],
        })
        b = pd.DataFrame({
            "time": dates,
            "symbol": "B",
            "open": 10.0,
            "high": 10.0,
            "low": 10.0,
            "close": 10.0,
            "volume": [100, 100, 100, 100, 100, 100],
        })
        store.write_symbol("polygon", "A", a, "1d", False)
        store.write_symbol("polygon", "B", b, "1d", False)

        diag = Q.ranked_diagnostics(
            store.glob_path("polygon", "1d", False),
            top=1,
            window=3,
            method="mean",
            by="volume",
            min_price=1.0,
            min_periods=1,
            exclude_otc=True,
        )

        assert set(diag["otc_filter_requested"]) == {True}
        assert set(diag["otc_filter_applied"]) == {False}

    def test_ranked_pairs_large_allowed_symbols_uses_same_semantics(self, populated_store):
        store, _, _ = populated_store
        glob = store.glob_path("polygon", "1d", False)
        allowed = [f"SYM{i:02d}" for i in range(10)] + [f"NOPE{i:04d}" for i in range(5000)]
        out = Q.ranked_pairs(
            glob,
            top=5,
            window=20,
            method="mean",
            min_price=0.0,
            allowed_symbols=allowed,
        )
        assert not out.empty
        assert set(out["symbol"].unique()).issubset({f"SYM{i:02d}" for i in range(10)})

    def test_ranked_diagnostics_uses_same_selector_semantics_as_ranked_pairs_min_price(self, tmp_path):
        store = ParquetStore(str(tmp_path))
        dates = pd.bdate_range("2024-01-01", periods=6)
        a = pd.DataFrame({
            "time": dates,
            "symbol": "A",
            "open": 10.0,
            "high": 10.0,
            "low": 10.0,
            "close": [10.0, 10.0, 0.5, 10.0, 10.0, 10.0],
            "volume": [1000, 1000, 1000, 1, 1, 1],
        })
        b = pd.DataFrame({
            "time": dates,
            "symbol": "B",
            "open": 10.0,
            "high": 10.0,
            "low": 10.0,
            "close": 10.0,
            "volume": [100, 100, 100, 100, 100, 100],
        })
        store.write_symbol("polygon", "A", a, "1d", False)
        store.write_symbol("polygon", "B", b, "1d", False)
        glob = store.glob_path("polygon", "1d", False)

        pairs = Q.ranked_pairs(
            glob,
            top=1,
            window=3,
            method="mean",
            by="volume",
            min_price=1.0,
            min_periods=1,
        )
        ranked = Q._ranked(
            glob,
            3,
            "mean",
            1.0,
            None,
            None,
            by="volume",
            min_periods=1,
            include_diagnostics_columns=True,
        )

        selected_from_ranked = ranked.loc[ranked["rank"] <= 1, ["time", "symbol"]].reset_index(drop=True)
        pd.testing.assert_frame_equal(
            pairs.reset_index(drop=True),
            selected_from_ranked,
            check_dtype=False,
        )

    def test_ranked_diagnostics_counts_rank_input_before_allowed_symbols_in_legacy_mode(self, tmp_path):
        store = ParquetStore(str(tmp_path))
        dates = pd.bdate_range("2024-01-01", periods=3)
        base = pd.DataFrame({
            "time": dates,
            "open": 10.0,
            "high": 10.0,
            "low": 10.0,
            "close": 10.0,
            "volume": 1000.0,
        })
        store.write_symbol("polygon", "A", base.assign(symbol="A"), "1d", False)
        store.write_symbol("polygon", "B", base.assign(symbol="B"), "1d", False)

        ranked = Q._ranked(
            store.glob_path("polygon", "1d", False),
            2,
            "mean",
            1.0,
            None,
            None,
            by="volume",
            min_periods=1,
            allowed_symbols=["A"],
            include_diagnostics_columns=True,
        )

        assert set(ranked["symbol"]) == {"A"}
        assert set(ranked["rank_input_symbols"]) == {2}
        assert set(ranked["metadata_allowed_symbols"]) == {1}

    def test_ranked_diagnostics_reports_zero_ranked_dates(self, tmp_path):
        store = ParquetStore(str(tmp_path))
        dates = pd.bdate_range("2024-01-01", periods=4)
        df = pd.DataFrame({
            "time": dates,
            "symbol": "A",
            "open": 10.0,
            "high": 10.0,
            "low": 10.0,
            "close": 10.0,
            "volume": [100, 100, 100, 100],
        })
        store.write_symbol("polygon", "A", df, "1d", False)
        glob = store.glob_path("polygon", "1d", False)

        diag = Q.ranked_diagnostics(
            glob,
            top=1,
            window=3,
            method="mean",
            by="volume",
            min_price=1.0,
            min_periods=1,
            min_history_sessions=10,
        )

        assert len(diag) == 4
        assert diag["ranked_symbols"].tolist() == [0, 0, 0, 0]
        assert diag["selected_symbols"].tolist() == [0, 0, 0, 0]
        assert diag["eligible_symbols"].tolist() == [1, 1, 1, 1]

    def test_ranked_diagnostics_preserves_dates_for_empty_allowed_symbols(self, tmp_path):
        store = ParquetStore(str(tmp_path))
        dates = pd.bdate_range("2024-01-01", periods=3)
        df = pd.DataFrame({
            "time": dates,
            "symbol": "A",
            "open": 10.0,
            "high": 10.0,
            "low": 10.0,
            "close": 10.0,
            "volume": [100, 100, 100],
        })
        store.write_symbol("polygon", "A", df, "1d", False)
        glob = store.glob_path("polygon", "1d", False)

        diag = Q.ranked_diagnostics(
            glob,
            top=1,
            window=2,
            method="mean",
            by="volume",
            min_price=1.0,
            min_periods=1,
            allowed_symbols=[],
        )

        assert len(diag) == 3
        assert diag["rank_input_symbols"].tolist() == [1, 1, 1]
        assert diag["metadata_allowed_symbols"].tolist() == [0, 0, 0]
        assert diag["eligible_symbols"].tolist() == [0, 0, 0]
        assert diag["ranked_symbols"].tolist() == [0, 0, 0]
        assert diag["selected_symbols"].tolist() == [0, 0, 0]

    def test_top_symbols_by_volume_large_allowed_symbols_uses_same_semantics(self, populated_store):
        store, _, _ = populated_store
        glob = store.glob_path("polygon", "1d", False)
        allowed = ["SYM00", "SYM01"] + [f"NOPE{i:04d}" for i in range(5000)]
        out = Q.top_symbols_by_volume(glob, top=5, window=20, allowed_symbols=allowed)
        assert set(out["symbol"].unique()).issubset({"SYM00", "SYM01"})

    def test_top_symbols_by_volume_min_history_sessions_filters_short_history(self, tmp_path):
        store = ParquetStore(tmp_path)
        long_dates = pd.bdate_range("2024-01-01", periods=30)
        short_dates = pd.bdate_range("2024-02-05", periods=5)
        store.write_symbol("polygon", "A", pd.DataFrame({
            "time": long_dates,
            "symbol": "A",
            "open": 10.0,
            "high": 10.0,
            "low": 10.0,
            "close": 10.0,
            "volume": 1_000.0,
        }), "1d", False)
        store.write_symbol("polygon", "B", pd.DataFrame({
            "time": short_dates,
            "symbol": "B",
            "open": 10.0,
            "high": 10.0,
            "low": 10.0,
            "close": 10.0,
            "volume": 100_000.0,
        }), "1d", False)
        out = Q.top_symbols_by_volume(
            store.glob_path("polygon", "1d", False),
            top=2,
            window=3,
            as_of=str(short_dates[-1].date()),
            min_history_sessions=20,
        )
        assert out["symbol"].tolist() == ["A"]

    def test_top_symbols_by_volume_exclude_otc_does_not_require_full_window(self, tmp_path):
        store = ParquetStore(str(tmp_path))
        dates = pd.bdate_range("2024-01-01", periods=3)
        df = pd.DataFrame({
            "time": dates,
            "symbol": "A",
            "open": 10.0,
            "high": 10.0,
            "low": 10.0,
            "close": 10.0,
            "volume": [None, None, 1000],
            "otc": [False, False, False],
        })
        store.write_symbol("polygon", "A", df, "1d", False)
        glob = store.glob_path("polygon", "1d", False)

        out = Q.top_symbols_by_volume(glob, top=1, window=3, exclude_otc=True)

        assert out["symbol"].tolist() == ["A"]

    def test_top_symbols_by_volume_min_valid_bars_pct_controls_window_coverage(self, tmp_path):
        store = ParquetStore(str(tmp_path))
        dates = pd.bdate_range("2024-01-01", periods=3)
        df = pd.DataFrame({
            "time": dates,
            "symbol": "A",
            "open": 10.0,
            "high": 10.0,
            "low": 10.0,
            "close": 10.0,
            "volume": [None, None, 1000],
        })
        store.write_symbol("polygon", "A", df, "1d", False)
        glob = store.glob_path("polygon", "1d", False)

        out = Q.top_symbols_by_volume(glob, top=1, window=3, min_valid_bars_pct=1.0)

        assert out.empty

    def test_top_symbols_by_volume_min_valid_bars_pct_uses_stored_row_window(self, tmp_path):
        store = ParquetStore(str(tmp_path))
        dates = pd.bdate_range("2024-01-01", periods=4)
        df = pd.DataFrame({
            "time": dates,
            "symbol": "A",
            "open": 10.0,
            "high": 10.0,
            "low": 10.0,
            "close": 10.0,
            "volume": [1000, None, 1000, 1000],
        })
        store.write_symbol("polygon", "A", df, "1d", False)
        glob = store.glob_path("polygon", "1d", False)

        out = Q.top_symbols_by_volume(
            glob,
            top=1,
            window=3,
            as_of=str(dates[-1].date()),
            min_valid_bars_pct=1.0,
        )

        assert out.empty

    def test_top_symbols_by_volume_requires_valid_anchor_row(self, tmp_path):
        store = ParquetStore(str(tmp_path))
        dates = pd.bdate_range("2024-01-01", periods=3)
        df = pd.DataFrame({
            "time": dates,
            "symbol": "A",
            "open": 10.0,
            "high": 10.0,
            "low": 10.0,
            "close": 10.0,
            "volume": [1000, 1000, None],
        })
        store.write_symbol("polygon", "A", df, "1d", False)
        glob = store.glob_path("polygon", "1d", False)

        out = Q.top_symbols_by_volume(
            glob,
            top=1,
            window=3,
            as_of=str(dates[-1].date()),
        )

        assert out.empty

    def test_quantile(self, populated_store):
        store, path, _ = populated_store
        glob = store.glob_path("polygon", "1d", False)
        df = Q.universe_quantile(glob, 0.0, 0.3, window=20, method="mean", min_price=0.0)
        assert not df.empty

    def test_rank_range(self, populated_store):
        store, path, _ = populated_store
        glob = store.glob_path("polygon", "1d", False)
        df = Q.universe_rank_range(glob, 3, 7, window=20, method="mean", min_price=0.0)
        assert not df.empty

    def test_top_n_ewm(self, populated_store):
        store, path, _ = populated_store
        glob = store.glob_path("polygon", "1d", False)
        df = Q.universe_top_n(glob, n=3, window=20, method="ewm", min_price=0.0, ewm_alpha=0.2)
        assert not df.empty

    def test_top_symbols_by_volume_matches_pandas(self, populated_store):
        store, _, symbols = populated_store
        as_of = pd.Timestamp("2019-10-07")
        window = 20
        expected_rows = []
        for sym in symbols:
            s = store.read_symbol("polygon", sym, "1d", False)
            s["symbol"] = sym
            expected_rows.append(s.reset_index()[["time", "symbol", "volume"]])
        all_df = pd.concat(expected_rows, ignore_index=True).sort_values(["symbol", "time"])
        all_df["rolling_volume"] = all_df.groupby("symbol")["volume"].transform(
            lambda x: x.rolling(window=window, min_periods=window).mean()
        )
        expected = all_df.loc[all_df["time"] == as_of].dropna(subset=["rolling_volume"])
        expected_syms = (
            expected.sort_values(["rolling_volume", "symbol"], ascending=[False, True])
            .head(3)["symbol"]
            .tolist()
        )
        glob = store.glob_path("polygon", "1d", False)
        out = Q.top_symbols_by_volume(glob, top=3, window=window, as_of=str(as_of.date()))
        assert out["symbol"].tolist() == expected_syms

    def test_top_symbols_by_volume_asof_non_trading_day(self, populated_store):
        store, _, symbols = populated_store
        as_of = pd.Timestamp("2019-10-06")  # Sunday
        window = 20
        rows = []
        for sym in symbols:
            s = store.read_symbol("polygon", sym, "1d", False)
            s["symbol"] = sym
            rows.append(s.reset_index()[["time", "symbol", "volume"]])
        all_df = pd.concat(rows, ignore_index=True).sort_values(["symbol", "time"])
        all_df["rolling_volume"] = all_df.groupby("symbol")["volume"].transform(
            lambda x: x.rolling(window=window, min_periods=window).mean()
        )
        anchor = all_df.loc[all_df["time"] <= as_of, "time"].max()
        expected = all_df.loc[all_df["time"] == anchor].dropna(subset=["rolling_volume"])
        expected_syms = (
            expected.sort_values(["rolling_volume", "symbol"], ascending=[False, True])
            .head(3)["symbol"]
            .tolist()
        )
        glob = store.glob_path("polygon", "1d", False)
        out = Q.top_symbols_by_volume(glob, top=3, window=window, as_of=str(as_of.date()))
        assert out["symbol"].tolist() == expected_syms


class TestFlexDataUniverse:
    def test_universe_top(self, db_populated):
        db, symbols = db_populated
        df = db.universe(top=3, window=20, method="mean", min_price=0.0, source="polygon")
        assert isinstance(df.index, pd.MultiIndex)
        assert df.index.names == ["time", "symbol"]
        per_date = df.groupby(level="time").size()
        assert (per_date <= 3).all()

    def test_universe_with_include(self, db_populated):
        db, symbols = db_populated
        df = db.universe(top=2, window=20, method="mean", min_price=0.0,
                         include=["SYM09"], source="polygon")
        all_syms = df.index.get_level_values("symbol").unique()
        assert "SYM09" in all_syms
        sym09_dates = df.xs("SYM09", level="symbol").index.unique()
        assert len(sym09_dates) == 200

    def test_universe_validates_args(self, db_populated):
        db, _ = db_populated
        with pytest.raises(ValueError, match="Exactly one"):
            db.universe(source="polygon")
        with pytest.raises(ValueError, match="Exactly one"):
            db.universe(top=5, quantile=(0.0, 0.5), source="polygon")

    def test_universe_no_files_returns_empty(self, tmp_path):
        db = FlexData(str(tmp_path))
        out = db.universe(top=3, source="polygon")
        assert isinstance(out, pd.DataFrame)
        assert out.empty

    def test_universe_validates_by(self, db_populated):
        db, _ = db_populated
        with pytest.raises(ValueError, match="by must be"):
            db.universe(top=3, by="market_cap", source="polygon")

    def test_universe_by_volume(self, db_populated):
        db, _ = db_populated
        df = db.universe(top=3, by="volume", window=20, method="mean", min_price=0.0, source="polygon")
        assert not df.empty

    def test_universe_ewm(self, db_populated):
        db, _ = db_populated
        df = db.universe(top=3, method="ewm", window=20, ewm_alpha=0.15, source="polygon")
        assert not df.empty

    def test_sql_method(self, db_populated):
        db, _ = db_populated
        result = db.sql("SELECT count(*) AS n FROM data", source="polygon")
        assert result["n"].iloc[0] == 2000  # 10 symbols × 200 bars

    def test_sql_method_with_bars_placeholder(self, db_populated):
        db, _ = db_populated
        result = db.sql("SELECT count(*) AS n FROM read_parquet($bars)", source="polygon")
        assert result["n"].iloc[0] == 2000

    def test_sql_intraday_guard_raises_without_meta_marker(self, tmp_path):
        db = FlexData(str(tmp_path), show_progress=False)
        # Seed intraday parquet but do NOT write intraday schema marker.
        df = pd.DataFrame({
            "time": [pd.Timestamp("2024-01-02 14:30:00"), pd.Timestamp("2024-01-02 15:30:00")],
            "symbol": ["AAPL", "AAPL"],
            "open": [1.0, 1.0], "high": [1.0, 1.0], "low": [1.0, 1.0], "close": [1.0, 1.0],
            "volume": [1.0, 1.0],
        })
        db._store.write_symbol("polygon", "AAPL", df, "1h", adjusted=False)
        with pytest.raises(ValueError, match="Legacy intraday format detected"):
            db.sql("SELECT count(*) AS n FROM data", timeframe="1h", adjusted=False, source="polygon")

    def test_sql_intraday_guard_allows_with_allow_legacy_intraday(self, tmp_path):
        db = FlexData(str(tmp_path), show_progress=False, allow_legacy_intraday=True)
        df = pd.DataFrame({
            "time": [pd.Timestamp("2024-01-02 14:30:00"), pd.Timestamp("2024-01-02 15:30:00")],
            "symbol": ["AAPL", "AAPL"],
            "open": [1.0, 1.0], "high": [1.0, 1.0], "low": [1.0, 1.0], "close": [1.0, 1.0],
            "volume": [1.0, 1.0],
        })
        db._store.write_symbol("polygon", "AAPL", df, "1h", adjusted=False)
        out = db.sql("SELECT count(*) AS n FROM data", timeframe="1h", adjusted=False, source="polygon")
        assert out["n"].iloc[0] == 2

    def test_top_symbols_by_volume(self, db_populated):
        db, _ = db_populated
        syms = db.top_symbols_by_volume(top=5, window=20, source="polygon")
        assert isinstance(syms, list)
        assert len(syms) == 5

    def test_top_symbols_by_volume_asset_types(self, db_populated):
        db, _ = db_populated
        db._store.write_tickers("polygon", pd.DataFrame([
            {"ticker": "SYM00", "type": "CS"},
            {"ticker": "SYM01", "type": "ETF"},
            {"ticker": "SYM02", "type": "CS"},
        ]), merge=False)
        syms = db.top_symbols_by_volume(
            top=5,
            window=20,
            source="polygon",
            asset_types=["CS"],
        )
        assert syms == ["SYM00", "SYM02"]

    def test_universe_metadata_filters_active_exchange_currency(self, db_populated):
        db, _ = db_populated
        db._store.write_tickers("polygon", pd.DataFrame([
            {"ticker": "SYM00", "type": "CS", "active": True, "primary_exchange": "XNYS", "currency_name": "USD"},
            {"ticker": "SYM01", "type": "CS", "active": False, "primary_exchange": "XNYS", "currency_name": "USD"},
            {"ticker": "SYM02", "type": "CS", "active": True, "primary_exchange": "XNAS", "currency_name": "USD"},
        ]), merge=False)
        df = db.universe(
            top=1,
            window=5,
            method="mean",
            source="polygon",
            active_only=True,
            primary_exchanges=["XNYS"],
            currency=["USD"],
            min_price=0.0,
            realtime=False,
        )
        assert set(df.index.get_level_values("symbol")) == {"SYM00"}

    def test_top_symbols_by_volume_metadata_filters_active_exchange_currency(self, db_populated):
        db, _ = db_populated
        db._store.write_tickers("polygon", pd.DataFrame([
            {"ticker": "SYM00", "type": "CS", "active": True, "primary_exchange": "XNYS", "currency_name": "USD"},
            {"ticker": "SYM01", "type": "CS", "active": False, "primary_exchange": "XNYS", "currency_name": "USD"},
            {"ticker": "SYM02", "type": "CS", "active": True, "primary_exchange": "XNAS", "currency_name": "USD"},
        ]), merge=False)
        syms = db.top_symbols_by_volume(
            top=2,
            window=5,
            source="polygon",
            active_only=True,
            primary_exchanges=["XNYS"],
            currency=["USD"],
        )
        assert syms == ["SYM00"]

    def test_top_symbols_by_volume_validates_args(self, db_populated):
        db, _ = db_populated
        with pytest.raises(ValueError, match="top must be"):
            db.top_symbols_by_volume(top=0, source="polygon")
        with pytest.raises(ValueError, match="window must be"):
            db.top_symbols_by_volume(window=0, source="polygon")
        with pytest.raises(ValueError, match="timeframe must be daily"):
            db.top_symbols_by_volume(timeframe="5m", source="polygon")
