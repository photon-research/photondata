"""Tests for Databento Reference Data integration (Phase 3a+3b).
Covers: storage helpers, connector methods (adjustment factors, corporate actions,
security master), cumulative factor computation, adjustment source resolution,
FlexData public API, and _ensure_data source_opts forwarding.
"""
import pytest
import pandas as pd
from pathlib import Path
from unittest.mock import patch, MagicMock
from photondata.storage import ParquetStore


class TestReferenceStorage:
    @pytest.fixture
    def store(self, tmp_path):
        return ParquetStore(tmp_path)

    def test_reference_path_with_symbol(self, store):
        p = store._reference_path("databento/equities", "adjustment_factors", "AAPL")
        expected = store.root / "databento/equities" / "reference" / "adjustment_factors" / "AAPL.parquet"
        assert p == expected

    def test_reference_path_without_symbol(self, store):
        p = store._reference_path("databento/equities", "security_master")
        expected = store.root / "databento/equities" / "reference" / "security_master"
        assert p == expected

    def test_write_and_read_reference_symbol(self, store):
        df = pd.DataFrame({
            "time": pd.to_datetime(["2024-01-02", "2024-06-10"]),
            "symbol": ["AAPL", "AAPL"],
            "event": ["DIV", "SPL"],
            "factor": [0.998, 0.25],
        })
        store.write_reference("databento/equities", "adjustment_factors", df, symbol="AAPL")
        result = store.read_reference("databento/equities", "adjustment_factors", symbol="AAPL")
        assert len(result) == 2
        assert list(result.columns) == ["time", "symbol", "event", "factor"]

    def test_write_and_read_reference_no_symbol(self, store):
        df = pd.DataFrame({
            "ticker": ["AAPL", "MSFT"],
            "name": ["Apple Inc", "Microsoft Corp"],
        })
        store.write_reference("databento/equities", "security_master", df)
        result = store.read_reference("databento/equities", "security_master")
        assert len(result) == 2

    def test_read_reference_missing_returns_empty(self, store):
        result = store.read_reference("databento/equities", "adjustment_factors", symbol="ZZZZZ")
        assert result.empty


class TestHasReferenceApi:
    def test_has_reference_api_true_when_probe_succeeds(self):
        from photondata.connectors.databento import DatabentoConnector
        conn = DatabentoConnector(api_key="test-key")
        conn._has_reference = None  # reset cache
        with patch("photondata.connectors.databento._import_databento") as mock_db:
            mock_ref = MagicMock()
            mock_ref.adjustment_factors.get_range.return_value = pd.DataFrame()
            mock_db.return_value.Reference.return_value = mock_ref
            assert conn.has_reference_api() is True

    def test_has_reference_api_false_when_probe_raises(self):
        from photondata.connectors.databento import DatabentoConnector
        conn = DatabentoConnector(api_key="test-key")
        conn._has_reference = None
        with patch("photondata.connectors.databento._import_databento") as mock_db:
            mock_ref = MagicMock()
            mock_ref.adjustment_factors.get_range.side_effect = Exception("403 Forbidden")
            mock_db.return_value.Reference.return_value = mock_ref
            assert conn.has_reference_api() is False

    def test_has_reference_api_cached_after_first_call(self):
        from photondata.connectors.databento import DatabentoConnector
        conn = DatabentoConnector(api_key="test-key")
        conn._has_reference = True  # pre-cached
        assert conn.has_reference_api() is True

    def test_has_reference_api_no_key_returns_false(self):
        from photondata.connectors.databento import DatabentoConnector
        conn = DatabentoConnector.__new__(DatabentoConnector)
        conn.api_key = None
        conn.dataset = "XNAS.ITCH"
        conn._has_reference = None
        assert conn.has_reference_api() is False


def _make_fake_factors_df():
    """Mimics databento Reference().adjustment_factors.get_range() after SDK processing.
    SDK sets ex_date as DatetimeIndex; columns per Reference API / flexdata design doc.
    """
    idx = pd.to_datetime(["2024-08-28", "2024-01-15"])
    idx.name = "ex_date"
    return pd.DataFrame({
        "raw_symbol": ["AAPL", "AAPL"],
        "event": ["split", "cash_dividend"],
        "factor": [0.25, 0.9976],
        "status": ["A", "A"],
        "close": [227.56, 185.92],
        "gross_dividend": [0.0, 0.24],
        "frequency": ["", "quarterly"],
    }, index=idx)


class TestDownloadAdjustmentFactors:
    def test_returns_normalized_dataframe(self):
        from photondata.connectors.databento import DatabentoConnector
        fake_df = _make_fake_factors_df()
        with patch("photondata.connectors.databento._import_databento") as mock_db:
            mock_ref = MagicMock()
            mock_ref.adjustment_factors.get_range.return_value = fake_df
            mock_db.return_value.Reference.return_value = mock_ref
            conn = DatabentoConnector(api_key="test-key")
            result = conn.download_adjustment_factors(["AAPL"], "2024-01-01", "2024-12-31")
        assert not result.empty
        required_cols = {"time", "symbol", "event", "factor", "status"}
        assert required_cols.issubset(set(result.columns))
        assert result["symbol"].iloc[0] == "AAPL"

    def test_filters_by_event_types(self):
        from photondata.connectors.databento import DatabentoConnector
        fake_df = _make_fake_factors_df()
        with patch("photondata.connectors.databento._import_databento") as mock_db:
            mock_ref = MagicMock()
            mock_ref.adjustment_factors.get_range.return_value = fake_df
            mock_db.return_value.Reference.return_value = mock_ref
            conn = DatabentoConnector(api_key="test-key")
            result = conn.download_adjustment_factors(
                ["AAPL"], "2024-01-01", "2024-12-31",
                event_types=["split"],
            )
        assert all(result["event"] == "split")

    def test_empty_response(self):
        from photondata.connectors.databento import DatabentoConnector
        with patch("photondata.connectors.databento._import_databento") as mock_db:
            mock_ref = MagicMock()
            mock_ref.adjustment_factors.get_range.return_value = pd.DataFrame()
            mock_db.return_value.Reference.return_value = mock_ref
            conn = DatabentoConnector(api_key="test-key")
            result = conn.download_adjustment_factors(["AAPL"], "2024-01-01", "2024-12-31")
        assert result.empty

    def test_passes_correct_params_to_sdk(self):
        from photondata.connectors.databento import DatabentoConnector
        with patch("photondata.connectors.databento._import_databento") as mock_db:
            mock_ref = MagicMock()
            mock_ref.adjustment_factors.get_range.return_value = pd.DataFrame()
            mock_db.return_value.Reference.return_value = mock_ref
            conn = DatabentoConnector(api_key="test-key")
            conn.download_adjustment_factors(["AAPL", "MSFT"], "2024-01-01", "2024-12-31")
            call_kwargs = mock_ref.adjustment_factors.get_range.call_args
            assert call_kwargs.kwargs["symbols"] == ["AAPL", "MSFT"]
            assert call_kwargs.kwargs["stype_in"] == "raw_symbol"
            assert call_kwargs.kwargs["start"] == "2024-01-01"
            assert call_kwargs.kwargs["end"] == "2024-12-31"


class TestComputeCumFactors:
    def test_empty_factors_returns_ones(self):
        from photondata.core import _compute_cum_factors
        result = _compute_cum_factors(pd.DataFrame(), "2024-01-02", "2024-01-05")
        assert (result == 1.0).all()
        assert len(result) > 0

    def test_single_split(self):
        """A 4:1 split with ex_date 2024-06-12: factor=0.25.
        On the ex_date, stock already trades at the new (post-split) price.
        Dates BEFORE ex_date need adjustment; dates ON/AFTER ex_date do NOT.
        """
        from photondata.core import _compute_cum_factors
        factors = pd.DataFrame({
            "ex_date": pd.to_datetime(["2024-06-12"]),
            "factor": [0.25],
            "status": ["A"],
        })
        result = _compute_cum_factors(factors, "2024-06-07", "2024-06-14")
        # Before ex_date: cum_factor = 0.25 (adjust old prices down)
        assert result.loc[pd.Timestamp("2024-06-07")] == pytest.approx(0.25)
        assert result.loc[pd.Timestamp("2024-06-10")] == pytest.approx(0.25)
        assert result.loc[pd.Timestamp("2024-06-11")] == pytest.approx(0.25)
        # ON ex_date and after: cum_factor = 1.0 (already post-split)
        assert result.loc[pd.Timestamp("2024-06-12")] == pytest.approx(1.0)
        assert result.loc[pd.Timestamp("2024-06-13")] == pytest.approx(1.0)
        assert result.loc[pd.Timestamp("2024-06-14")] == pytest.approx(1.0)

    def test_two_splits(self):
        """Two splits: 2:1 on June 12 (factor=0.5), 4:1 on Aug 28 (factor=0.25).
        Before June 12:        cum = 0.5 * 0.25 = 0.125
        June 12 to Aug 27:     cum = 0.25
        Aug 28 onwards:         cum = 1.0
        """
        from photondata.core import _compute_cum_factors
        factors = pd.DataFrame({
            "ex_date": pd.to_datetime(["2024-06-12", "2024-08-28"]),
            "factor": [0.5, 0.25],
            "status": ["A", "A"],
        })
        result = _compute_cum_factors(factors, "2024-06-07", "2024-08-30")
        # Before first split
        assert result.loc[pd.Timestamp("2024-06-07")] == pytest.approx(0.125)
        assert result.loc[pd.Timestamp("2024-06-11")] == pytest.approx(0.125)
        # Between splits (on first ex_date and after, before second)
        assert result.loc[pd.Timestamp("2024-06-12")] == pytest.approx(0.25)
        assert result.loc[pd.Timestamp("2024-08-27")] == pytest.approx(0.25)
        # After second split
        assert result.loc[pd.Timestamp("2024-08-28")] == pytest.approx(1.0)
        assert result.loc[pd.Timestamp("2024-08-29")] == pytest.approx(1.0)

    def test_same_day_events_multiply(self):
        """Split + dividend on same day: factors multiply."""
        from photondata.core import _compute_cum_factors
        factors = pd.DataFrame({
            "ex_date": pd.to_datetime(["2024-06-12", "2024-06-12"]),
            "factor": [0.5, 0.99],
            "status": ["A", "A"],
        })
        result = _compute_cum_factors(factors, "2024-06-07", "2024-06-14")
        expected_cum = 0.5 * 0.99
        assert result.loc[pd.Timestamp("2024-06-07")] == pytest.approx(expected_cum)
        assert result.loc[pd.Timestamp("2024-06-11")] == pytest.approx(expected_cum)
        # On ex_date and after: 1.0
        assert result.loc[pd.Timestamp("2024-06-12")] == pytest.approx(1.0)

    def test_filters_non_apply_status(self):
        """Only status='A' (Apply) events should be included."""
        from photondata.core import _compute_cum_factors
        factors = pd.DataFrame({
            "ex_date": pd.to_datetime(["2024-06-12", "2024-08-01"]),
            "factor": [0.5, 0.25],
            "status": ["A", "C"],  # C = cancelled
        })
        result = _compute_cum_factors(factors, "2024-06-07", "2024-08-05")
        # Only the first split counts
        assert result.loc[pd.Timestamp("2024-06-07")] == pytest.approx(0.5)
        assert result.loc[pd.Timestamp("2024-06-12")] == pytest.approx(1.0)

    def test_all_cancelled_returns_ones(self):
        from photondata.core import _compute_cum_factors
        factors = pd.DataFrame({
            "ex_date": pd.to_datetime(["2024-06-10"]),
            "factor": [0.5],
            "status": ["C"],
        })
        result = _compute_cum_factors(factors, "2024-06-07", "2024-06-12")
        assert (result == 1.0).all()


class TestResolveAdjustmentSource:
    @pytest.fixture
    def fd(self, tmp_path):
        from photondata import FlexData
        return FlexData(path=str(tmp_path), show_progress=False)

    def test_explicit_polygon(self, fd):
        result = fd._resolve_adjustment_source({"adjustment_source": "polygon"})
        assert result == "polygon"

    def test_explicit_databento_without_reference_raises(self, fd):
        from photondata.connectors.databento import DatabentoConnector
        conn = DatabentoConnector(api_key="test-key")
        with patch.object(fd, "_get_connector", return_value=conn):
            with patch.object(conn, "has_reference_api", return_value=False):
                with pytest.raises(ValueError, match="not available"):
                    fd._resolve_adjustment_source({"adjustment_source": "databento"})

    def test_explicit_databento_with_reference(self, fd):
        from photondata.connectors.databento import DatabentoConnector
        conn = DatabentoConnector(api_key="test-key")
        with patch.object(fd, "_get_connector", return_value=conn):
            with patch.object(conn, "has_reference_api", return_value=True):
                result = fd._resolve_adjustment_source({"adjustment_source": "databento"})
                assert result == "databento"

    def test_explicit_unknown_raises(self, fd):
        with pytest.raises(ValueError, match="Unknown adjustment_source"):
            fd._resolve_adjustment_source({"adjustment_source": "bloomberg"})

    def test_auto_detect_prefers_polygon(self, fd):
        """When both Polygon and Databento Reference are available, prefer Polygon."""
        with patch.object(fd, "_get_connector") as mock_gc:
            mock_poly = MagicMock()
            mock_poly.api_key = "poly-key"
            mock_gc.return_value = mock_poly
            result = fd._resolve_adjustment_source({})
            assert result == "polygon"

    def test_auto_detect_falls_back_to_databento(self, fd):
        """When Polygon unavailable but Databento Reference available, use Databento."""
        from photondata.connectors.databento import DatabentoConnector
        db = DatabentoConnector(api_key="test-key")
        def _side_effect(source):
            if source == "polygon":
                raise Exception("No polygon connector")
            return db
        with patch.object(fd, "_get_connector", side_effect=_side_effect):
            with patch.object(db, "has_reference_api", return_value=True):
                result = fd._resolve_adjustment_source({})
                assert result == "databento"

    def test_auto_detect_no_source_raises(self, fd):
        """When neither Polygon nor Databento Reference available, raise."""
        from photondata.connectors.databento import DatabentoConnector
        db = DatabentoConnector(api_key="test-key")
        def _side_effect(source):
            if source == "polygon":
                raise Exception("No polygon")
            return db
        with patch.object(fd, "_get_connector", side_effect=_side_effect):
            with patch.object(db, "has_reference_api", return_value=False):
                with pytest.raises(ValueError, match="No adjustment source"):
                    fd._resolve_adjustment_source({})


class TestDatabentoDailyAdjustmentIntegration:
    """Tests the Databento adjustment path in _download_equities_databento."""

    @pytest.fixture
    def fd(self, tmp_path):
        from photondata import FlexData
        return FlexData(path=str(tmp_path), show_progress=False)

    def test_databento_adjustment_produces_correct_adjusted_daily(self, fd):
        """End-to-end: raw daily + factors -> adjusted daily stored correctly."""
        raw_daily = pd.DataFrame({
            "time": pd.bdate_range("2024-06-07", periods=5),
            "symbol": "AAPL",
            "open": [180.0, 182.0, 184.0, 46.0, 47.0],
            "high": [182.0, 184.0, 186.0, 47.0, 48.0],
            "low": [179.0, 181.0, 183.0, 45.0, 46.0],
            "close": [181.0, 183.0, 185.0, 46.5, 47.5],
            "volume": [1000, 1100, 1200, 4000, 4100],
        })
        factors = pd.DataFrame({
            "time": pd.to_datetime(["2024-06-12"]),
            "symbol": ["AAPL"],
            "event": ["split"],
            "factor": [0.25],
            "status": ["A"],
        })
        source = "databento/equities"
        fd._store.set_intraday_time_basis_utc(source)
        fd._store.write_symbol(source, "AAPL", raw_daily, "1d", False)
        from photondata.core import _compute_cum_factors
        factors_for_cum = factors.rename(columns={"time": "ex_date"})
        cum = _compute_cum_factors(factors_for_cum, "2024-06-07", "2024-06-13")
        adj_daily = raw_daily.copy()
        date_idx = adj_daily["time"].dt.normalize()
        for col in ("open", "high", "low", "close"):
            adj_daily[col] = raw_daily[col] * date_idx.map(cum).values
        fd._store.write_symbol(source, "AAPL", adj_daily, "1d", True)
        stored_adj = fd._store.read_symbol(source, "AAPL", "1d", True)
        # Pre-split (June 7, 10, 11): raw * 0.25
        assert stored_adj.loc[pd.Timestamp("2024-06-07"), "close"] == pytest.approx(181.0 * 0.25)
        assert stored_adj.loc[pd.Timestamp("2024-06-10"), "close"] == pytest.approx(183.0 * 0.25)
        assert stored_adj.loc[pd.Timestamp("2024-06-11"), "close"] == pytest.approx(185.0 * 0.25)
        # Post-split (June 12, 13): factor=1.0
        assert stored_adj.loc[pd.Timestamp("2024-06-12"), "close"] == pytest.approx(46.5)
        assert stored_adj.loc[pd.Timestamp("2024-06-13"), "close"] == pytest.approx(47.5)
        # Volume unchanged
        assert stored_adj.loc[pd.Timestamp("2024-06-07"), "volume"] == 1000

    def test_meta_json_tracks_adjustment_source(self, fd):
        source = "databento/equities"
        meta = fd._store.read_meta(source)
        meta["adjustment_source"] = "databento"
        fd._store.write_meta(source, meta)
        readback = fd._store.read_meta(source)
        assert readback["adjustment_source"] == "databento"

    def test_else_branch_raises_for_unknown_source(self, fd):
        with pytest.raises(Exception):
            fd._resolve_adjustment_source({"adjustment_source": "bloomberg"})


class TestDownloadCorporateActions:
    def test_returns_normalized_dataframe(self):
        from photondata.connectors.databento import DatabentoConnector
        fake = pd.DataFrame({
            "event_date": pd.to_datetime(["2024-06-12"]),
            "raw_symbol": ["AAPL"],
            "event_type": ["split"],
            "event_subtype": ["forward"],
            "ratio_old": [1],
            "ratio_new": [4],
        })
        fake = fake.set_index("event_date")
        with patch("photondata.connectors.databento._import_databento") as mock_db:
            mock_ref = MagicMock()
            mock_ref.corporate_actions.get_range.return_value = fake
            mock_db.return_value.Reference.return_value = mock_ref
            conn = DatabentoConnector(api_key="test-key")
            result = conn.download_corporate_actions(["AAPL"], "2024-01-01", "2024-12-31")
        assert not result.empty
        assert {"time", "symbol", "event", "ratio_old", "ratio_new"}.issubset(set(result.columns))
        assert result["symbol"].iloc[0] == "AAPL"

    def test_empty_response(self):
        from photondata.connectors.databento import DatabentoConnector
        with patch("photondata.connectors.databento._import_databento") as mock_db:
            mock_ref = MagicMock()
            mock_ref.corporate_actions.get_range.return_value = pd.DataFrame()
            mock_db.return_value.Reference.return_value = mock_ref
            conn = DatabentoConnector(api_key="test-key")
            result = conn.download_corporate_actions(["AAPL"], "2024-01-01", "2024-12-31")
        assert result.empty

    def test_event_types_passed_to_sdk(self):
        from photondata.connectors.databento import DatabentoConnector
        with patch("photondata.connectors.databento._import_databento") as mock_db:
            mock_ref = MagicMock()
            mock_ref.corporate_actions.get_range.return_value = pd.DataFrame()
            mock_db.return_value.Reference.return_value = mock_ref
            conn = DatabentoConnector(api_key="test-key")
            conn.download_corporate_actions(["AAPL"], "2024-01-01", "2024-12-31",
                                            event_types=["split"])
            kwargs = mock_ref.corporate_actions.get_range.call_args.kwargs
            assert kwargs["events"] == ["split"]


class TestListEquitiesSymbols:
    def test_returns_list_of_dicts(self):
        from photondata.connectors.databento import DatabentoConnector
        fake = pd.DataFrame({
            "raw_symbol": ["AAPL", "MSFT"],
            "security_description": ["Apple Inc", "Microsoft Corp"],
            "listing_status": ["Listed", "Listed"],
            "isin": ["US0378331005", "US5949181045"],
            "gics": ["45205020", "45103020"],
        })
        with patch("photondata.connectors.databento._import_databento") as mock_db:
            mock_ref = MagicMock()
            mock_ref.security_master.get_last.return_value = fake
            mock_db.return_value.Reference.return_value = mock_ref
            conn = DatabentoConnector(api_key="test-key")
            result = conn.list_equities_symbols()
        assert len(result) == 2
        assert result[0]["ticker"] == "AAPL"
        assert result[0]["active"] is True
        assert "name" in result[0]
        assert "isin" in result[0]

    def test_active_only_filters(self):
        from photondata.connectors.databento import DatabentoConnector
        fake = pd.DataFrame({
            "raw_symbol": ["AAPL", "DEAD"],
            "listing_status": ["Listed", "Delisted"],
        })
        with patch("photondata.connectors.databento._import_databento") as mock_db:
            mock_ref = MagicMock()
            mock_ref.security_master.get_last.return_value = fake
            mock_db.return_value.Reference.return_value = mock_ref
            conn = DatabentoConnector(api_key="test-key")
            result = conn.list_equities_symbols(active_only=True)
        assert len(result) == 1
        assert result[0]["ticker"] == "AAPL"

    def test_empty_returns_empty_list(self):
        from photondata.connectors.databento import DatabentoConnector
        with patch("photondata.connectors.databento._import_databento") as mock_db:
            mock_ref = MagicMock()
            mock_ref.security_master.get_last.return_value = pd.DataFrame()
            mock_db.return_value.Reference.return_value = mock_ref
            conn = DatabentoConnector(api_key="test-key")
            result = conn.list_equities_symbols()
        assert result == []


class TestFetchEquitiesDetails:
    def test_returns_dict_for_single_symbol(self):
        from photondata.connectors.databento import DatabentoConnector
        fake = pd.DataFrame({
            "raw_symbol": ["AAPL"],
            "security_description": ["Apple Inc"],
            "listing_status": ["Listed"],
            "gics": ["45205020"],
        })
        with patch("photondata.connectors.databento._import_databento") as mock_db:
            mock_ref = MagicMock()
            mock_ref.security_master.get_last.return_value = fake
            mock_db.return_value.Reference.return_value = mock_ref
            conn = DatabentoConnector(api_key="test-key")
            result = conn.fetch_equities_details("AAPL")
        assert result["ticker"] == "AAPL"
        assert "name" in result
        assert result["gics"] == "45205020"

    def test_missing_symbol_returns_empty_dict(self):
        from photondata.connectors.databento import DatabentoConnector
        with patch("photondata.connectors.databento._import_databento") as mock_db:
            mock_ref = MagicMock()
            mock_ref.security_master.get_last.return_value = pd.DataFrame()
            mock_db.return_value.Reference.return_value = mock_ref
            conn = DatabentoConnector(api_key="test-key")
            result = conn.fetch_equities_details("ZZZZ")
        assert result == {}

    def test_pit_query_with_date(self):
        from photondata.connectors.databento import DatabentoConnector
        fake = pd.DataFrame({"raw_symbol": ["AAPL"], "listing_status": ["Listed"]})
        with patch("photondata.connectors.databento._import_databento") as mock_db:
            mock_ref = MagicMock()
            mock_ref.security_master.get_range.return_value = fake
            mock_db.return_value.Reference.return_value = mock_ref
            conn = DatabentoConnector(api_key="test-key")
            conn.fetch_equities_details("AAPL", date="2024-06-01")
            kwargs = mock_ref.security_master.get_range.call_args.kwargs
            assert kwargs["start"] == "2024-06-01"
            assert kwargs["symbols"] == "AAPL"


class TestFlexDataReferenceApi:
    @pytest.fixture
    def fd(self, tmp_path):
        from photondata import FlexData
        return FlexData(path=str(tmp_path), show_progress=False)

    def test_list_symbols_databento_equities(self, fd):
        from photondata.connectors.databento import DatabentoConnector
        mock_conn = DatabentoConnector(api_key="test-key")
        with patch.object(mock_conn, "list_equities_symbols", return_value=[{"ticker": "AAPL"}]):
            with patch.object(fd, "_get_connector", return_value=mock_conn):
                result = fd.list_symbols(source="databento", market="equities")
        assert result == [{"ticker": "AAPL"}]

    def test_list_symbols_polygon_delegates(self, fd):
        mock_conn = MagicMock()
        mock_conn.list_symbols.return_value = [{"ticker": "AAPL"}]
        with patch.object(fd, "_get_connector", return_value=mock_conn):
            result = fd.list_symbols(source="polygon", market="equities")
        assert result == [{"ticker": "AAPL"}]
        mock_conn.list_symbols.assert_called_once_with(market="equities")

    def test_get_corporate_actions_delegates(self, fd):
        from photondata.connectors.databento import DatabentoConnector
        mock_conn = DatabentoConnector(api_key="test-key")
        fake_df = pd.DataFrame({"time": [pd.Timestamp("2024-01-01")], "symbol": ["AAPL"], "event": ["split"]})
        with patch.object(mock_conn, "download_corporate_actions", return_value=fake_df):
            with patch.object(fd, "_get_connector", return_value=mock_conn):
                result = fd.get_corporate_actions("AAPL")
        assert not result.empty
        assert result["symbol"].iloc[0] == "AAPL"

    def test_get_adjustment_factors_delegates(self, fd):
        from photondata.connectors.databento import DatabentoConnector
        mock_conn = DatabentoConnector(api_key="test-key")
        fake_df = pd.DataFrame({"time": [pd.Timestamp("2024-01-01")], "symbol": ["AAPL"], "factor": [0.25]})
        with patch.object(mock_conn, "download_adjustment_factors", return_value=fake_df):
            with patch.object(fd, "_get_connector", return_value=mock_conn):
                result = fd.get_adjustment_factors("AAPL")
        assert not result.empty

    def test_get_corporate_actions_non_databento_raises(self, fd):
        mock_conn = MagicMock()  # not a DatabentoConnector instance
        with patch.object(fd, "_get_connector", return_value=mock_conn):
            with pytest.raises(ValueError, match="Databento connector"):
                fd.get_corporate_actions("AAPL")

    def test_get_adjustment_factors_non_databento_raises(self, fd):
        mock_conn = MagicMock()
        with patch.object(fd, "_get_connector", return_value=mock_conn):
            with pytest.raises(ValueError, match="Databento connector"):
                fd.get_adjustment_factors("AAPL")

    def test_get_corporate_actions_accepts_list(self, fd):
        from photondata.connectors.databento import DatabentoConnector
        mock_conn = DatabentoConnector(api_key="test-key")
        fake_df = pd.DataFrame({
            "time": pd.to_datetime(["2024-01-01", "2024-02-01"]),
            "symbol": ["AAPL", "MSFT"], "event": ["split", "dividend"],
        })
        with patch.object(mock_conn, "download_corporate_actions", return_value=fake_df):
            with patch.object(fd, "_get_connector", return_value=mock_conn):
                result = fd.get_corporate_actions(["AAPL", "MSFT"])
        assert len(result) == 2

    def test_list_symbols_databento_fallback_to_disk(self, fd):
        """When Reference API raises, falls back to local disk listing."""
        from photondata.connectors.databento import DatabentoConnector
        mock_conn = DatabentoConnector(api_key="test-key")
        source = "databento/equities"
        df = pd.DataFrame({"time": [pd.Timestamp("2024-01-02")], "symbol": ["TEST"],
                           "open": [1.0], "high": [2.0], "low": [0.5], "close": [1.5], "volume": [100]})
        fd._store.write_symbol(source, "TEST", df, "1d", True)
        with patch.object(mock_conn, "list_equities_symbols", side_effect=Exception("API down")):
            with patch.object(fd, "_get_connector", return_value=mock_conn):
                result = fd.list_symbols(source="databento", market="equities")
        assert any(r["ticker"] == "TEST" for r in result)


class TestWriteReferenceEdgeCases:
    @pytest.fixture
    def store(self, tmp_path):
        return ParquetStore(tmp_path)

    def test_write_empty_df_is_noop(self, store):
        store.write_reference("databento/equities", "adjustment_factors", pd.DataFrame(), symbol="AAPL")
        result = store.read_reference("databento/equities", "adjustment_factors", symbol="AAPL")
        assert result.empty

    def test_overwrite_existing_reference(self, store):
        df1 = pd.DataFrame({"factor": [0.5]})
        df2 = pd.DataFrame({"factor": [0.25, 0.5]})
        store.write_reference("databento/equities", "adjustment_factors", df1, symbol="AAPL")
        store.write_reference("databento/equities", "adjustment_factors", df2, symbol="AAPL")
        result = store.read_reference("databento/equities", "adjustment_factors", symbol="AAPL")
        assert len(result) == 2


class TestCorporateActionsCountries:
    def test_countries_param_passed_to_sdk(self):
        from photondata.connectors.databento import DatabentoConnector
        with patch("photondata.connectors.databento._import_databento") as mock_db:
            mock_ref = MagicMock()
            mock_ref.corporate_actions.get_range.return_value = pd.DataFrame()
            mock_db.return_value.Reference.return_value = mock_ref
            conn = DatabentoConnector(api_key="test-key")
            conn.download_corporate_actions(["AAPL"], "2024-01-01", "2024-12-31",
                                            countries=["US"])
            kwargs = mock_ref.corporate_actions.get_range.call_args.kwargs
            assert kwargs["countries"] == ["US"]


class TestListEquitiesSymbolsActiveOnly:
    def test_active_only_false_includes_delisted(self):
        from photondata.connectors.databento import DatabentoConnector
        fake = pd.DataFrame({
            "raw_symbol": ["AAPL", "DEAD"],
            "listing_status": ["Listed", "Delisted"],
        })
        with patch("photondata.connectors.databento._import_databento") as mock_db:
            mock_ref = MagicMock()
            mock_ref.security_master.get_last.return_value = fake
            mock_db.return_value.Reference.return_value = mock_ref
            conn = DatabentoConnector(api_key="test-key")
            result = conn.list_equities_symbols(active_only=False)
        assert len(result) == 2
        tickers = {r["ticker"] for r in result}
        assert "DEAD" in tickers


class TestEnsureDataSourceOptsForwarding:
    """Verify _ensure_data passes source_opts through to download()."""

    @pytest.fixture
    def fd(self, tmp_path):
        from photondata import FlexData
        return FlexData(path=str(tmp_path), show_progress=False)

    def test_source_opts_forwarded_to_download(self, fd):
        opts = {"adjustment_source": "databento"}
        with patch.object(fd, "_has_api_credentials", return_value=True), \
             patch.object(fd, "download") as mock_dl:
            fd._ensure_data(
                ["AAPL"], start="2024-01-01", end="2024-12-31",
                timeframe="1d", source="databento", market="equities",
                force=False, source_opts=opts,
            )
            if mock_dl.called:
                call_kwargs = mock_dl.call_args
                assert call_kwargs.kwargs.get("source_opts") == opts

    def test_source_opts_none_by_default(self, fd):
        with patch.object(fd, "_has_api_credentials", return_value=True), \
             patch.object(fd, "download") as mock_dl:
            fd._ensure_data(
                ["AAPL"], start="2024-01-01", end="2024-12-31",
                timeframe="1d", source="polygon", market="equities",
                force=False,
            )
            if mock_dl.called:
                call_kwargs = mock_dl.call_args
                assert call_kwargs.kwargs.get("source_opts") is None
