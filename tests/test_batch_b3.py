"""Regression coverage for fundamentals and stitched canonical refreshes."""
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from photondata._fundamentals import fields as F, ratios as R, validate as V
from photondata._fundamentals.engine import compute_for_index
from photondata._fundamentals.store import FundamentalsStore
from photondata.core import FlexData
from tests.test_batch_b5 import bars
from tests.test_fundamentals_engine import _stmt, _q, _index
from tests.test_fundamentals_validate import _annual_and_quarters, _rows


def debt_payload(short=20.):
    return {"Financials": {"Balance_Sheet": {"currency_symbol": "USD", "quarterly": {
        "2023-12-31": {"date": "2023-12-31", "filing_date": "2024-02-01",
                       "shortLongTermDebtTotal": "100", "shortTermDebt": short,
                       "shortLongTermDebt": "30", "longTermDebt": "80"}}}}}


def test_debt_parser_counts_long_term_once():
    frame = F.parse_eodhd_payload(debt_payload(), symbol="AAA").set_index("field")
    std, ltd = frame.loc["short_term_debt", "value"], frame.loc["long_term_debt", "value"]
    assert std == 20.
    assert R.ev(*map(pd.Series, [[1000.], [std], [ltd], [10.], [90.]]))[0] == 1090.
    assert R.debt_to_equity(*map(pd.Series, [[std], [ltd], [200.]]))[0] == .5


def test_debt_parser_falls_back_to_short_long_leg():
    frame = F.parse_eodhd_payload(debt_payload(None), symbol="AAA").set_index("field")
    assert frame.loc["short_term_debt", "value"] == 30.


def test_null_debt_rule_is_shared():
    std = pd.Series([np.nan, 20., np.nan])
    ltd = pd.Series([80., np.nan, np.nan])
    equity = pd.Series([200.] * 3)
    expected = pd.Series([.4, .1, np.nan])
    pd.testing.assert_series_equal(R.debt_to_equity(std, ltd, equity), expected)
    ev = R.ev(pd.Series([1000.] * 3), std, ltd, pd.Series([10.] * 3), pd.Series([90.] * 3))
    pd.testing.assert_series_equal(ev, pd.Series([1070., 1010., np.nan]))
    roic = R.roic_ttm(pd.Series([100.] * 3), pd.Series([20.] * 3), pd.Series([100.] * 3),
                      equity, std, ltd, pd.Series([0.] * 3))
    pd.testing.assert_series_equal(roic, pd.Series([80. / 280., 80. / 220., np.nan]))


def test_roic_preserves_unknown_tax_rate():
    result = R.roic_ttm(*map(pd.Series, [[100.] * 3, [np.nan, 20., np.nan],
                                        [100., np.nan, 0.], [200.] * 3,
                                        [0.] * 3, [0.] * 3, [0.] * 3]))
    pd.testing.assert_series_equal(result, pd.Series([np.nan, np.nan, .5]))


def test_per_share_ratios_use_date_d_shares_without_changing_base_field(tmp_path):
    store = FundamentalsStore(tmp_path)
    rows = [_q("shares_outstanding", "2021-06-30", 400., filing="2021-08-01"),
            _q("total_equity", "2021-06-30", 1000., filing="2021-08-01")]
    for period in ["2020-09-30", "2020-12-31", "2021-03-31", "2021-06-30"]:
        rows.extend([_q("revenue", period, 250., filing="2021-08-01"),
                     _q("free_cash_flow", period, 25., filing="2021-08-01")])
    store.upsert_statements("SPLT", _stmt(rows), first_seen="2021-11-01")
    store.write_splits("SPLT", pd.DataFrame({"date": [pd.Timestamp("2021-08-31")], "ratio": [4.]}))
    dates = ["2021-08-27", "2021-09-03"]
    close = pd.DataFrame({"SPLT": [100., 25.]}, index=pd.to_datetime(dates))
    per_share = ["book_value_per_share", "sales_per_share_ttm", "fcf_per_share_ttm"]
    result = compute_for_index(row_index=_index(dates, "SPLT"), fields=per_share + ["market_cap", "pb", "shares_outstanding"],
                               store=store, close_raw=close, trading_currency={"SPLT": "USD"})
    assert result.book_value_per_share.tolist() == [10., 2.5]
    assert result.sales_per_share_ttm.tolist() == [10., 2.5]
    assert result.fcf_per_share_ttm.tolist() == [1., .25]
    assert result.shares_outstanding.tolist() == [400., 400.]
    assert result.pb.tolist() == [10., 10.]
    standalone = compute_for_index(row_index=_index(dates, "SPLT"), fields=per_share,
                                   store=store, close_raw=None, trading_currency={"SPLT": "USD"})
    pd.testing.assert_frame_equal(result[per_share], standalone)


def test_validate_cli_counts_excluded_and_fails_mismatches(tmp_path, capsys):
    store = FundamentalsStore(tmp_path)
    records = _annual_and_quarters("revenue", "2023-12-31", [10., 20., 30., 40.], 200.)
    records += _annual_and_quarters("revenue", "2022-12-31", [10., 20., 30.], 100.)
    store.upsert_statements("AAA", _rows(records), first_seen="2024-03-01")
    assert V._main(["reconcile", "AAA", "--path", str(tmp_path)]) == 1
    assert "excluded years: 1" in capsys.readouterr().out.lower()


def test_debt_repair_preserves_dates_versions_and_other_fields(tmp_path):
    from photondata.scripts.repair_fundamentals_short_term_debt import repair
    store = FundamentalsStore(tmp_path)
    store._write_json_gz(store._raw_path("AAA"), debt_payload())
    rows = [_q("short_term_debt", "2023-12-31", 100., filing="2024-02-01"),
            _q("long_term_debt", "2023-12-31", 80., filing="2024-02-01"),
            _q("short_term_debt", "2022-12-31", 50., filing="2023-02-01")]
    store.upsert_statements("AAA", _stmt(rows), first_seen="2024-03-01")
    store.upsert_statements("AAA", _stmt([_q("short_term_debt", "2023-12-31", 110., filing="2024-02-01")]), first_seen="2024-04-01")
    before = store.read_statements(["AAA"])["AAA"]
    raw_bytes = store._statements_path("AAA").read_bytes()
    counts = repair(tmp_path)
    assert counts == {"files_changed": 1, "rows_changed": 2, "rows_dropped": 1}
    assert store._statements_path("AAA").read_bytes() == raw_bytes
    assert repair(tmp_path, write=True) == counts
    after = store.read_statements(["AAA"])["AAA"]
    expected = before.loc[~(before["field"].eq("short_term_debt") & before["period_end"].eq(pd.Timestamp("2022-12-31")))].copy()
    expected.loc[expected["field"].eq("short_term_debt"), "value"] = 20.
    pd.testing.assert_frame_equal(after, expected.reset_index(drop=True))
    assert repair(tmp_path, write=True)["files_changed"] == 0


@pytest.mark.parametrize("operation", ["refresh", "update"])
@pytest.mark.parametrize("split", [False, True])
def test_rename_refresh_preserves_predecessor_and_filters_vendor_rows(tmp_path, monkeypatch, caplog, operation, split):
    from photondata.connectors.polygon import PolygonConnector
    db = FlexData(str(tmp_path), show_progress=False)
    source, symbol = "polygon", "META"
    times = ["2012-05-18", "2022-06-08", "2022-06-09"]
    for adjusted in [False, True]:
        db._store.write_symbol(source, symbol, bars(times), "1d", adjusted)
        db._store.apply_state_updates(source, [(symbol, "1d", adjusted, times[0], times[-1])])
    db._store.write_rename_map(source, {symbol: [
        {"ticker": "FB", "start": None, "end": "2022-06-08"},
        {"ticker": symbol, "start": "2022-06-09", "end": None}]})
    connector = PolygonConnector(api_key="test")
    connector._request_json = Mock(return_value={"results": [{"execution_date": "2024-01-02"}] if split else []})
    connector.download_bars = Mock(return_value=bars(["2021-06-30", "2022-06-09", "2022-06-10"]))
    connector.download_bars.return_value.loc[0, "close"] = 999.
    monkeypatch.setattr(db, "_get_connector", lambda *a: connector)
    monkeypatch.setattr(db, "_diff_detect_changed_symbols", lambda *a: [symbol])
    if operation == "refresh":
        assert db.refresh_adjusted(source, symbols=[symbol], force=True)[source]["failed"] == 0
    else:
        assert db.update([symbol], source=source, use_grouped=False)["failed"] == 0
    for call in connector.download_bars.call_args_list:
        if call.args[4]:
            assert call.args[2] == "2022-06-09"
    result = db._store.read_symbol(source, symbol, "1d", True)
    assert result.index.min() == pd.Timestamp("2012-05-18")
    assert pd.Timestamp("2021-06-30") not in result.index
    assert db._store.read_state(source)[symbol]["1d"]["adjusted"]["start"].startswith("2012-05-18")
    assert ("re-stitch" in caplog.text) == split
    if operation == "update":
        assert pd.Timestamp("2021-06-30") not in db._store.read_symbol(source, symbol, "1d", False).index
