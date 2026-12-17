"""Yahoo B1 (2026-12-04): after the CME 18:00 ET reopen, Yahoo's newest futures DAILY row keeps the
previous trade date's label but holds the NEW session's partial OHLCV (seen 2026-12-03 20:05 ET: the
"2026-12-03" row = Yahoo 1m since 18:00 ET). Until the New York date rolls over, that row must not be kept.

No network: the fake `yfinance` from tests/yahoo_fake.py; the clock is frozen via yahoo._now_utc.
"""
from __future__ import annotations

import pandas as pd
import pytest

from tests import yahoo_fake

ET = "America/New_York"
# 2026-12-03 is a Thursday; 12-04 Friday; 12-05 Saturday.
DATES = ["2026-11-30", "2026-12-01", "2026-12-02", "2026-12-03"]
EVENING_OPEN = 7400.0      # synthetic first print from the next session
EVENING_VOLUME = 30_000


def _daily_payload(dates, last_open=None, last_volume=None) -> pd.DataFrame:
    """A yfinance-shaped 1d payload; the last row can carry the evening (next session) numbers."""
    n = len(dates)
    opens = [7300.0 + 10 * i for i in range(n)]
    volumes = [1_350_000.0] * n
    if last_open is not None:
        opens[-1] = last_open
        volumes[-1] = last_volume
    index = pd.DatetimeIndex([pd.Timestamp(d).tz_localize(ET) for d in dates], name="Date")
    return pd.DataFrame(
        {
            "Open": opens,
            "High": [o + 50 for o in opens],
            "Low": [o - 50 for o in opens],
            "Close": [o + 5 for o in opens],
            "Adj Close": [o + 5 for o in opens],
            "Volume": volumes,
            "Dividends": 0.0,
            "Stock Splits": 0.0,
        },
        index=index,
    )


def _setup(monkeypatch, now_et: str, answers: dict, actions: dict | None = None):
    fake = yahoo_fake.install(monkeypatch)
    fake.answers.update(answers)
    fake.actions.update(actions or {})
    import photondata.connectors.yahoo as yahoo_mod

    now = pd.Timestamp(now_et, tz=ET).tz_convert("UTC")
    monkeypatch.setattr(yahoo_mod, "_now_utc", lambda: now)
    return fake


def _download(symbol, start="2026-11-30", end="2026-12-05", adjusted=False):
    from photondata.connectors.yahoo import YahooConnector

    df = YahooConnector().download_bars(symbol, "1d", start, end, adjusted=adjusted)
    assert not df.empty, df.attrs
    return df


def _dates(df) -> list[str]:
    return [str(t.date()) for t in pd.DatetimeIndex(df["time"])]


@pytest.mark.parametrize("symbol", ["ESZ26.CME", "ES=F"])
def test_red_evening_row_after_reopen_is_not_returned(monkeypatch, symbol):
    """20:00 ET 12-03 (01:00 UTC 12-04): the 12-04 session is open; Yahoo's '12-03' row is its partial data."""
    payload = _daily_payload(DATES, last_open=EVENING_OPEN, last_volume=EVENING_VOLUME)
    _setup(monkeypatch, "2026-12-03 20:00", {symbol: payload})
    df = _download(symbol)
    assert "2026-12-03" not in _dates(df), "the still-forming evening session was kept as the 12-03 bar"
    assert EVENING_OPEN not in df["open"].tolist()
    # older rows unchanged
    assert _dates(df) == ["2026-11-30", "2026-12-01", "2026-12-02"]
    expected = payload.iloc[:3]
    assert df["open"].tolist() == expected["Open"].tolist()
    assert df["volume"].tolist() == expected["Volume"].tolist()


def test_twin_afternoon_keeps_up_to_previous_session(monkeypatch):
    """16:30 ET 12-03: the 12-03 session is still open (calendar close 18:00 ET), so its row is not final;
    12-02 closed yesterday evening and the New York date has rolled since, so 12-02 is kept unchanged."""
    payload = _daily_payload(DATES)
    _setup(monkeypatch, "2026-12-03 16:30", {"ESZ26.CME": payload})
    df = _download("ESZ26.CME")
    assert _dates(df) == ["2026-11-30", "2026-12-01", "2026-12-02"]
    assert df["open"].tolist() == payload["Open"].iloc[:3].tolist()


def test_twin_next_morning_keeps_previous_day(monkeypatch):
    """09:00 ET 12-04: the New York date has rolled, Yahoo labels the forming bar 12-04, so 12-03 is kept."""
    payload = _daily_payload([*DATES, "2026-12-04"])
    _setup(monkeypatch, "2026-12-04 09:00", {"ESZ26.CME": payload})
    df = _download("ESZ26.CME")
    assert _dates(df) == DATES
    assert df["open"].tolist() == payload["Open"].iloc[:4].tolist()


def test_twin_saturday_keeps_friday(monkeypatch):
    """Saturday 12-05 noon: no session is open; Friday 12-04 closed and is kept."""
    payload = _daily_payload([*DATES, "2026-12-04"])
    _setup(monkeypatch, "2026-12-05 12:00", {"ESZ26.CME": payload})
    df = _download("ESZ26.CME", end="2026-12-06")
    assert _dates(df) == [*DATES, "2026-12-04"]


def test_twin_friday_evening_keeps_friday(monkeypatch):
    """Friday 12-04 20:00 ET: the weekend has no evening session, so Friday's row is final and kept."""
    payload = _daily_payload([*DATES, "2026-12-04"])
    _setup(monkeypatch, "2026-12-04 20:00", {"ESZ26.CME": payload})
    df = _download("ESZ26.CME", end="2026-12-06")
    assert _dates(df) == [*DATES, "2026-12-04"]


@pytest.mark.parametrize("adjusted", [False, True])
def test_twin_equity_evening_unchanged(monkeypatch, adjusted):
    """Equities use the NYSE calendar: at 20:00 ET 12-03 the 12-03 row is final and kept."""
    payload = _daily_payload(DATES)
    _setup(monkeypatch, "2026-12-03 20:00", {"KO": payload}, {"KO": payload})
    df = _download("KO", adjusted=adjusted)
    assert _dates(df) == DATES


# ── Review 2026-12-04: a held-back evening row is "not final yet", never a symbol failure ──
# HGZ26.CMX at 20:05 ET 12-03 (recorded): no trades after 18:00, so Yahoo's 12-03 row was the real
# closed session. The connector cannot tell that from the payload; it holds the row back until the
# New York date rolls, and the next sync (which re-fetches from the stored end day) picks it up.
HG_ROWS = {  # synthetic bars for a low-volume contract
    "2026-12-01": (5.40, 5.55, 5.35, 5.50, 1800),
    "2026-12-02": (5.50, 5.60, 5.45, 5.55, 1600),
    "2026-12-03": (5.55, 5.65, 5.50, 5.60, 500),
}


def _hg_payload() -> pd.DataFrame:
    index = pd.DatetimeIndex([pd.Timestamp(d).tz_localize(ET) for d in HG_ROWS], name="Date")
    rows = list(HG_ROWS.values())
    return pd.DataFrame(
        {
            "Open": [r[0] for r in rows], "High": [r[1] for r in rows], "Low": [r[2] for r in rows],
            "Close": [r[3] for r in rows], "Adj Close": [r[3] for r in rows],
            "Volume": [float(r[4]) for r in rows], "Dividends": 0.0, "Stock Splits": 0.0,
        },
        index=index,
    )


def test_red_only_deferred_date_is_not_final_not_a_failure(monkeypatch):
    _setup(monkeypatch, "2026-12-03 20:05", {"HGZ26.CMX": _hg_payload()})
    from photondata.connectors.yahoo import YahooConnector

    df = YahooConnector().download_bars("HGZ26.CMX", "1d", "2026-12-03", "2026-12-03", adjusted=False)
    assert df.empty
    assert "HGZ26.CMX" not in (df.attrs.get("_flexdata_failed_symbols") or {}), df.attrs
    assert "2026-12-03" in str(df.attrs.get("flexdata_not_final")), df.attrs


def test_red_core_download_of_deferred_date_is_not_a_failure(tmp_path, monkeypatch):
    from unittest.mock import patch

    from photondata.connectors.yahoo import YahooConnector
    from photondata.core import FlexData

    _setup(monkeypatch, "2026-12-03 20:05", {"HGZ26.CMX": _hg_payload()})
    db = FlexData(str(tmp_path), show_progress=False)
    with patch("photondata.core.get_connector", return_value=YahooConnector()), \
            patch("photondata.core.pd.Timestamp.now", return_value=pd.Timestamp("2026-12-03 20:05", tz=ET)):
        result = db.download("HGZ26.CMX", source="yahoo", timeframe="1d",
                             start="2026-12-03", end="2026-12-03", detailed=True)
    assert result["failed"] == 0, result
    assert not (tmp_path / "yahoo" / "bars" / "1d" / "raw" / "HGZ26.CMX.parquet").exists()


def test_twin_hg_wider_request_keeps_older_rows(monkeypatch):
    _setup(monkeypatch, "2026-12-03 20:05", {"HGZ26.CMX": _hg_payload()})
    df = _download("HGZ26.CMX", start="2026-12-01", end="2026-12-03")
    assert _dates(df) == ["2026-12-01", "2026-12-02"]
    assert df["close"].tolist() == [5.50, 5.55]
    assert "HGZ26.CMX" not in (df.attrs.get("_flexdata_failed_symbols") or {})


def test_twin_hg_next_morning_keeps_the_closed_row(monkeypatch):
    _setup(monkeypatch, "2026-12-04 09:00", {"HGZ26.CMX": _hg_payload()})
    df = _download("HGZ26.CMX", start="2026-12-01", end="2026-12-03")
    assert _dates(df) == list(HG_ROWS)
    assert df["close"].tolist()[-1] == 5.60
