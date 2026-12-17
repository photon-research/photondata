"""Databento connector — futures, equities, and reference data.

High-level invariants / gotchas:
- Futures 1m uses Databento continuous symbology with `stype_out="instrument_id"`.
- Contract names are resolved separately via symbology API (`instrument_id` -> `raw_symbol`).
- Symbology resolution is best-effort: failures return partial mappings (no hard raise).
- Databento end bounds are exclusive; this connector translates date-only ends.
"""
import logging
import os
import time
from typing import Optional
import pandas as pd
from photondata.connectors.base import BaseConnector, us_equity_session_bars
from photondata.connectors.base import (
    equity_timestamp_bound_utc,
    exclusive_provider_end,
    is_date_only_bound,
)
from photondata.config import get_secret
from photondata.sessions import (
    DATABENTO_DATASET, FUTURES_SYMBOL_MAP,
    resolve_db_symbol, root_from_db_symbol,
)

log = logging.getLogger("flexdata")


def _equity_range_bounds(start, end) -> tuple[str, str]:
    def _bound(value, *, is_end: bool) -> str:
        if is_date_only_bound(value):
            if is_end:
                return exclusive_provider_end(value)
            return pd.Timestamp(value).date().isoformat()
        return equity_timestamp_bound_utc(value).isoformat()

    return _bound(start, is_end=False), _bound(end, is_end=True)


def _import_databento():
    try:
        import databento as db
        return db
    except ImportError:
        raise ImportError(
            "Databento SDK is required for futures data. Install with: pip install databento"
        )


class DatabentoConnector(BaseConnector):
    def __init__(self, api_key: Optional[str] = None, dataset: str = DATABENTO_DATASET):
        self.api_key = (
            api_key
            or os.environ.get("DATABENTO_API_KEY")
            or get_secret("databento_api_key", "DATABENTO_API_KEY")
        )
        self.dataset = dataset
        if not self.api_key:
            log.warning("DATABENTO_API_KEY is not set; DatabentoConnector calls will fail.")

    _has_reference: bool | None = None

    def download_1min(self, tickers: list[str], start: str, end: str) -> pd.DataFrame:
        """Download 1m OHLCV with instrument_id for roll detection.
        Returns: time(UTC tz-naive), symbol(root), open, high, low, close, volume, instrument_id
        """
        db = _import_databento()
        hist = db.Historical(key=self.api_key)
        db_symbols = [resolve_db_symbol(t) for t in tickers]
        ticker_map = {resolve_db_symbol(t): t.upper() for t in tickers}
        data = hist.timeseries.get_range(
            schema="ohlcv-1m",
            dataset=self.dataset,
            stype_in="continuous",
            stype_out="instrument_id",
            symbols=db_symbols,
            start=start,
            end=end,
        )
        df = data.to_df().reset_index()
        if df.empty:
            return pd.DataFrame()
        return self._normalize(df, ticker_map)

    def download_contract_1min(self, contract: str, start: str, end: str) -> pd.DataFrame:
        """Download 1m OHLCV for ONE listed futures contract (raw_symbol, e.g. MNQH7), end exclusive.
        Returns: time(UTC tz-naive), open, high, low, close, volume, contract
        """
        db = _import_databento()
        hist = db.Historical(key=self.api_key)
        data = hist.timeseries.get_range(
            schema="ohlcv-1m",
            dataset=self.dataset,
            stype_in="raw_symbol",
            symbols=[contract],
            start=start,
            end=end,
        )
        df = data.to_df().reset_index()
        if df.empty:
            return pd.DataFrame(columns=["time", "open", "high", "low", "close", "volume", "contract"])
        out = pd.DataFrame({"time": pd.to_datetime(df["ts_event"], utc=True).dt.tz_convert(None)})
        for col in ("open", "high", "low", "close", "volume"):
            out[col] = pd.to_numeric(df[col], errors="coerce")
        out["contract"] = contract
        return out.sort_values("time").reset_index(drop=True)

    def _normalize(self, df: pd.DataFrame, ticker_map: dict) -> pd.DataFrame:
        """Convert Databento response to flexdata schema."""
        out = pd.DataFrame()
        out["time"] = pd.to_datetime(df["ts_event"], utc=True).dt.tz_convert(None)
        # Map symbol column back to root ticker
        if "symbol" in df.columns:
            out["symbol"] = df["symbol"].map(lambda s: ticker_map.get(s, root_from_db_symbol(s)))
        else:
            # Single symbol case
            root = list(ticker_map.values())[0] if ticker_map else "UNKNOWN"
            out["symbol"] = root
        for col in ("open", "high", "low", "close", "volume"):
            out[col] = pd.to_numeric(df[col], errors="coerce")
        if "instrument_id" in df.columns:
            out["instrument_id"] = df["instrument_id"]
        return out.sort_values("time").reset_index(drop=True)

    def resolve_instrument_ids(self, instrument_ids: list[int], reference_date: str,
                               *, batch_size: int = 100,
                               max_retries: int = 3) -> dict[int, str]:
        """Resolve numeric instrument_id values to Databento raw_symbol tickers.

        Returns a partial mapping on failures; unresolved IDs are simply omitted.
        """
        if not instrument_ids:
            return {}
        ids = []
        for iid in instrument_ids:
            try:
                iv = int(iid)
            except (TypeError, ValueError):
                continue
            if iv > 0:
                ids.append(iv)
        if not ids:
            return {}
        ids = sorted(set(ids))
        db = _import_databento()
        hist = db.Historical(key=self.api_key)
        next_day = str((pd.Timestamp(reference_date) + pd.Timedelta(days=1)).date())
        mapping: dict[int, str] = {}
        for i in range(0, len(ids), batch_size):
            batch = ids[i:i + batch_size]
            for attempt in range(1, max_retries + 1):
                try:
                    result = hist.symbology.resolve(
                        dataset=self.dataset,
                        symbols=batch,
                        stype_in="instrument_id",
                        stype_out="raw_symbol",
                        start_date=reference_date,
                        end_date=next_day,
                    )
                    payload = result.get("result", {}) if isinstance(result, dict) else {}
                    for iid_str, entries in payload.items():
                        if not entries:
                            continue
                        symbol = entries[0].get("s")
                        if symbol:
                            mapping[int(iid_str)] = symbol
                    break
                except Exception as exc:
                    if attempt == max_retries:
                        log.warning(
                            "Symbology resolve failed for batch %d-%d after %d attempts: %s",
                            i, i + len(batch), max_retries, exc,
                        )
                        break
                    wait = min(15 * attempt, 60)
                    log.warning(
                        "Symbology resolve batch %d-%d attempt %d/%d failed (%s); retrying in %ds",
                        i, i + len(batch), attempt, max_retries, exc, wait,
                    )
                    time.sleep(wait)
        return mapping

    # ── equities ──────────────────────────────────────────────────────
    def download_equities_bars(self, tickers: list[str], start: str, end: str,
                               *, schema: str = "ohlcv-1m",
                               dataset: str = "XNAS.ITCH") -> pd.DataFrame:
        """Download OHLCV bars for equities. Uses raw_symbol symbology.
        Note: Databento uses exclusive end; date-only FlexData ends include that date.
        """
        db = _import_databento()
        hist = db.Historical(key=self.api_key)
        start_inclusive, end_exclusive = _equity_range_bounds(start, end)
        data = hist.timeseries.get_range(
            schema=schema,
            dataset=dataset,
            stype_in="raw_symbol",
            symbols=[t.upper() for t in tickers],
            start=start_inclusive,
            end=end_exclusive,
        )
        df = data.to_df().reset_index()
        if df.empty:
            return pd.DataFrame()
        return self._normalize_equities(df, schema=schema)

    def _normalize_equities(self, df: pd.DataFrame, schema: str = "ohlcv-1m") -> pd.DataFrame:
        """Convert Databento equities response to flexdata schema."""
        out = pd.DataFrame()
        ts = pd.to_datetime(df["ts_event"], utc=True).dt.tz_convert(None)
        is_daily = "1d" in schema or "1D" in schema
        out["time"] = ts.dt.normalize() if is_daily else ts
        out["symbol"] = df["symbol"].str.upper() if "symbol" in df.columns else "UNKNOWN"
        for col in ("open", "high", "low", "close", "volume"):
            out[col] = pd.to_numeric(df[col], errors="coerce")
        if not is_daily:
            out = us_equity_session_bars(out)
        return out.sort_values("time").reset_index(drop=True)

    # ── BBO (microstructure) ────────────────────────────────────────
    def download_bbo(self, tickers: list[str], start: str, end: str,
                     *, dataset: str = "XNAS.ITCH") -> pd.DataFrame:
        """Download BBO-1m microstructure data for equities."""
        db = _import_databento()
        hist = db.Historical(key=self.api_key)
        start_inclusive, end_exclusive = _equity_range_bounds(start, end)
        data = hist.timeseries.get_range(
            schema="bbo-1m",
            dataset=dataset,
            stype_in="raw_symbol",
            symbols=[t.upper() for t in tickers],
            start=start_inclusive,
            end=end_exclusive,
        )
        df = data.to_df().reset_index()
        if df.empty:
            return pd.DataFrame()
        return self._normalize_bbo(df)

    def _normalize_bbo(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert Databento BBO-1m response to flexdata enhanced schema."""
        out = pd.DataFrame()
        out["time"] = pd.to_datetime(df["ts_event"], utc=True).dt.tz_convert(None)
        out["symbol"] = df["symbol"].str.upper() if "symbol" in df.columns else "UNKNOWN"
        out["bid_px"] = pd.to_numeric(df["bid_px_00"], errors="coerce")
        out["ask_px"] = pd.to_numeric(df["ask_px_00"], errors="coerce")
        out["bid_sz"] = pd.to_numeric(df["bid_sz_00"], errors="coerce")
        out["ask_sz"] = pd.to_numeric(df["ask_sz_00"], errors="coerce")
        out["bid_ct"] = pd.to_numeric(df["bid_ct_00"], errors="coerce")
        out["ask_ct"] = pd.to_numeric(df["ask_ct_00"], errors="coerce")
        out["spread"] = out["ask_px"] - out["bid_px"]
        out["mid"] = (out["bid_px"] + out["ask_px"]) / 2
        out["spread_bps"] = (out["spread"] / out["mid"].replace(0, pd.NA)) * 10_000
        return out.sort_values("time").reset_index(drop=True)

    # BaseConnector interface (not used for futures lifecycle, but satisfies ABC)
    def download_bars(self, symbol: str, timeframe: str,
                      start: str, end: str, adjusted: bool) -> pd.DataFrame:
        if timeframe not in ("1m", "1min"):
            raise ValueError(f"DatabentoConnector only supports 1m timeframe, got {timeframe!r}")
        return self.download_1min([symbol], start, exclusive_provider_end(end))

    def list_symbols(self, market: str = "futures", type: str = "FUT") -> list[dict]:
        return [{"ticker": t} for t in sorted(FUTURES_SYMBOL_MAP.keys())]

    def has_reference_api(self) -> bool:
        """Check if current API key has Reference Data access (cached)."""
        if self._has_reference is not None:
            return self._has_reference
        if not self.api_key:
            self._has_reference = False
            return False
        try:
            db = _import_databento()
            ref = db.Reference(key=self.api_key)
            ref.adjustment_factors.get_range(
                start="2024-01-02", end="2024-01-03",
                symbols="AAPL", stype_in="raw_symbol",
            )
            self._has_reference = True
        except Exception:
            self._has_reference = False
        return self._has_reference

    def download_adjustment_factors(self, tickers: list[str], start: str, end: str,
                                    *, event_types: list[str] | None = None,
                                    countries: list[str] | None = None) -> pd.DataFrame:
        """Fetch adjustment factors from Databento Reference API.
        Returns normalized DataFrame: time, symbol, event, factor, status, detail, dividend, div_frequency.
        If event_types is provided, client-side filters to those event types after fetching.
        """
        db = _import_databento()
        ref = db.Reference(key=self.api_key)
        kwargs: dict = {
            "start": start,
            "end": end,
            "symbols": [t.upper() for t in tickers],
            "stype_in": "raw_symbol",
        }
        if countries:
            kwargs["countries"] = countries
        df = ref.adjustment_factors.get_range(**kwargs)
        if df.empty:
            return pd.DataFrame()
        result = self._normalize_adjustment_factors(df)
        if event_types and not result.empty:
            result = result[result["event"].isin(event_types)].reset_index(drop=True)
        return result

    def _normalize_adjustment_factors(self, df: pd.DataFrame) -> pd.DataFrame:
        """Normalize Databento adjustment factors response to flexdata schema.
        Maps SDK columns to canonical: time, symbol, event, factor, status, detail, dividend, div_frequency.
        SDK get_range sets ex_date as the index; optional legacy shapes may use date/ex_date columns.
        """
        flat = df.reset_index() if isinstance(df.index, pd.DatetimeIndex) else df.copy()
        out = pd.DataFrame()
        n = len(flat)
        date_col = next((c for c in ("ex_date", "date", "effective_date") if c in flat.columns), None)
        if date_col:
            out["time"] = pd.to_datetime(flat[date_col], utc=False).dt.normalize()
        else:
            out["time"] = pd.Series([pd.NaT] * n, dtype="datetime64[ns]")
        sym_col = next((c for c in ("raw_symbol", "symbol") if c in flat.columns), None)
        if sym_col:
            out["symbol"] = flat[sym_col].astype(str).str.upper()
        else:
            out["symbol"] = "UNKNOWN"
        evt_col = next((c for c in ("event_type", "event") if c in flat.columns), None)
        out["event"] = flat[evt_col].astype(str) if evt_col else "UNKNOWN"
        fac_col = next((c for c in ("adj_factor", "factor") if c in flat.columns), None)
        out["factor"] = pd.to_numeric(flat[fac_col], errors="coerce") if fac_col else 1.0
        if "status" in flat.columns:
            out["status"] = flat["status"].astype(str)
        else:
            out["status"] = pd.Series(["A"] * n, dtype=str)
        out["detail"] = flat["detail"].astype(str) if "detail" in flat.columns else pd.Series([pd.NA] * n, dtype=object)
        amt_col = next((c for c in ("gross_amount", "gross_dividend") if c in flat.columns), None)
        out["dividend"] = pd.to_numeric(flat[amt_col], errors="coerce") if amt_col else pd.Series([pd.NA] * n, dtype=float)
        if "frequency" in flat.columns:
            out["div_frequency"] = flat["frequency"].astype(str)
        elif "div_frequency" in flat.columns:
            out["div_frequency"] = flat["div_frequency"].astype(str)
        else:
            out["div_frequency"] = pd.Series([pd.NA] * n, dtype=object)
        return out.sort_values("time").reset_index(drop=True)

    def download_corporate_actions(self, tickers: list[str], start: str, end: str,
                                   *, event_types: list[str] | None = None,
                                   countries: list[str] | None = None) -> pd.DataFrame:
        """Fetch corporate actions from Databento Reference API.
        Returns normalized DataFrame with canonical columns.
        """
        db = _import_databento()
        ref = db.Reference(key=self.api_key)
        kwargs: dict = {
            "start": start, "end": end,
            "symbols": [t.upper() for t in tickers],
            "stype_in": "raw_symbol", "flatten": True,
        }
        if event_types:
            kwargs["events"] = event_types
        if countries:
            kwargs["countries"] = countries
        df = ref.corporate_actions.get_range(**kwargs)
        if df.empty:
            return pd.DataFrame()
        return self._normalize_corporate_actions(df)

    def _normalize_corporate_actions(self, df: pd.DataFrame) -> pd.DataFrame:
        """Normalize Databento corporate actions to flexdata schema."""
        flat = df.reset_index() if isinstance(df.index, pd.DatetimeIndex) else df.copy()
        n = len(flat)
        out = pd.DataFrame()
        date_col = next((c for c in ("event_date", "ex_date", "effective_date") if c in flat.columns), None)
        if date_col:
            out["time"] = pd.to_datetime(flat[date_col]).dt.normalize()
        else:
            out["time"] = pd.Series([pd.NaT] * n, dtype="datetime64[ns]")
        sym_col = next((c for c in ("raw_symbol", "symbol") if c in flat.columns), None)
        out["symbol"] = flat[sym_col].astype(str).str.upper() if sym_col else "UNKNOWN"
        evt_col = next((c for c in ("event_type", "event") if c in flat.columns), None)
        out["event"] = flat[evt_col].astype(str) if evt_col else "UNKNOWN"
        out["event_subtype"] = (
            flat["event_subtype"].astype(str) if "event_subtype" in flat.columns
            else pd.Series([pd.NA] * n, dtype=object)
        )
        for col in ("ratio_old", "ratio_new"):
            out[col] = (
                pd.to_numeric(flat[col], errors="coerce") if col in flat.columns
                else pd.Series([pd.NA] * n, dtype=float)
            )
        for dt_col, out_col in [("record_date", "record_date"), ("payment_date", "payment_date")]:
            out[out_col] = (
                pd.to_datetime(flat[dt_col], errors="coerce") if dt_col in flat.columns
                else pd.Series([pd.NaT] * n, dtype="datetime64[ns]")
            )
        out["detail"] = (
            flat["detail"].astype(str) if "detail" in flat.columns
            else pd.Series([pd.NA] * n, dtype=object)
        )
        out["mandatory"] = (
            flat["mand_volu_flag"].astype(bool) if "mand_volu_flag" in flat.columns
            else True
        )
        return out.sort_values("time").reset_index(drop=True)

    def list_equities_symbols(self, *, active_only: bool = True,
                              countries: list[str] | None = None) -> list[dict]:
        """Fetch security master from Databento Reference API.
        Returns list[dict] with at minimum {"ticker": str}, plus metadata.
        """
        db = _import_databento()
        ref = db.Reference(key=self.api_key)
        kwargs: dict = {"stype_in": "raw_symbol"}
        if countries:
            kwargs["countries"] = countries
        df = ref.security_master.get_last(**kwargs)
        if df.empty:
            return []
        flat = df.reset_index() if isinstance(df.index, pd.DatetimeIndex) else df.copy()
        return self._normalize_security_master(flat, active_only=active_only)

    def _normalize_security_master(self, df: pd.DataFrame, active_only: bool = True) -> list[dict]:
        """Normalize security master DataFrame to list of dicts matching Polygon schema."""
        sym_col = next((c for c in ("raw_symbol", "symbol") if c in df.columns), None)
        if not sym_col:
            return []
        records = []
        for _, row in df.iterrows():
            ticker = str(row.get(sym_col, "")).upper()
            if not ticker:
                continue
            status = str(row.get("listing_status", "")).lower()
            active = status in ("listed", "active", "")
            if active_only and not active:
                continue
            rec = {"ticker": ticker, "active": active}
            mapping = {
                "security_description": "name", "issuer_name": "name",
                "isin": "isin", "us_code": "cusip", "figi": "composite_figi",
                "gics": "gics", "sic": "sic", "naics": "naics",
                "primary_exchange": "primary_exchange",
                "shares_outstanding": "share_class_shares_outstanding",
                "trading_currency": "currency_name", "cik": "cik",
                "listing_date": "list_date",
            }
            for src, dst in mapping.items():
                if src in row.index and pd.notna(row[src]):
                    rec[dst] = row[src]
            records.append(rec)
        return records

    def fetch_equities_details(self, symbol: str, *, date: str | None = None) -> dict:
        """Fetch security master details for a single symbol.
        Returns dict matching Polygon's fetch_ticker_details schema where possible.
        """
        db = _import_databento()
        ref = db.Reference(key=self.api_key)
        sym = symbol.upper()
        if date:
            df = ref.security_master.get_range(
                start=date, end=date, symbols=sym, stype_in="raw_symbol")
        else:
            df = ref.security_master.get_last(symbols=sym, stype_in="raw_symbol")
        if df.empty:
            return {}
        flat = df.reset_index() if isinstance(df.index, pd.DatetimeIndex) else df.copy()
        records = self._normalize_security_master(flat, active_only=False)
        return records[0] if records else {}
