"""Explicit CoinMarketCap historical market-cap sidecar updater."""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests
from photondata.storage import _file_lock, atomic_replace

_HISTORICAL_LISTINGS_URL = (
    "https://pro-api.coinmarketcap.com/v1/cryptocurrency/listings/historical"
)
_CRYPTOCURRENCY_MAP_URL = (
    "https://pro-api.coinmarketcap.com/v1/cryptocurrency/map"
)
_PAGE_SIZE = 5_000
_FIRST_BACKFILL_SUNDAY = date(2025, 10, 5)
_LAST_GENUINE_SEED_DATE = date(2025, 9, 28)
_SIDECAR_COLUMNS = [
    "snapshot_date",
    "binance_contract_id",
    "cmc_id",
    "market_cap_usd",
    "observed_at",
]
_DEFAULT_OVERRIDES_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "coinmarketcap_binance_usdm_overrides.csv"
)


@dataclass(frozen=True)
class MarketCapSyncResult:
    path: Path
    fetched_dates: tuple[date, ...]
    rows: int
    changed: bool


class CoinMarketCapConnector:
    """Read CoinMarketCap historical listing snapshots."""

    def __init__(self, *, session=None, timeout: float = 30.0):
        self._session = session or requests.Session()
        self._timeout = timeout
        self.requests = 0   # historical listing requests sent
        self.credits = 0    # credits of the pages returned (status.credit_count, else 1 per 100 coins, min 1)

    def historical_listings(self, snapshot_date) -> pd.DataFrame:
        api_key = os.environ.get("CMC_API_KEY")
        if not api_key:
            raise RuntimeError("CMC_API_KEY is required in the environment")

        pages = []
        start = 1
        while True:
            self.requests += 1
            response = self._session.get(
                _HISTORICAL_LISTINGS_URL,
                params={
                    "date": snapshot_date.isoformat(),
                    "start": start,
                    "limit": _PAGE_SIZE,
                    "convert": "USD",
                },
                headers={
                    "Accept": "application/json",
                    "X-CMC_PRO_API_KEY": api_key,
                },
                timeout=self._timeout,
            )
            response.raise_for_status()
            payload = response.json()
            status = payload.get("status") or {}
            if status.get("error_code") not in (None, 0):
                raise RuntimeError(
                    f"CoinMarketCap error {status.get('error_code')}: "
                    f"{status.get('error_message') or 'unknown error'}"
                )
            page = self.parse_historical_listings(payload)
            charged = status.get("credit_count")   # CMC reports the page's credits; else its published rule
            self.credits += int(charged) if charged is not None else max(1, math.ceil(len(page) / 100))
            pages.append(page)
            if len(page) < _PAGE_SIZE:
                break
            start += len(page)

        if not pages:
            return self.parse_historical_listings({})
        return pd.concat(pages, ignore_index=True)

    def cryptocurrency_map(self) -> pd.DataFrame:
        """Return active and inactive CMC identities, fully paginated."""
        api_key = os.environ.get("CMC_API_KEY")
        if not api_key:
            raise RuntimeError("CMC_API_KEY is required in the environment")

        pages = []
        start = 1
        while True:
            response = self._session.get(
                _CRYPTOCURRENCY_MAP_URL,
                params={
                    "listing_status": "active,inactive",
                    "start": start,
                    "limit": _PAGE_SIZE,
                    "sort": "id",
                    "aux": "first_historical_data,last_historical_data,status",
                },
                headers={
                    "Accept": "application/json",
                    "X-CMC_PRO_API_KEY": api_key,
                },
                timeout=self._timeout,
            )
            response.raise_for_status()
            payload = response.json()
            status = payload.get("status") or {}
            if status.get("error_code") not in (None, 0):
                raise RuntimeError(
                    f"CoinMarketCap error {status.get('error_code')}: "
                    f"{status.get('error_message') or 'unknown error'}"
                )
            rows = pd.DataFrame(
                [
                    {
                        "cmc_id": int(item["id"]),
                        "symbol": str(item["symbol"]),
                        "first_historical_data": pd.to_datetime(
                            item.get("first_historical_data"), utc=True
                        ),
                        "last_historical_data": pd.to_datetime(
                            item.get("last_historical_data"), utc=True
                        ),
                    }
                    for item in payload.get("data", [])
                ],
                columns=[
                    "cmc_id",
                    "symbol",
                    "first_historical_data",
                    "last_historical_data",
                ],
            )
            pages.append(rows)
            if len(rows) < _PAGE_SIZE:
                break
            start += len(rows)
        if not pages:
            return pd.DataFrame(
                columns=[
                    "cmc_id",
                    "symbol",
                    "first_historical_data",
                    "last_historical_data",
                ]
            )
        return pd.concat(pages, ignore_index=True)

    @staticmethod
    def parse_historical_listings(payload: dict) -> pd.DataFrame:
        rows = []
        for item in payload.get("data", []):
            quote = (item.get("quote") or {}).get("USD") or {}
            cap = pd.to_numeric(quote.get("market_cap"), errors="coerce")
            if not math.isfinite(cap) or cap <= 0:
                cap = float("nan")
            rows.append(
                {
                    "cmc_id": int(item["id"]),
                    "symbol": str(item["symbol"]),
                    "market_cap_usd": cap,
                    "observed_at": pd.to_datetime(
                        quote.get("last_updated"), utc=True
                    ),
                }
            )
        return pd.DataFrame(
            rows,
            columns=["cmc_id", "symbol", "market_cap_usd", "observed_at"],
        )


def _sidecar_path(data_root: Path, exchange: str) -> Path:
    if exchange != "binanceusdm":
        raise ValueError("only exchange='binanceusdm' is supported")
    return (
        data_root
        / "reference"
        / "coinmarketcap"
        / "binance_usdm_market_cap.parquet"
    )


def _empty_sidecar() -> pd.DataFrame:
    return pd.DataFrame(columns=_SIDECAR_COLUMNS)


def _normalise_sidecar(frame: pd.DataFrame) -> pd.DataFrame:
    missing = [column for column in _SIDECAR_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"market-cap sidecar missing columns: {', '.join(missing)}")
    out = frame[_SIDECAR_COLUMNS].copy()
    out["snapshot_date"] = pd.to_datetime(out["snapshot_date"], errors="raise").dt.normalize()
    out["binance_contract_id"] = out["binance_contract_id"].astype(str)
    out["cmc_id"] = pd.to_numeric(out["cmc_id"], errors="coerce").astype("Int64")
    out["market_cap_usd"] = pd.to_numeric(out["market_cap_usd"], errors="coerce")
    out["observed_at"] = pd.to_datetime(out["observed_at"], utc=True, errors="raise")
    invalid_cap = ~out["market_cap_usd"].map(
        lambda value: math.isfinite(value) and value > 0
    )
    if invalid_cap.any():
        raise ValueError("market-cap sidecar contains non-finite or non-positive caps")
    if out["cmc_id"].isna().any() or (out["cmc_id"] <= 0).any():
        raise ValueError("market-cap sidecar contains invalid or missing CMC IDs")
    if out.duplicated(["snapshot_date", "binance_contract_id"]).any():
        raise ValueError("market-cap sidecar contains duplicate snapshot/contract keys")
    return out.sort_values(
        ["snapshot_date", "binance_contract_id"]
    ).reset_index(drop=True)


def _seed_history(path: Path) -> pd.DataFrame:
    seed = pd.read_csv(path, usecols=["date", "symbol", "market_cap"])
    seed["date"] = pd.to_datetime(seed["date"], errors="raise")
    caps = pd.to_numeric(seed["market_cap"], errors="coerce")
    valid_cap = caps.map(lambda value: math.isfinite(value) and value > 0)
    seed = seed[
        (seed["date"].dt.date <= _LAST_GENUINE_SEED_DATE)
        & (seed["date"].dt.weekday == 6)
        & valid_cap
    ].copy()
    observed = seed["date"].dt.tz_localize("UTC") + pd.Timedelta(
        hours=23, minutes=59, seconds=59
    )
    out = pd.DataFrame(
        {
            "snapshot_date": seed["date"],
            "binance_contract_id": seed["symbol"].astype(str),
            "cmc_id": pd.Series(pd.NA, index=seed.index, dtype="Int64"),
            "market_cap_usd": caps.loc[seed.index],
            "observed_at": observed,
        }
    )
    if out.duplicated(["snapshot_date", "binance_contract_id"]).any():
        raise ValueError("market-cap sidecar contains duplicate snapshot/contract keys")
    return out.sort_values(
        ["snapshot_date", "binance_contract_id"]
    ).reset_index(drop=True)


def _completed_sundays(as_of: pd.Timestamp) -> list[date]:
    today = as_of.tz_convert("UTC").date() if as_of.tzinfo else as_of.date()
    days_back = (today.weekday() + 1) % 7 or 7
    latest = today - timedelta(days=days_back)
    if latest < _FIRST_BACKFILL_SUNDAY:
        return []
    count = ((latest - _FIRST_BACKFILL_SUNDAY).days // 7) + 1
    return [
        _FIRST_BACKFILL_SUNDAY + timedelta(days=7 * offset)
        for offset in range(count)
    ]


def _map_snapshot(
    snapshot_date: date,
    listings: pd.DataFrame,
    contract_ids: Iterable[str],
    quote: str,
    overrides: pd.DataFrame,
) -> pd.DataFrame:
    by_symbol = {
        symbol: group.iloc[0]
        for symbol, group in listings.groupby("symbol", sort=False)
        if len(group) == 1
    }
    override_by_contract = overrides.set_index("binance_contract_id").to_dict("index")
    rows = []
    for contract_id in sorted(set(contract_ids)):
        item = _resolve_listing(
            contract_id, listings, quote, by_symbol, override_by_contract
        )
        if item is None:
            continue
        cap = item["market_cap_usd"]
        if not math.isfinite(cap) or cap <= 0:
            continue
        rows.append(
            {
                "snapshot_date": pd.Timestamp(snapshot_date),
                "binance_contract_id": contract_id,
                "cmc_id": item["cmc_id"],
                "market_cap_usd": cap,
                "observed_at": item["observed_at"],
            }
        )
    return pd.DataFrame(rows, columns=_SIDECAR_COLUMNS)


def _resolve_listing(
    contract_id: str,
    listings: pd.DataFrame,
    quote: str,
    by_symbol: dict,
    override_by_contract: dict,
):
    if not contract_id.endswith(quote):
        return None
    override = override_by_contract.get(contract_id)
    underlying = (
        override["underlying_symbol"]
        if override is not None
        else contract_id[: -len(quote)]
    )
    if override is None or pd.isna(override["cmc_id"]):
        return by_symbol.get(underlying)
    candidates = listings[
        (listings["symbol"] == underlying)
        & (listings["cmc_id"] == int(override["cmc_id"]))
    ]
    return candidates.iloc[0] if len(candidates) == 1 else None


def _attach_seed_cmc_ids(
    seed: pd.DataFrame,
    identity_map: pd.DataFrame,
    quote: str,
    overrides: pd.DataFrame,
) -> pd.DataFrame:
    by_symbol = {
        symbol: group for symbol, group in identity_map.groupby("symbol", sort=False)
    }
    by_id = identity_map.set_index("cmc_id", drop=False)
    override_by_contract = overrides.set_index("binance_contract_id").to_dict("index")
    mapped_ids = []
    for row in seed.itertuples(index=False):
        contract_id = row.binance_contract_id
        if not contract_id.endswith(quote):
            mapped_ids.append(pd.NA)
            continue
        override = override_by_contract.get(contract_id)
        if override is not None and pd.notna(override["cmc_id"]):
            candidates = by_id.loc[[int(override["cmc_id"])]] if int(
                override["cmc_id"]
            ) in by_id.index else identity_map.iloc[0:0]
        else:
            underlying = (
                override["underlying_symbol"]
                if override is not None
                else contract_id[: -len(quote)]
            )
            candidates = by_symbol.get(underlying, identity_map.iloc[0:0])
        snapshot = pd.Timestamp(row.snapshot_date, tz="UTC")
        active_on_date = candidates[
            (candidates["first_historical_data"].isna()
             | (candidates["first_historical_data"] <= snapshot))
            & (candidates["last_historical_data"].isna()
               | (candidates["last_historical_data"] >= snapshot))
        ]
        if len(active_on_date) == 1:
            mapped_ids.append(int(active_on_date.iloc[0]["cmc_id"]))
        else:
            mapped_ids.append(pd.NA)
    mapped = seed.copy()
    mapped["cmc_id"] = pd.Series(mapped_ids, dtype="Int64")
    mapped = mapped[mapped["cmc_id"].notna()].copy()
    return _normalise_sidecar(mapped)


def _load_overrides(path: Path) -> pd.DataFrame:
    overrides = pd.read_csv(
        path,
        dtype={"binance_contract_id": str, "underlying_symbol": str},
    )
    required = {"binance_contract_id", "underlying_symbol", "cmc_id"}
    if set(overrides.columns) != required:
        raise ValueError("CMC override CSV has an invalid schema")
    if overrides["binance_contract_id"].duplicated().any():
        raise ValueError("CMC override CSV contains duplicate contract IDs")
    overrides["cmc_id"] = pd.to_numeric(overrides["cmc_id"], errors="coerce").astype(
        "Int64"
    )
    return overrides


def _write_sidecar_atomic(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_replace(path) as temporary:
        frame.to_parquet(temporary, compression="zstd", index=False)
        _normalise_sidecar(pd.read_parquet(temporary))


def _active_contract_ids(exchange: str, quote: str) -> list[str]:
    import ccxt

    client = getattr(ccxt, exchange)(
        {"enableRateLimit": True, "options": {"defaultType": "swap"}}
    )
    markets = client.load_markets()
    return sorted(
        {
            str(market["id"])
            for market in markets.values()
            if market.get("active", True)
            and market.get("swap")
            and market.get("linear")
            and market.get("quote") == quote
            and market.get("settle") == quote
        }
    )


def _is_entitlement_error(exc: Exception) -> bool:
    response = getattr(exc, "response", None)
    if response is not None and getattr(response, "status_code", None) in (401, 403):
        return True
    message = str(exc).lower()
    return "entitlement" in message or "plan" in message


def sync_crypto_market_cap(
    *,
    exchange: str = "binanceusdm",
    quote: str = "USDT",
    data_root=None,
    seed_from=None,
    connector=None,
    contract_ids=None,
    as_of=None,
    overrides_path=None,
) -> MarketCapSyncResult:
    """Incrementally maintain the explicit Binance USD-M CMC sidecar."""
    if quote != "USDT":
        raise ValueError("only quote='USDT' is supported")
    root = Path(
        data_root
        or os.environ.get("FLEXDATA_PATH")
        or Path.home() / "data" / "flexdata"
    ).expanduser()
    path = _sidecar_path(root, exchange)
    existed = path.exists()
    seed_pending = not existed and seed_from is not None
    if existed:
        existing = _normalise_sidecar(pd.read_parquet(path))
    elif seed_from is not None:
        existing = _seed_history(Path(seed_from).expanduser())
    else:
        existing = _empty_sidecar()

    now = pd.Timestamp.now(tz="UTC") if as_of is None else pd.Timestamp(as_of)
    expected = _completed_sundays(now)
    present = set(pd.to_datetime(existing.get("snapshot_date", [])).dt.date)
    missing_dates = [snapshot_date for snapshot_date in expected if snapshot_date not in present]
    if not missing_dates:
        if seed_pending:
            raise RuntimeError(
                "legacy market-cap seed requires an entitled 2025-10-05 "
                "historical snapshot to attach exact CMC IDs"
            )
        return MarketCapSyncResult(path, (), len(existing), False)

    if contract_ids is None:
        contract_ids = _active_contract_ids(exchange, quote)
    connector = connector or CoinMarketCapConnector()
    overrides = _load_overrides(
        Path(overrides_path) if overrides_path is not None else _DEFAULT_OVERRIDES_PATH
    )
    additions = []
    for position, snapshot_date in enumerate(missing_dates):
        try:
            listings = connector.historical_listings(snapshot_date)
        except Exception as exc:
            if not existed and position == 0 and _is_entitlement_error(exc):
                raise RuntimeError(
                    "CoinMarketCap historical entitlement probe failed for "
                    f"{snapshot_date.isoformat()}; verify CMC_API_KEY and that its "
                    "plan covers the required history"
                ) from exc
            raise
        if seed_pending and position == 0:
            identity_map = connector.cryptocurrency_map()
            existing = _attach_seed_cmc_ids(
                existing, identity_map, quote, overrides
            )
        additions.append(
            _map_snapshot(snapshot_date, listings, contract_ids, quote, overrides)
        )
    with _file_lock(root / "reference" / "coinmarketcap", path):
        # Another process may have written the sidecar since it was read above; merge onto the file on disk.
        current = _normalise_sidecar(pd.read_parquet(path)) if path.exists() else existing
        present_dates = set(pd.to_datetime(current["snapshot_date"]).dt.date)
        new_additions = [
            addition
            for snapshot_date, addition in zip(missing_dates, additions)
            if snapshot_date not in present_dates
        ]
        if not new_additions:
            return MarketCapSyncResult(path, (), len(current), False)
        combined = pd.concat([current, *new_additions], ignore_index=True)
        combined = _normalise_sidecar(combined)
        _write_sidecar_atomic(path, combined)
    return MarketCapSyncResult(path, tuple(missing_dates), len(combined), True)
