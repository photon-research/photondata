from __future__ import annotations

import math
from types import SimpleNamespace

import pandas as pd
import pytest
import requests


def test_historical_listings_parses_ids_symbols_caps_and_observation_times():
    from photondata.connectors.coinmarketcap import CoinMarketCapConnector

    payload = {
        "data": [
            {
                "id": 1,
                "symbol": "BTC",
                "quote": {
                    "USD": {
                        "market_cap": 123.5,
                        "last_updated": "2025-10-05T23:59:00.000Z",
                    }
                },
            },
            {
                "id": 2,
                "symbol": "BAD",
                "quote": {
                    "USD": {
                        "market_cap": 0,
                        "last_updated": "2025-10-05T23:58:00.000Z",
                    }
                },
            },
        ],
        "status": {"error_code": 0, "error_message": ""},
    }

    rows = CoinMarketCapConnector.parse_historical_listings(payload)

    assert rows.loc[0, "cmc_id"] == 1
    assert rows.loc[0, "symbol"] == "BTC"
    assert rows.loc[0, "market_cap_usd"] == 123.5
    assert rows.loc[0, "observed_at"] == pd.Timestamp(
        "2025-10-05T23:59:00Z"
    )
    assert math.isnan(rows.loc[1, "market_cap_usd"])


def test_historical_listings_pages_until_the_snapshot_is_exhausted(monkeypatch):
    from photondata.connectors.coinmarketcap import CoinMarketCapConnector

    class Response:
        def __init__(self, payload):
            self.payload = payload

        def raise_for_status(self):
            return None

        def json(self):
            return self.payload

    class Session:
        def __init__(self):
            self.calls = []

        def get(self, url, *, params, headers, timeout):
            self.calls.append((url, params, headers, timeout))
            count = 5_000 if params["start"] == 1 else 1
            data = [
                {
                    "id": params["start"] + offset,
                    "symbol": f"C{params['start'] + offset}",
                    "quote": {
                        "USD": {
                            "market_cap": 1.0,
                            "last_updated": "2025-10-05T23:59:00Z",
                        }
                    },
                }
                for offset in range(count)
            ]
            return Response(
                {"data": data, "status": {"error_code": 0, "error_message": ""}}
            )

    monkeypatch.setenv("CMC_API_KEY", "secret-from-env")
    session = Session()
    rows = CoinMarketCapConnector(session=session).historical_listings(
        pd.Timestamp("2025-10-05").date()
    )

    assert len(rows) == 5_001
    assert [call[1]["start"] for call in session.calls] == [1, 5_001]
    assert all(call[1]["limit"] == 5_000 for call in session.calls)
    assert all(call[2]["X-CMC_PRO_API_KEY"] == "secret-from-env" for call in session.calls)


def test_seed_identity_map_includes_inactive_assets_and_pages_fully(monkeypatch):
    from photondata.connectors.coinmarketcap import CoinMarketCapConnector

    class Response:
        def __init__(self, payload):
            self.payload = payload

        def raise_for_status(self):
            return None

        def json(self):
            return self.payload

    class Session:
        def __init__(self):
            self.calls = []

        def get(self, url, *, params, headers, timeout):
            self.calls.append((url, params, headers, timeout))
            count = 5_000 if params["start"] == 1 else 1
            return Response(
                {
                    "data": [
                        {
                            "id": params["start"] + offset,
                            "symbol": f"C{params['start'] + offset}",
                            "first_historical_data": "2019-01-01T00:00:00Z",
                            "last_historical_data": "2025-01-01T00:00:00Z",
                        }
                        for offset in range(count)
                    ],
                    "status": {"error_code": 0, "error_message": ""},
                }
            )

    monkeypatch.setenv("CMC_API_KEY", "secret-from-env")
    session = Session()
    identities = CoinMarketCapConnector(session=session).cryptocurrency_map()

    assert len(identities) == 5_001
    assert [call[1]["start"] for call in session.calls] == [1, 5_001]
    assert all(
        call[1]["listing_status"] == "active,inactive" for call in session.calls
    )
    assert identities.loc[0, "first_historical_data"] == pd.Timestamp(
        "2019-01-01T00:00:00Z"
    )


def test_first_sync_seeds_genuine_sundays_and_fetches_the_first_missing_sunday(
    tmp_path,
):
    from photondata.connectors.coinmarketcap import sync_crypto_market_cap

    seed = tmp_path / "legacy.csv"
    pd.DataFrame(
        [
            {"date": "2024-09-08", "symbol": "BTCUSDT", "market_cap": 100.0},
            {"date": "2024-09-08", "symbol": "MATICUSDT", "market_cap": 80.0},
            {"date": "2025-09-28", "symbol": "BTCUSDT", "market_cap": 100.0},
            {"date": "2025-09-28", "symbol": "OLDUSDT", "market_cap": 20.0},
            {"date": "2025-09-29", "symbol": "BTCUSDT", "market_cap": 100.0},
            {"date": "2025-10-05", "symbol": "BTCUSDT", "market_cap": 100.0},
        ]
    ).to_csv(seed, index=False)

    class Connector:
        def __init__(self):
            self.dates = []

        def historical_listings(self, snapshot_date):
            self.dates.append(snapshot_date)
            return pd.DataFrame(
                [
                    {
                        "cmc_id": 1,
                        "symbol": "BTC",
                        "market_cap_usd": 110.0,
                        "observed_at": pd.Timestamp("2025-10-05T23:59:00Z"),
                    }
                ]
            )

        def cryptocurrency_map(self):
            return pd.DataFrame(
                [
                    {
                        "cmc_id": 1,
                        "symbol": "BTC",
                        "first_historical_data": pd.Timestamp("2013-04-28T00:00:00Z"),
                        "last_historical_data": pd.Timestamp("2026-08-14T00:00:00Z"),
                    },
                    {
                        "cmc_id": 3890,
                        "symbol": "MATIC",
                        "first_historical_data": pd.Timestamp("2019-04-28T00:00:00Z"),
                        "last_historical_data": pd.Timestamp("2024-09-11T00:00:00Z"),
                    },
                ]
            )

    connector = Connector()
    result = sync_crypto_market_cap(
        data_root=tmp_path / "flexdata",
        seed_from=seed,
        connector=connector,
        contract_ids=["BTCUSDT"],
        as_of=pd.Timestamp("2025-10-06T12:00:00Z"),
    )

    path = (
        tmp_path
        / "flexdata"
        / "reference"
        / "coinmarketcap"
        / "binance_usdm_market_cap.parquet"
    )
    assert result.path == path
    assert connector.dates == [pd.Timestamp("2025-10-05").date()]
    actual = pd.read_parquet(path)
    assert list(actual.columns) == [
        "snapshot_date",
        "binance_contract_id",
        "cmc_id",
        "market_cap_usd",
        "observed_at",
    ]
    assert actual[["snapshot_date", "binance_contract_id"]].to_dict("records") == [
        {
            "snapshot_date": pd.Timestamp("2024-09-08"),
            "binance_contract_id": "BTCUSDT",
        },
        {
            "snapshot_date": pd.Timestamp("2024-09-08"),
            "binance_contract_id": "MATICUSDT",
        },
        {
            "snapshot_date": pd.Timestamp("2025-09-28"),
            "binance_contract_id": "BTCUSDT",
        },
        {
            "snapshot_date": pd.Timestamp("2025-10-05"),
            "binance_contract_id": "BTCUSDT",
        },
    ]
    assert actual["market_cap_usd"].tolist() == [100.0, 80.0, 100.0, 110.0]
    assert actual["cmc_id"].notna().all()
    assert actual.loc[0, "cmc_id"] == 1
    assert actual.loc[1, "cmc_id"] == 3890
    assert actual.loc[2, "cmc_id"] == 1
    assert actual.loc[3, "cmc_id"] == 1
    legacy_top_two = set(
        actual[actual["snapshot_date"] == pd.Timestamp("2024-09-08")]
        .nlargest(2, "market_cap_usd")["binance_contract_id"]
    )
    assert legacy_top_two == {"BTCUSDT", "MATICUSDT"}


def test_rerun_is_idempotent_and_requests_only_newly_missing_sundays(tmp_path):
    from photondata.connectors.coinmarketcap import sync_crypto_market_cap

    class Connector:
        def __init__(self):
            self.dates = []

        def historical_listings(self, snapshot_date):
            self.dates.append(snapshot_date)
            return pd.DataFrame(
                [
                    {
                        "cmc_id": 1,
                        "symbol": "BTC",
                        "market_cap_usd": float(snapshot_date.day),
                        "observed_at": pd.Timestamp(snapshot_date, tz="UTC"),
                    }
                ]
            )

    connector = Connector()
    kwargs = {
        "data_root": tmp_path,
        "connector": connector,
        "contract_ids": ["BTCUSDT"],
    }
    first = sync_crypto_market_cap(
        **kwargs, as_of=pd.Timestamp("2025-10-13T12:00:00Z")
    )
    assert first.fetched_dates == (
        pd.Timestamp("2025-10-05").date(),
        pd.Timestamp("2025-10-12").date(),
    )

    rerun = sync_crypto_market_cap(
        **kwargs, as_of=pd.Timestamp("2025-10-13T12:00:00Z")
    )
    assert rerun.changed is False
    assert connector.dates == list(first.fetched_dates)

    next_week = sync_crypto_market_cap(
        **kwargs, as_of=pd.Timestamp("2025-10-20T12:00:00Z")
    )
    assert next_week.fetched_dates == (pd.Timestamp("2025-10-19").date(),)
    assert connector.dates[-1] == pd.Timestamp("2025-10-19").date()


def test_mapping_is_exact_with_reviewed_multiplier_overrides_and_missing_unsafe_rows(
    tmp_path,
):
    from photondata.connectors.coinmarketcap import sync_crypto_market_cap

    class Connector:
        def historical_listings(self, snapshot_date):
            observed = pd.Timestamp(snapshot_date, tz="UTC")
            return pd.DataFrame(
                [
                    {"cmc_id": 1, "symbol": "BTC", "market_cap_usd": 100.0, "observed_at": observed},
                    {"cmc_id": 2, "symbol": "PEPE", "market_cap_usd": 50.0, "observed_at": observed},
                    {"cmc_id": 3, "symbol": "X", "market_cap_usd": 40.0, "observed_at": observed},
                    {"cmc_id": 4, "symbol": "X", "market_cap_usd": 30.0, "observed_at": observed},
                    {"cmc_id": 5, "symbol": "BAD", "market_cap_usd": -1.0, "observed_at": observed},
                ]
            )

    sync_crypto_market_cap(
        data_root=tmp_path,
        connector=Connector(),
        contract_ids=[
            "BTCUSDT",
            "1000PEPEUSDT",
            "XUSDT",
            "MISSINGUSDT",
            "BADUSDT",
        ],
        as_of=pd.Timestamp("2025-10-06T12:00:00Z"),
    )

    actual = pd.read_parquet(
        tmp_path
        / "reference"
        / "coinmarketcap"
        / "binance_usdm_market_cap.parquet"
    )
    assert actual[
        ["binance_contract_id", "cmc_id", "market_cap_usd"]
    ].to_dict("records") == [
        {"binance_contract_id": "1000PEPEUSDT", "cmc_id": 2, "market_cap_usd": 50.0},
        {"binance_contract_id": "BTCUSDT", "cmc_id": 1, "market_cap_usd": 100.0},
    ]


def test_first_backfill_fails_clearly_when_key_lacks_historical_entitlement(tmp_path):
    from photondata.connectors.coinmarketcap import sync_crypto_market_cap

    class Connector:
        def historical_listings(self, snapshot_date):
            response = requests.Response()
            response.status_code = 403
            raise requests.HTTPError("forbidden", response=response)

    with pytest.raises(
        RuntimeError,
        match=r"historical entitlement probe failed.*2025-10-05.*plan",
    ):
        sync_crypto_market_cap(
            data_root=tmp_path,
            connector=Connector(),
            contract_ids=["BTCUSDT"],
            as_of=pd.Timestamp("2025-10-06T12:00:00Z"),
        )

    assert not (
        tmp_path
        / "reference"
        / "coinmarketcap"
        / "binance_usdm_market_cap.parquet"
    ).exists()


def test_rate_limit_failure_preserves_the_prior_sidecar_bytes(tmp_path):
    from photondata.connectors.coinmarketcap import sync_crypto_market_cap

    class GoodConnector:
        def historical_listings(self, snapshot_date):
            return pd.DataFrame(
                [
                    {
                        "cmc_id": 1,
                        "symbol": "BTC",
                        "market_cap_usd": 100.0,
                        "observed_at": pd.Timestamp(snapshot_date, tz="UTC"),
                    }
                ]
            )

    kwargs = {"data_root": tmp_path, "contract_ids": ["BTCUSDT"]}
    result = sync_crypto_market_cap(
        **kwargs,
        connector=GoodConnector(),
        as_of=pd.Timestamp("2025-10-06T12:00:00Z"),
    )
    before = result.path.read_bytes()

    class RateLimitedConnector:
        def historical_listings(self, snapshot_date):
            response = requests.Response()
            response.status_code = 429
            raise requests.HTTPError("rate limited", response=response)

    with pytest.raises(requests.HTTPError, match="rate limited"):
        sync_crypto_market_cap(
            **kwargs,
            connector=RateLimitedConnector(),
            as_of=pd.Timestamp("2025-10-13T12:00:00Z"),
        )

    assert result.path.read_bytes() == before


def test_invalid_staged_rows_never_replace_the_last_good_sidecar(
    tmp_path, monkeypatch
):
    from photondata.connectors.coinmarketcap import sync_crypto_market_cap

    class Connector:
        def historical_listings(self, snapshot_date):
            return pd.DataFrame(
                [
                    {
                        "cmc_id": 1,
                        "symbol": "BTC",
                        "market_cap_usd": 100.0,
                        "observed_at": pd.Timestamp(snapshot_date, tz="UTC"),
                    }
                ]
            )

    kwargs = {
        "data_root": tmp_path,
        "connector": Connector(),
        "contract_ids": ["BTCUSDT"],
    }
    result = sync_crypto_market_cap(
        **kwargs, as_of=pd.Timestamp("2025-10-06T12:00:00Z")
    )
    before = result.path.read_bytes()
    real_to_parquet = pd.DataFrame.to_parquet

    def write_duplicate(self, path, *args, **kwargs):
        corrupt = pd.concat([self, self.iloc[-1:]], ignore_index=True)
        return real_to_parquet(corrupt, path, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "to_parquet", write_duplicate)
    with pytest.raises(ValueError, match="duplicate snapshot/contract keys"):
        sync_crypto_market_cap(
            **kwargs, as_of=pd.Timestamp("2025-10-13T12:00:00Z")
        )

    assert result.path.read_bytes() == before


def test_write_failure_preserves_the_prior_sidecar_bytes(tmp_path, monkeypatch):
    from photondata.connectors.coinmarketcap import sync_crypto_market_cap

    class Connector:
        def historical_listings(self, snapshot_date):
            return pd.DataFrame(
                [
                    {
                        "cmc_id": 1,
                        "symbol": "BTC",
                        "market_cap_usd": 100.0,
                        "observed_at": pd.Timestamp(snapshot_date, tz="UTC"),
                    }
                ]
            )

    kwargs = {
        "data_root": tmp_path,
        "connector": Connector(),
        "contract_ids": ["BTCUSDT"],
    }
    result = sync_crypto_market_cap(
        **kwargs, as_of=pd.Timestamp("2025-10-06T12:00:00Z")
    )
    before = result.path.read_bytes()

    def fail_write(self, path, *args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", fail_write)
    with pytest.raises(OSError, match="disk full"):
        sync_crypto_market_cap(
            **kwargs, as_of=pd.Timestamp("2025-10-13T12:00:00Z")
        )

    assert result.path.read_bytes() == before
    assert not list(result.path.parent.glob(f".{result.path.name}.*.tmp"))


def test_duplicate_seed_keys_are_rejected_before_a_sidecar_is_written(tmp_path):
    from photondata.connectors.coinmarketcap import sync_crypto_market_cap

    seed = tmp_path / "duplicate.csv"
    pd.DataFrame(
        [
            {"date": "2025-09-28", "symbol": "BTCUSDT", "market_cap": 1.0},
            {"date": "2025-09-28", "symbol": "BTCUSDT", "market_cap": 2.0},
        ]
    ).to_csv(seed, index=False)

    with pytest.raises(ValueError, match="duplicate snapshot/contract keys"):
        sync_crypto_market_cap(
            data_root=tmp_path / "data",
            seed_from=seed,
            connector=object(),
            contract_ids=["BTCUSDT"],
            as_of=pd.Timestamp("2025-09-29T12:00:00Z"),
        )

    assert not (
        tmp_path
        / "data"
        / "reference"
        / "coinmarketcap"
        / "binance_usdm_market_cap.parquet"
    ).exists()


def test_explicit_market_cap_cli_calls_only_the_sidecar_sync(
    tmp_path, monkeypatch, capsys
):
    from photondata.__main__ import main
    from photondata.connectors import coinmarketcap

    calls = []

    def fake_sync(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(
            path=tmp_path / "sidecar.parquet",
            fetched_dates=(pd.Timestamp("2025-10-05").date(),),
            rows=2,
            changed=True,
        )

    monkeypatch.setattr(coinmarketcap, "sync_crypto_market_cap", fake_sync)
    code = main(
        [
            "sync-crypto-market-cap",
            "--exchange",
            "binanceusdm",
            "--quote",
            "USDT",
            "--path",
            str(tmp_path),
        ]
    )

    assert code == 0
    assert calls == [
        {
            "exchange": "binanceusdm",
            "quote": "USDT",
            "data_root": str(tmp_path),
            "seed_from": None,
        }
    ]
    output = capsys.readouterr().out
    assert "fetched_sundays=1" in output
    assert "rows=2" in output
