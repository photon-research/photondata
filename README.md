# PhotonData

<p align="center"><img src="https://photonresearch.dev/logo-192.png" alt="Photon Research logo" width="96" height="96"></p>

**Market prices on your own disk, read with one Python API.**

PhotonData is a Python library for downloading and reading market data for
research. It stores stock, futures, and crypto bars locally and gives you one
API to query them. You can also build ranked universes and run SQL against your
local data.

PhotonData is the data layer for the [PhotonTest backtester](https://photonresearch.dev/photontest), free and open source, by
[Photon Research](https://photonresearch.dev/). More on the [PhotonData page](https://photonresearch.dev/photondata).

![PhotonData downloads prices from Alpaca, Polygon, Databento, EODHD, IBKR, Binance and Yahoo to one folder on your disk, one Parquet file per symbol, and reads them with one Python API](https://raw.githubusercontent.com/photon-research/photondata/main/docs/assets/how_it_works.png)

## What stands out

- **Short-selling costs.** IBKR's daily short-stock list (shares available to
  borrow, fee and rebate rates) from a public download, no account needed, and
  per-stock historical borrow fees back to 2013 through your own IBKR login.
- **Official auction prices.** The primary-exchange opening and closing auction
  prints for US stocks (through Alpaca), for realistic market-on-open and
  market-on-close fills.
- **Point-in-time universes.** Index membership as it was on each date, and
  ranked universes such as the top 500 stocks by dollar volume on each day.
- **Fundamentals with knowledge dates.** Each value records when it became
  known, so a backtest does not read reports before they were published.
- **Earnings dates, continuous futures and free crypto history** (Yahoo,
  Databento, Binance Vision).
- **One local Parquet store with SQL.** Query everything with DuckDB, with
  coverage and data-quality checks built in.

Formerly `flexdata`. Existing `FLEXDATA_*` settings still work.

## Providers

| Provider | Data | Access |
| --- | --- | --- |
| Alpaca | US stocks and ETFs, daily and intraday | `ALPACA_API_KEY` and `ALPACA_SECRET_KEY` |
| Polygon | US stocks and indices, daily and intraday | `POLYGON_API_KEY` |
| EODHD | US and selected international stocks (delisted ones included), fundamentals, S&P 500 membership history | `EODHD_API_KEY` |
| Community S&P 500 list ([fja05680/sp500](https://github.com/fja05680/sp500), MIT) | Approximate S&P 500 membership since 1996, community-maintained. Free price sources such as Yahoo lack most delisted stocks, so backtests on it can still look better than reality; EODHD is the paid route with membership and delisted prices. [Details](docs/reference.md#free-sp-500-list-no-key) | Public download, no key |
| Databento | Continuous futures and US equity bars | `DATABENTO_API_KEY` |
| Binance Vision | Historical spot and USDT-M perpetual futures bars | Public downloads, no key |
| CCXT | Recent crypto bars and funding rates | Depends on the exchange |
| CoinMarketCap | Daily crypto market cap | `CMC_API_KEY` |
| Yahoo Finance | Stocks, indices, futures and earnings dates | No key, optional `yahoo` extra |
| Interactive Brokers | Daily stock, ETF and FX bars on US and international exchanges; intraday bars on demand; short-stock snapshots and historical borrow fees | Bars and borrow history need a logged-in TWS or IB Gateway, the `ibkr` extra and the account's market data subscriptions. Snapshots use public FTP. |

## Install

PhotonData is on PyPI. With Python 3.10 or later, run:

```bash
python -m pip install photondata
```

Use `python -m pip install 'photondata[yahoo,ibkr]'` for the optional connectors. To install
from a checkout instead, run `python -m pip install .` in it.

## Quick start

Download daily Bitcoin spot bars from Binance Vision, then read two days from
the local copy. The download needs internet access and works without an API key.

```python
import photondata as fd

fd.download_crypto(
    "BTCUSDT", market_type="spot", timeframe="1d",
    start="2024-01-01", end="2024-01-02",
)
bars = fd.get(
    "BTCUSDT", market="crypto-spot", timeframe="1d",
    start="2024-01-01", end="2024-01-02", sync=False, realtime=False,
)
print(bars)
```

The default store is `~/data/flexdata`. Set `FLEXDATA_PATH` to use another
folder. Bars are stored as per-symbol Parquet files, organized by source,
timeframe, and whether prices are adjusted.

## Documentation

- [Playbook](docs/playbook.md) for copy-and-paste examples.
- [API reference](docs/reference.md) for settings, providers, and data formats.
- [Fundamentals](docs/fundamentals.md) for company reports and when they become available.
- [Known data defects](docs/KNOWN_DATA_DEFECTS.md) for coverage limits and repairs.

PhotonData is available under the [MIT license](LICENSE).
