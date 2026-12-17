"""The crypto roster is USDT-margined perpetuals, not every contract the venue lists.

REVIEW-1129 2026-12-09 19:17: Binance's USDT-M futures endpoint now lists three other families on the
same ``specs`` snapshot, and all of them reached the roster through ``trading_contracts``:
``TRADIFI_PERPETUAL`` tokenised equities, commodities and FX (255 names on 12-09),
``CURRENT_QUARTER``/``NEXT_QUARTER`` dated futures, and USDC-margined copies of the same coins. None
of them is what the research universe keeps, and a name the store has never held cannot reach the
cutoff, so 138 of 826 roster names were short and no crypto cutoff could ever publish.
"""
import pandas as pd

from photondata import datasets as ds
from photondata.sync import trading_contracts


def _specs(root, symbol, *, status="TRADING", contract_type="PERPETUAL"):
    """One ``specs`` change-log row, as the nightly exchangeInfo snapshot writes it."""
    path = ds._path(root, "specs", symbol)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"time": [pd.Timestamp("2026-12-08")], "status": [status],
                  "contract_type": [contract_type]}).to_parquet(path, index=False)


def test_the_crypto_roster_keeps_usdt_margined_perpetuals_only(tmp_path):
    _specs(tmp_path, "BTCUSDT")
    _specs(tmp_path, "ETHUSDT")
    _specs(tmp_path, "AAPLUSDT", contract_type="TRADIFI_PERPETUAL")   # a tokenised equity
    _specs(tmp_path, "XAUUSDT", contract_type="TRADIFI_PERPETUAL")    # a tokenised commodity
    _specs(tmp_path, "BTCUSDC")                                       # USDC-margined copy
    _specs(tmp_path, "BTCUSDT_261225", contract_type="CURRENT_QUARTER")
    _specs(tmp_path, "ETHUSDT_270326", contract_type="NEXT_QUARTER")
    _specs(tmp_path, "DEADUSDT", status="SETTLING")

    assert trading_contracts(tmp_path) == ["BTCUSDT", "ETHUSDT"]


def test_a_specs_row_without_a_contract_type_is_not_guessed_into_the_roster(tmp_path):
    """A row the snapshot wrote before it recorded ``contract_type`` says nothing about the family."""
    path = ds._path(tmp_path, "specs", "OLDUSDT")
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"time": [pd.Timestamp("2026-12-08")],
                  "status": ["TRADING"]}).to_parquet(path, index=False)
    _specs(tmp_path, "BTCUSDT")

    assert trading_contracts(tmp_path) == ["BTCUSDT"]
