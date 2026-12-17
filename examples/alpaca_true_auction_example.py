"""Example: opt-in Alpaca primary auction open/close on daily bars.

This path is intentionally isolated from normal bars. Auction fields are only joined when
`get_true_open_close_auction_prices=True` is requested on an Alpaca `1d` read.
"""
import photondata as fd


def main():
    symbols = ["AAPL", "MSFT"]
    start = "2024-06-01"
    end = "2024-06-15"

    fd.download(symbols, source="alpaca", timeframe="1d", start=start, end=end)

    with_auctions = fd.get(
        symbols,
        source="alpaca",
        timeframe="1d",
        start=start,
        end=end,
        realtime=False,
        get_true_open_close_auction_prices=True,
    )
    print(with_auctions[["open", "close", "open_auction", "close_auction"]].tail(6))

    swapped = fd.get(
        "AAPL",
        source="alpaca",
        timeframe="1d",
        start=start,
        end=end,
        realtime=False,
        get_true_open_close_auction_prices=True,
        swap_open_close_with_true_auction_prices=True,
        source_opts={"auction_include_diagnostics": True},
    )
    cols = [
        "open",
        "close",
        "open_auction",
        "close_auction",
        "open_auction_diff_bps",
        "close_auction_diff_bps",
    ]
    print(swapped[cols].tail())


if __name__ == "__main__":
    main()