import pandas as pd

from photondata.connectors import base


def test_equity_timestamp_bound_local_preserves_new_york_wall_time():
    assert hasattr(base, "equity_timestamp_bound_local")
    local_bound = base.equity_timestamp_bound_local
    assert local_bound(pd.Timestamp("2026-01-15 09:30")) == pd.Timestamp(
        "2026-01-15 09:30"
    )
    assert local_bound(
        pd.Timestamp("2026-07-15 13:30", tz="UTC")
    ) == pd.Timestamp("2026-07-15 09:30")
    assert local_bound(pd.Timestamp("2026-03-30 00:00")) == pd.Timestamp(
        "2026-03-30 00:00"
    )
