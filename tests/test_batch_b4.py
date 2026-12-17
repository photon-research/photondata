"""Offline regressions for the Databento equities download paths."""
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from photondata import FlexData
from photondata.connectors.databento import DatabentoConnector
from photondata.scripts import download_databento_equities_bulk as bulk
from photondata.storage import ParquetStore

SOURCE = 'databento/equities'


def bars(times, symbol='AAPL', close=100.):
    return pd.DataFrame({'time': pd.to_datetime(times), 'symbol': symbol,
                         'open': close, 'high': close, 'low': close,
                         'close': close, 'volume': 1000.})


def test_bulk_maps_each_bar_using_its_own_utc_date(tmp_path):
    hist = Mock()
    hist.symbology.resolve.return_value = {'result': {'42': [
        {'d0': '2024-01-01', 'd1': '2024-01-02', 's': 'AAPL'},
        {'d0': '2024-01-02', 'd1': '2024-02-01', 's': 'MSFT'},
    ]}}
    raw = bars(['2024-01-01 23:59', '2024-01-02 00:00', '2024-01-31 20:00'])
    raw = raw.rename(columns={'time': 'ts_event'}).assign(instrument_id=42)
    hist.timeseries.get_range.return_value.to_df.return_value = raw.set_index('ts_event')
    store = ParquetStore(tmp_path)
    result = bulk.download_month(hist, store, '2024-01-01', '2024-01-31')
    assert result['symbols'] == 2
    assert hist.symbology.resolve.call_args.kwargs['end_date'] == '2024-02-01'
    aapl = store.read_symbol(SOURCE, 'AAPL', '1m', False)
    msft = store.read_symbol(SOURCE, 'MSFT', '1m', False)
    assert list(aapl.index) == [pd.Timestamp('2024-01-01 23:59')]
    assert list(msft.index) == [pd.Timestamp('2024-01-02'), pd.Timestamp('2024-01-31 20:00')]
    assert list(pd.read_parquet(store._symbol_path(SOURCE, '1m', False, 'MSFT')).columns) == ['time', 'symbol', 'open', 'high', 'low', 'close', 'volume']


def test_bulk_maps_nanosecond_utc_timestamps_like_databento_returns(tmp_path):
    hist = Mock()
    hist.symbology.resolve.return_value = {'result': {'42': [{'d0': '2024-01-02', 'd1': '2024-02-01', 's': 'MSFT'}]}}
    raw = bars(['2024-01-02 14:30']).rename(columns={'time': 'ts_event'}).assign(instrument_id=42)
    raw['ts_event'] = pd.DatetimeIndex(['2024-01-02 14:30:00.000000001'], tz='UTC')
    hist.timeseries.get_range.return_value.to_df.return_value = raw.set_index('ts_event')
    store = ParquetStore(tmp_path)
    assert bulk.download_month(hist, store, '2024-01-01', '2024-01-31')['symbols'] == 1


def run_bulk(monkeypatch, tmp_path, result, *, resume=False, completed=None):
    fd = FlexData(str(tmp_path), show_progress=False)
    monkeypatch.setattr('photondata.FlexData', lambda **kw: fd)
    monkeypatch.setitem(sys.modules, 'databento', SimpleNamespace(Historical=Mock()))
    monkeypatch.setattr(bulk, '_get_api_key', lambda: 'test')
    downloader = Mock(return_value=result)
    monkeypatch.setattr(bulk, 'download_month', downloader)
    if completed is not None:
        bulk._save_progress(tmp_path, {'completed_months': completed})
    argv = ['bulk', '--start', '2024-01-01', '--end', '2024-01-31']
    monkeypatch.setattr(sys, 'argv', argv + (['--resume'] if resume else []))
    bulk.main()
    return bulk._load_progress(tmp_path), downloader


def test_failed_symbol_keeps_month_incomplete(monkeypatch, tmp_path):
    progress, _ = run_bulk(monkeypatch, tmp_path, {
        'rows': 10, 'symbols': 1, 'failed': 1, 'failed_symbols': ['MSFT']},
        completed=['2024-01'])
    assert '2024-01' not in progress['completed_months']
    assert progress['failed_months']['2024-01']['failed_symbols'] == ['MSFT']


def test_progress_preserved_without_resume(monkeypatch, tmp_path):
    progress, downloader = run_bulk(monkeypatch, tmp_path, {
        'rows': 10, 'symbols': 1, 'failed': 0, 'failed_symbols': []},
        completed=['2023-12', '2024-01'])
    downloader.assert_called_once()
    assert progress['completed_months'] == ['2023-12', '2024-01']


@pytest.mark.parametrize('symbols', [0, 1])
def test_month_completion_requires_success(monkeypatch, tmp_path, symbols):
    progress, _ = run_bulk(monkeypatch, tmp_path, {
        'rows': symbols, 'symbols': symbols, 'failed': 0, 'failed_symbols': []})
    assert ('2024-01' in progress['completed_months']) == bool(symbols)


def test_resume_skips_completed_month(monkeypatch, tmp_path):
    progress, downloader = run_bulk(monkeypatch, tmp_path, {}, resume=True, completed=['2024-01'])
    downloader.assert_not_called()
    assert progress['completed_months'] == ['2024-01']


def test_bulk_store_failure_records_symbol(tmp_path):
    hist = Mock()
    hist.symbology.resolve.return_value = {'result': {'42': [
        {'d0': '2024-01-01', 'd1': '2024-02-01', 's': 'AAPL'}]}}
    hist.timeseries.get_range.return_value.to_df.return_value = bars(['2024-01-02']).rename(
        columns={'time': 'ts_event'}).assign(instrument_id=42).set_index('ts_event')
    store = Mock()
    store.upsert_symbol.side_effect = OSError('disk full')
    result = bulk.download_month(hist, store, '2024-01-01', '2024-01-31')
    assert result['failed'] == 1
    assert result['failed_symbols'] == ['AAPL']


@pytest.mark.parametrize('daily', [False, True])
def test_postprocess_merges_reference_and_rebuilds_all_adjusted(tmp_path, daily):
    store = ParquetStore(tmp_path)
    conn = Mock()
    old = pd.DataFrame({'time': pd.to_datetime(['2024-01-10']), 'symbol': 'AAPL',
                        'event': 'split', 'factor': .5, 'status': 'A'})
    new = old.assign(time=pd.to_datetime(['2024-02-12']), factor=.25)
    store.write_reference(SOURCE, 'adjustment_factors', old, symbol='AAPL')
    store.write_reference(SOURCE, 'corporate_actions', old.drop(columns='status'), symbol='AAPL')
    store.write_symbol(SOURCE, 'AAPL', bars(['2024-01-02', '2024-01-11']), '1d', False)
    conn.download_equities_bars.return_value = bars(['2024-02-01', '2024-02-13'])
    conn.download_adjustment_factors.return_value = new
    conn.download_corporate_actions.return_value = new.drop(columns='status')
    for _ in range(2):  # retries must not double-apply factors
        bulk._post_process_symbols(None, conn, store, ['AAPL'], '2024-02-01', '2024-02-29',
                                   daily=daily, with_adjustments=True, with_reference=True)
    for kind in ['adjustment_factors', 'corporate_actions']:
        assert len(store.read_reference(SOURCE, kind, symbol='AAPL')) == 2
    raw = store.read_symbol(SOURCE, 'AAPL', '1d', False)
    adj = store.read_symbol(SOURCE, 'AAPL', '1d', True)
    assert list(raw.index) == list(pd.to_datetime(
        ['2024-01-02', '2024-01-11', '2024-02-01', '2024-02-13'] if daily else
        ['2024-01-02', '2024-01-11']))
    assert adj['close'].tolist() == ([12.5, 25., 25., 100.] if daily else [12.5, 25.])


@pytest.mark.parametrize('adjustment_source', ['polygon', 'databento'])
def test_core_narrow_download_keeps_every_lane(tmp_path, monkeypatch, adjustment_source):
    fd = FlexData(str(tmp_path), show_progress=False)
    conn = DatabentoConnector(api_key='test')
    poly = Mock()
    monkeypatch.setattr(conn, 'has_reference_api', lambda: True)
    monkeypatch.setattr(fd, '_get_connector', lambda source: conn if source == 'databento' else poly)
    monkeypatch.setattr(conn, 'download_adjustment_factors', lambda *a, **kw: pd.DataFrame())
    for day in ['2024-01-02', '2024-03-04']:
        frame = bars([day])
        monkeypatch.setattr(conn, 'download_equities_bars', lambda *a, **kw: frame)
        monkeypatch.setattr(conn, 'download_bbo', lambda *a, **kw: frame)
        poly.download_bars.return_value = frame
        for tf in ['1d', '1m']:
            result = fd.download('AAPL', source='databento', market='equities', timeframe=tf,
                                 start=day, end=day,
                                 source_opts={'enhanced': True, 'adjustment_source': adjustment_source})
            assert result['success'] == 1
    for tf, adj in [('1d', False), ('1d', True), ('1m', False), ('1m_bbo', False)]:
        stored = fd._store.read_symbol(SOURCE, 'AAPL', tf, adj)
        assert list(stored.index) == list(pd.to_datetime(['2024-01-02', '2024-03-04']))
        state = fd._store.get_symbol_state(SOURCE, 'AAPL', tf, adj)
        assert str(state['start']).startswith('2024-01-02')


def test_missing_adjusted_lane_is_failure_with_reason(tmp_path, monkeypatch):
    fd = FlexData(str(tmp_path), show_progress=False)
    conn = DatabentoConnector(api_key='test')
    monkeypatch.setattr(fd, '_get_connector', lambda *a: conn)
    monkeypatch.setattr(conn, 'download_equities_bars', lambda *a, **kw: bars(['2024-01-02']))
    monkeypatch.setattr(conn, 'has_reference_api', lambda: True)
    monkeypatch.setattr(conn, 'download_adjustment_factors', Mock(side_effect=RuntimeError('reference denied')))
    result = fd.download('AAPL', source='databento', market='equities', timeframe='1d',
                         start='2024-01-02', end='2024-01-02',
                         source_opts={'adjustment_source': 'databento'})
    assert result['success'] == 0 and result['failed_symbols'] == ['AAPL']
    assert 'reference denied' in result['failure_reasons']['AAPL']
    assert not fd._store.read_symbol(SOURCE, 'AAPL', '1d', False).empty


def test_core_download_returns_provider_exception(tmp_path, monkeypatch):
    fd = FlexData(str(tmp_path), show_progress=False)
    conn = DatabentoConnector(api_key='test')
    monkeypatch.setattr(fd, '_get_connector', lambda *a: conn)
    monkeypatch.setattr(conn, 'download_equities_bars', Mock(side_effect=RuntimeError('provider timeout')))
    result = fd.download('AAPL', source='databento', market='equities', timeframe='1m',
                         start='2024-01-02', end='2024-01-02')
    assert result['failure_reasons'] == {'AAPL': 'RuntimeError: provider timeout'}


def test_equities_credentials_use_base_connector(tmp_path):
    fd = FlexData(str(tmp_path), show_progress=False,
                  connector_options={'databento': {'api_key': 'test'}})
    assert fd._has_api_credentials('databento', 'equities')


@pytest.mark.parametrize('end, expected', [('2024-01-02', '2024-01-03'),
                                         ('2024-01-02T15:00:00', '2024-01-02T15:00:00')])
def test_base_download_bars_date_only_end(monkeypatch, end, expected):
    conn = DatabentoConnector(api_key='test')
    download = Mock(return_value=pd.DataFrame())
    monkeypatch.setattr(conn, 'download_1min', download)
    conn.download_bars('ES', '1m', '2024-01-02', end, False)
    assert download.call_args.args[2] == expected


def test_missing_polygon_adjusted_lane_is_failure(tmp_path, monkeypatch):
    fd = FlexData(str(tmp_path), show_progress=False)
    conn = DatabentoConnector(api_key='test')
    poly = Mock()
    poly.download_bars.side_effect = lambda sym, tf, start, end, adj: (
        pd.DataFrame() if adj else bars(['2024-01-02']))
    monkeypatch.setattr(fd, '_get_connector', lambda source: conn if source == 'databento' else poly)
    result = fd.download('AAPL', source='databento', market='equities', timeframe='1d',
                         start='2024-01-02', end='2024-01-02', detailed=True,
                         source_opts={'adjustment_source': 'polygon'})
    assert result['success'] == 0 and result['failed_symbols'] == ['AAPL']
    assert 'adjusted' in result['failure_reasons']['AAPL']


def test_unresolved_interval_gap_is_reported(tmp_path):
    hist = Mock()
    hist.symbology.resolve.return_value = {'result': {'42': [
        {'d0': '2024-01-02', 'd1': '2024-01-03', 's': 'AAPL'}]}}
    raw = bars(['2024-01-02', '2024-01-03']).rename(columns={'time': 'ts_event'})
    hist.timeseries.get_range.return_value.to_df.return_value = raw.assign(
        instrument_id=42).set_index('ts_event')
    store = ParquetStore(tmp_path)
    result = bulk.download_month(hist, store, '2024-01-01', '2024-01-31')
    assert result['failed'] == 1
    assert result['unresolved_instrument_ids'] == [42]
    assert list(store.read_symbol(SOURCE, 'AAPL', '1m', False).index) == [pd.Timestamp('2024-01-02')]


def test_successful_retry_clears_failed_month(monkeypatch, tmp_path):
    bulk._save_progress(tmp_path, {'completed_months': [], 'failed_months': {
        '2024-01': {'failed_symbols': ['AAPL']}}})
    progress, _ = run_bulk(monkeypatch, tmp_path, {
        'rows': 10, 'symbols': 1, 'failed': 0, 'failed_symbols': []}, resume=True)
    assert progress['completed_months'] == ['2024-01']
    assert progress['failed_months'] == {}


def test_auto_sync_updates_databento_equities_from_stored_end(tmp_path, monkeypatch):
    """FD-2: stale databento/equities symbols refresh in their own store, not the futures-style one."""
    fd = FlexData(str(tmp_path), show_progress=False)
    conn = DatabentoConnector(api_key='test')
    poly = Mock()
    monkeypatch.setattr(fd, '_get_connector', lambda source: conn if source == 'databento' else poly)
    monkeypatch.setattr(fd, '_has_api_credentials', lambda *a: True)
    monkeypatch.setattr(fd, '_adj_refresh_needed', lambda *a: False)
    old = bars(['2024-01-02', '2024-01-05'])
    minute_calls = []
    monkeypatch.setattr(conn, 'download_equities_bars', lambda symbols, start, end, **kw:
                        minute_calls.append(start) or bars(['2024-01-08 14:30']))
    for adj in (True, False):
        fd._store.write_symbol(SOURCE, 'AAPL', old, '1d', adj)
    fd._store.set_intraday_time_basis_utc(SOURCE)
    fd._store.write_symbol(SOURCE, 'AAPL', bars(['2024-01-05 14:30']), '1m', False)
    fd._store.write_state(SOURCE, fd._store.rebuild_state(SOURCE))
    fd._store.write_meta(SOURCE, {**fd._store.read_meta(SOURCE), 'adjustment_source': 'polygon'})
    poly.download_bars.side_effect = lambda sym, tf, start, end, adj: bars(['2024-01-05', '2024-01-08'])

    result = fd._ensure_data(['AAPL'], start=None, end=None, timeframe='1d', source='databento',
                             market='equities', force=False, require=True)
    assert result['failed'] == 0, result
    raw_start = [c.args[2] for c in poly.download_bars.call_args_list if c.args[4] is False]
    assert raw_start == ['2024-01-05']
    for adj in (True, False):
        stored = fd._store.read_symbol(SOURCE, 'AAPL', '1d', adj)
        assert list(stored.index) == list(pd.to_datetime(['2024-01-02', '2024-01-05', '2024-01-08']))
        assert fd._store.get_symbol_state(SOURCE, 'AAPL', '1d', adj)['end'].startswith('2024-01-08')

    result = fd.update(['AAPL'], source='databento/equities', timeframe='1m')
    assert result['failed'] == 0 and minute_calls == ['2024-01-05']
    assert fd._store.get_symbol_state(SOURCE, 'AAPL', '1m', False)['end'].startswith('2024-01-08 14:30')
    assert fd.update(['MSFT'], source='databento/equities', timeframe='1m')['failure_reasons'] == {
        'MSFT': 'No existing local state'}


def test_databento_equities_update_reuses_store_adjustment_settings(tmp_path, monkeypatch):
    """Review item 3: a refresh keeps the store's adjustment basis and dataset; caller opts win."""
    fd = FlexData(str(tmp_path), show_progress=False)
    conn = DatabentoConnector(api_key='test')
    monkeypatch.setattr(fd, '_get_connector', lambda source: conn)
    monkeypatch.setattr(conn, 'has_reference_api', lambda: True)
    datasets, event_types = [], []
    monkeypatch.setattr(conn, 'download_equities_bars', lambda symbols, start, end, **kw:
                        datasets.append(kw['dataset']) or bars([start]))
    monkeypatch.setattr(conn, 'download_adjustment_factors', lambda *a, **kw:
                        event_types.append(kw['event_types']) or pd.DataFrame(columns=['time', 'factor']))
    opts = {'adjustment_source': 'databento', 'adjustment_type': 'total_return', 'dataset': 'DBEQ.BASIC'}
    fd.download('AAPL', source='databento', market='equities', timeframe='1d',
                start='2024-01-02', end='2024-01-02', source_opts=opts)
    meta = fd._store.read_meta(SOURCE)
    assert {k: meta.get(k) for k in opts} == opts

    datasets.clear(), event_types.clear()
    assert fd.update(['AAPL'], source='databento/equities', timeframe='1d')['failed'] == 0
    assert datasets == ['DBEQ.BASIC'] and event_types == [None]   # total return: every event type

    datasets.clear()
    monkeypatch.setattr(fd, '_has_api_credentials', lambda *a: True)
    monkeypatch.setattr(fd, '_adj_refresh_needed', lambda *a: False)
    fd._store.mutate_state(SOURCE, lambda st: [lane.__setitem__('end', '2024-01-02') for lane in st['AAPL']['1d'].values()])
    fd._ensure_data(['AAPL'], start=None, end=None, timeframe='1d', source='databento', market='equities',
                    force=False, source_opts={'dataset': 'XNAS.ITCH'})
    assert datasets == ['XNAS.ITCH']


def test_databento_equities_sync_caps_end_at_available_end(tmp_path, monkeypatch):
    """A refresh asking up to today is re-asked up to Databento's available end instead of failing."""
    fd = FlexData(str(tmp_path), show_progress=False)
    conn = DatabentoConnector(api_key='test')
    monkeypatch.setattr(fd, '_get_connector', lambda source: conn)
    available = pd.Timestamp('2024-01-08 17:20', tz='UTC')
    calls = []

    def fake(symbols, start, end, **kw):
        calls.append((start, end))
        t = pd.Timestamp(end)
        t = t.tz_localize('UTC') if t.tzinfo is None else t
        if t > available:
            raise Exception(
                "422 data_end_after_available_end\nThe dataset XNAS.ITCH has data available up to "
                f"'{available}'. The `end` in the query ('{t}') is after the available range.")
        return bars(['2024-01-08 14:30'])

    monkeypatch.setattr(conn, 'download_equities_bars', fake)
    fd._store.set_intraday_time_basis_utc(SOURCE)
    fd._store.write_symbol(SOURCE, 'AAPL', bars(['2024-01-05 14:30']), '1m', False)
    fd._store.write_state(SOURCE, fd._store.rebuild_state(SOURCE))
    result = fd.update(['AAPL'], source='databento/equities', timeframe='1m')
    assert result['failed'] == 0, result
    assert len(calls) == 2 and pd.Timestamp(calls[1][1]) == available - pd.Timedelta(minutes=1)
    assert fd._store.get_symbol_state(SOURCE, 'AAPL', '1m', False)['end'].startswith('2024-01-08 14:30')


def test_refresh_adjusted_skips_databento_equities_with_reason(tmp_path, caplog):
    fd = FlexData(str(tmp_path), show_progress=False)
    for adj in (True, False):
        fd._store.write_symbol(SOURCE, 'AAPL', bars(['2024-01-02']), '1d', adj)
    fd._store.write_state(SOURCE, fd._store.rebuild_state(SOURCE))
    with caplog.at_level('WARNING'):
        result = fd.refresh_adjusted(sources=SOURCE, force=True)
    assert result[SOURCE]['status'] == 'skipped'
    assert 'daily update' in result[SOURCE]['reason']
    assert 'Unknown data source' not in caplog.text
