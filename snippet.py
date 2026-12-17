from connectors.alpaca import AlpacaConnector

connector = AlpacaConnector()
result = connector.download_primary_auction_daily(['AAPL', 'MSFT'], '2024-06-03', '2024-06-05')

# Based on previous output, result is a dict containing a 'daily' key with a DataFrame
if 'daily' in result:
    df = result['daily']
    print(f"Row count: {len(df)}")
    if not df.empty:
        print("Sample row:")
        print(df.iloc[0].to_dict())
else:
    print(f"Result keys: {result.keys()}")
