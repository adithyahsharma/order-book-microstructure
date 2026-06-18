import pandas as pd
import numpy as np

book = pd.read_csv("Hugging_Face_Files/AAPL_2012-06-21_34200000_57600000_orderbook_10.csv", header=None)
msg = pd.read_csv("Hugging_Face_Files/AAPL_2012-06-21_34200000_57600000_message_10.csv", header=None)
timestamps = msg[0].to_numpy()

ask_prices = np.array([book[4*N - 4].to_numpy() for N in range(1, 11)])
ask_sizes  = np.array([book[4*N - 3].to_numpy() for N in range(1, 11)])
bid_prices = np.array([book[4*N - 2].to_numpy() for N in range(1, 11)])
bid_sizes  = np.array([book[4*N - 1].to_numpy() for N in range(1, 11)])

valid = (bid_sizes[0] > 0) & (ask_sizes[0] > 0) & (ask_prices[0] > bid_prices[0])
ask_prices = ask_prices[:, valid]
ask_sizes  = ask_sizes[:, valid]
bid_prices = bid_prices[:, valid]
bid_sizes  = bid_sizes[:, valid]
timestamps = timestamps[valid]

ofi_l1 = (bid_sizes[0] - ask_sizes[0]) / (bid_sizes[0] + ask_sizes[0])

weights = np.array([1/N for N in range(1, 11)])
weighted_bid = np.sum(weights[:, None] * bid_sizes, axis=0)
weighted_ask = np.sum(weights[:, None] * ask_sizes, axis=0)
ofi_multi = (weighted_bid - weighted_ask) / (weighted_bid + weighted_ask)

midpoint = (ask_prices[0] + bid_prices[0]) / 2.0
spread   = (ask_prices[0] - bid_prices[0]) / 10000.0

W = 20
roll_l1 = pd.Series(ofi_l1).rolling(W).mean().to_numpy()
roll_multi = pd.Series(ofi_multi).rolling(W).mean().to_numpy()

keep_l1 = ~np.isnan(roll_l1)

roll_l1_clean = roll_l1[keep_l1]
mid_l1 = midpoint[keep_l1]
timestamps_clean = timestamps[keep_l1]
spread_clean = spread[keep_l1]

print(f"Rows used: {len(midpoint)}")
print(f"Mean spread: {spread.mean():.4f}  Min: {spread.min():.4f}  Max: {spread.max():.4f}")
print(f"\nLevel 1 OFI — Mean: {ofi_l1.mean():.4f}  Std: {ofi_l1.std():.4f}")
print(f"Multi-level OFI — Mean: {ofi_multi.mean():.4f}  Std: {ofi_multi.std():.4f}")

def backtest(signal, mid, N):
    change = mid[N:] - mid[:-N]
    sig = signal[:-N]
    mask = change != 0
    sig, change = sig[mask], change[mask]
    correct = np.sum((sig > 0) & (change > 0)) + np.sum((sig < 0) & (change < 0))
    return correct / len(sig), len(sig)

keep_multi = ~np.isnan(roll_multi)
roll_multi_clean = roll_multi[keep_multi]
mid_multi = midpoint[keep_multi]

print("\n-- Level 1 Raw OFI --")
for N in (10, 50, 100):
    acc, n = backtest(ofi_l1, midpoint, N)
    print(f"N={N:>3}: accuracy={acc:.4f}  n={n}")

print("\n-- Multi-level Raw OFI --")
for N in (10, 50, 100):
    acc, n = backtest(ofi_multi, midpoint, N)
    print(f"N={N:>3}: accuracy={acc:.4f}  n={n}")

print("\n-- Level 1 Rolling OFI (W=20) --")
for N in (10, 50, 100):
    acc, n = backtest(roll_l1_clean, mid_l1, N)
    print(f"N={N:>3}: accuracy={acc:.4f}  n={n}")

print("\n-- Multi-level Rolling OFI (W=20) --")
for N in (10, 50, 100):
    acc, n = backtest(roll_multi_clean, mid_multi, N)
    print(f"N={N:>3}: accuracy={acc:.4f}  n={n}")

df_out = pd.DataFrame({
    'timestamp': timestamps_clean,
    'midpoint': mid_l1 / 10000,
    'spread': spread_clean,
    'rolling_ofi': roll_l1_clean
})

df_out.to_csv("analytics_output.csv", index=False)

snap_row = 50000
snap_data = []
for N in range(1, 6):
    snap_data.append({
        'Level': N,
        'Ask Price': book[4*N-4].iloc[snap_row] / 10000,
        'Ask Size': book[4*N-3].iloc[snap_row],
        'Bid Price': book[4*N-2].iloc[snap_row] / 10000,
        'Bid Size': book[4*N-1].iloc[snap_row]
    })
snap_df = pd.DataFrame(snap_data)
snap_df.to_csv("orderbook_snapshot.csv", index=False)

print(snap_df)
print("\nSaved to analytics_output.csv")