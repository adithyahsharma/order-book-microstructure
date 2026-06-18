import pandas as pd 
import numpy as np

df = pd.read_csv("Hugging_Face_Files/AAPL_2012-06-21_34200000_57600000_message_10.csv", header=None)
df = df.astype({0: float, 1: int, 2: int, 3: int, 4: int, 5: int})

bid_orders = {}
ask_orders = {}
bid_levels = {}
ask_levels = {}

ofi_values = []
midpoint_values = []
spread_values = []

for index, row in df.iterrows():
    event_type = row[1]
    order_id = row[2]
    size = row[3]
    price = row[4]
    direction = row[5]
    if event_type == 1: 
        if direction == 1: 
            bid_orders[order_id] = [price, size, direction]
            if price in bid_levels:
                bid_levels[price].append(order_id)
            else:
                bid_levels[price] = [order_id]
        else: 
            ask_orders[order_id] = [price, size, direction]
            if price in ask_levels:
                ask_levels[price].append(order_id)
            else:
                ask_levels[price] = [order_id]
    elif event_type == 2:
        if direction == 1:
            if order_id in bid_orders:
                bid_orders[order_id][1] -= size
        else:
            if order_id in ask_orders:
                ask_orders[order_id][1] -= size
    elif event_type == 3:
        if direction == 1:
            if order_id in bid_orders:
                bid_levels[price].remove(order_id)
                if len(bid_levels[price]) == 0:
                    del bid_levels[price]
                del bid_orders[order_id]
        else:
            if order_id in ask_orders:
                ask_levels[price].remove(order_id)
                if len(ask_levels[price]) == 0:
                    del ask_levels[price]
                del ask_orders[order_id]
    elif event_type == 4:
        if direction == 1:
            if order_id in bid_orders:
                bid_orders[order_id][1] -= size
                if bid_orders[order_id][1] <= 0:
                    bid_levels[price].remove(order_id)
                    if len(bid_levels[price]) == 0:
                        del bid_levels[price]
                    del bid_orders[order_id]
        else:
            if order_id in ask_orders:
                ask_orders[order_id][1] -= size
                if ask_orders[order_id][1] <= 0:
                    ask_levels[price].remove(order_id)
                    if len(ask_levels[price]) == 0:
                        del ask_levels[price]
                    del ask_orders[order_id]
    else:
        pass
    
    if bid_levels and ask_levels:
        best_bid = max(bid_levels.keys())
        best_ask = min(ask_levels.keys())
        v_bid = sum(bid_orders[oid][1] for oid in bid_levels[best_bid])
        v_ask = sum(ask_orders[oid][1] for oid in ask_levels[best_ask])
        ofi = (v_bid - v_ask) / (v_bid + v_ask)
        midpoint = (best_bid + best_ask) / 2
        spread = best_ask - best_bid
        if index > 1000 and best_ask > best_bid:
            ofi_values.append(ofi)
            midpoint_values.append(midpoint)
            spread_values.append(spread)

print(f"Mean OFI: {np.mean(ofi_values):.4f}")
print(f"Std OFI: {np.std(ofi_values):.4f}")
print(f"Min OFI: {np.min(ofi_values):.4f}")
print(f"Max OFI: {np.max(ofi_values):.4f}")

N = 10
correct = 0
total = 0

for t in range(len(ofi_values) - N):
    price_change = midpoint_values[t + N] - midpoint_values[t]
    if price_change == 0:
        continue
    if ofi_values[t] > 0 and price_change > 0:
        correct += 1
    elif ofi_values[t] < 0 and price_change < 0:
        correct += 1
    total += 1

print(f"Raw OFI Prediction accuracy: {correct/total:.4f}")

W = 20
rolling_ofi = []
midpoint_trimmed = midpoint_values[W:]

for t in range(W, len(ofi_values)):
    rolling_ofi.append(np.mean(ofi_values[t-W:t]))

N = 10
correct = 0
total = 0

for t in range(len(rolling_ofi) - N):
    price_change = midpoint_trimmed[t + N] - midpoint_trimmed[t]
    if price_change == 0:
        continue
    if rolling_ofi[t] > 0 and price_change > 0:
        correct += 1
    elif rolling_ofi[t] < 0 and price_change < 0:
        correct += 1
    total += 1

print(f"Rolling OFI Prediction accuracy: {correct/total:.4f}")

print(f"Mean spread: {np.mean(spread_values)/10000:.4f}")
print(f"Min spread: {np.min(spread_values)/10000:.4f}")
print(f"Max spread: {np.max(spread_values)/10000:.4f}")