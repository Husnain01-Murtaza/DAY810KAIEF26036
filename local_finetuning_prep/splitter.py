import random

def split_records(records, validation_ratio=0.1, seed=42):
    items = list(records)
    random.Random(seed).shuffle(items)

    if len(items) < 2:
        return items, []

    n_val = max(1, round(len(items) * validation_ratio))
    n_val = min(n_val, len(items) - 1)

    return items[n_val:], items[:n_val]
