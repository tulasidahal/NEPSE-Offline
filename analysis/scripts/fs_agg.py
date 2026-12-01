"""Aggregate canonical CSV parts, preserving their original trade order."""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from paths import WORK


def aggregate(path, output):
    start = time.time()
    df = pd.read_csv(path, usecols=['trade_date', 'symbol', 'buyer', 'seller', 'quantity', 'rate', 'amount'],
                     dtype={'trade_date': 'category', 'symbol': 'category', 'buyer': 'category', 'seller': 'category',
                            'quantity': 'float64', 'rate': 'float64', 'amount': 'float64'})
    bad_amount = (np.abs(df.amount - df.quantity * df.rate) > np.maximum(1.0, 0.001 * df.amount)).sum()
    null_broker = df.buyer.isna().sum() + df.seller.isna().sum()
    df['self'] = (df.buyer.astype(str) == df.seller.astype(str)) & df.buyer.notna()
    df['selfq'] = df.quantity * df['self']
    keys = ['trade_date', 'symbol']
    daily = df.groupby(keys, observed=True, sort=False).agg(
        n=('rate', 'size'), qty=('quantity', 'sum'), amt=('amount', 'sum'),
        hi=('rate', 'max'), lo=('rate', 'min'), first=('rate', 'first'),
        last=('rate', 'last'), selfq=('selfq', 'sum')).reset_index()
    buy = df.groupby(keys + ['buyer'], observed=True).quantity.sum().reset_index()
    sell = df.groupby(keys + ['seller'], observed=True).quantity.sum().reset_index()
    for kind, frame in [('daily', daily), ('buy', buy), ('sell', sell)]:
        for col in keys + ['buyer', 'seller']:
            if col in frame:
                frame[col] = frame[col].astype(str)
        frame.to_pickle(output / f'{path.stem}_{kind}.pkl')
    pd.Series({'rows': len(df), 'bad_amount': int(bad_amount), 'null_broker': int(null_broker)}).to_pickle(output / f'{path.stem}_qc.pkl')
    print(path.name, len(df), round(time.time() - start, 1), flush=True)
    return daily


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv_dir', type=Path)
    args = parser.parse_args()
    out = WORK / 'fsagg'
    out.mkdir(parents=True, exist_ok=True)
    parts = sorted(args.csv_dir.glob('floorsheet_part*.csv'))
    if not parts:
        parser.error('No canonical CSV parts found')
    frames = [aggregate(path, out) for path in parts]
    # Parts are ordered by original part number and rows are not re-sorted.
    daily = pd.concat(frames, ignore_index=True)
    daily = daily.groupby(['trade_date', 'symbol'], sort=False).agg(
        n=('n', 'sum'), qty=('qty', 'sum'), amt=('amt', 'sum'), hi=('hi', 'max'),
        lo=('lo', 'min'), first=('first', 'first'), last=('last', 'last'), selfq=('selfq', 'sum')).reset_index()
    daily['date'] = pd.to_datetime(daily.pop('trade_date')).astype('datetime64[ns]')
    daily.to_pickle(WORK / 'fs_daily.pkl')


if __name__ == '__main__':
    main()
