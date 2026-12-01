"""Columnar store: one compressed .npz per month, dictionary + delta encoded.

Encodings per month partition:
  day      uint8   day of month
  sn_d     int64   sn delta within partition (first value absolute)
  sym      uint16  dictionary code (dict/symbols.json)
  buy,sell uint8   dictionary code (dict/brokers.json)
  qty      uint32
  rate_c   int32   rate in paisa (x100)
  amt_r    int64   amount_paisa - qty*rate_c  (residual, almost always 0)
  tsec     int32   seconds since midnight, -1 = unknown
"""
import sys, os, glob, json, time
import numpy as np, pandas as pd

src, out = sys.argv[1], sys.argv[2]
os.makedirs(f"{out}/parts", exist_ok=True); os.makedirs(f"{out}/dict", exist_ok=True)
syms, brks = {}, {}
def code(d, keys):
    for k in pd.unique(keys):
        if k not in d: d[k] = len(d)
    return keys.map(d)

t0 = time.time(); total = 0; pending = {}
def flush(month):
    df = pd.concat(pending.pop(month), ignore_index=True)
    sn = df.sn.to_numpy(np.int64)
    np.savez_compressed(f"{out}/parts/{month}.npz",
        day=df.trade_date.str[8:10].astype(np.uint8).to_numpy(),
        sn_d=np.diff(sn, prepend=0),
        sym=code(syms, df.symbol).to_numpy(np.uint16),
        buy=code(brks, df.buyer).to_numpy(np.uint8),
        sell=code(brks, df.seller).to_numpy(np.uint8),
        qty=df.quantity.to_numpy(np.uint32),
        rate_c=df.rate_c.to_numpy(np.int32),
        amt_r=(df.amt_c - df.quantity.astype(np.int64) * df.rate_c).to_numpy(np.int64),
        tsec=df.tsec.to_numpy(np.int32))
    return len(df)

for f in sorted(glob.glob(f"{src}/*.csv")):
    df = pd.read_csv(f, dtype={"trade_date": str, "trade_time": str, "sn": np.int64, "symbol": str,
                               "buyer": str, "seller": str, "quantity": np.int64}, keep_default_na=False)
    df["rate_c"] = np.rint(df.rate.astype(float) * 100).astype(np.int64)
    df["amt_c"] = np.rint(df.amount.astype(float) * 100).astype(np.int64)
    t = df.trade_time
    hh = pd.to_numeric(t.str[0:2], errors="coerce"); mm = pd.to_numeric(t.str[3:5], errors="coerce"); ss = pd.to_numeric(t.str[6:8], errors="coerce")
    df["tsec"] = (hh * 3600 + mm * 60 + ss.fillna(0)).fillna(-1).astype(np.int32)
    df = df.drop(columns=["rate", "amount", "trade_time"])
    for m, g in df.groupby(df.trade_date.str[:7], sort=True):
        pending.setdefault(m, []).append(g)
    # flush months that can no longer receive rows (files are date ordered)
    last_m = df.trade_date.iloc[-1][:7]
    for m in [m for m in pending if m < last_m]:
        total += flush(m)
for m in sorted(pending): total += flush(m)
json.dump(list(syms), open(f"{out}/dict/symbols.json", "w"))
json.dump(list(brks), open(f"{out}/dict/brokers.json", "w"))
size = sum(os.path.getsize(p) for p in glob.glob(f"{out}/parts/*.npz"))
print(json.dumps({"rows": total, "build_sec": round(time.time() - t0, 1), "store_bytes": size,
                  "partitions": len(glob.glob(f"{out}/parts/*.npz")), "symbols": len(syms), "brokers": len(brks)}))
