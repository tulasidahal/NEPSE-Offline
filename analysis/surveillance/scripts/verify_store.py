import sys, glob, time, json, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1]); from store import Store
st = Store(sys.argv[2]); csvdir = sys.argv[3]
sym = np.array(st.symbols); brk = np.array(st.brokers)
# 1) exact round trip on every CSV file
t0 = time.time(); mism = 0; n = 0
cache = {}
for f in sorted(glob.glob(f"{csvdir}/*.csv")):
    df = pd.read_csv(f, dtype=str, keep_default_na=False)
    for m, g in df.groupby(df.trade_date.str[:7]):
        if m not in cache: cache = {m: st.load(m)}; pos = {m: 0}
        d = cache[m]; s = pos[m]; e = s + len(g); pos[m] = e
        ok = (np.array_equal(d["sn"][s:e], g.sn.astype(np.int64).to_numpy())
              and np.array_equal(sym[d["sym"][s:e]], g.symbol.to_numpy())
              and np.array_equal(brk[d["buy"][s:e]], g.buyer.to_numpy())
              and np.array_equal(brk[d["sell"][s:e]], g.seller.to_numpy())
              and np.array_equal(d["qty"][s:e].astype(np.int64), g.quantity.astype(np.int64).to_numpy())
              and np.array_equal(d["rate_c"][s:e].astype(np.int64), np.rint(g.rate.astype(float)*100).astype(np.int64))
              and np.array_equal(d["amt_c"][s:e], np.rint(g.amount.astype(float)*100).astype(np.int64))
              and np.array_equal([f"{m}-{x:02d}" for x in d["day"][s:e]], g.trade_date.tolist()))
        mism += (not ok); n += len(g)
print(json.dumps({"verified_rows": n, "mismatched_groups": mism, "verify_sec": round(time.time()-t0,1)}))
