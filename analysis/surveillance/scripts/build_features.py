import sys, time, json, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1]); from store import Store; from features import day_features
st = Store(sys.argv[2]); out = sys.argv[3]
nS, nB = len(st.symbols), len(st.brokers)
frames = []; times = []; rows = []
t0 = time.time()
for m in st.months:
    d = st.load(m, ["day", "sym", "buy", "sell", "qty", "rate_c", "amt_r"])
    day = d["day"]; bnd = np.r_[0, np.flatnonzero(np.diff(day)) + 1, len(day)]
    for s, e in zip(bnd[:-1], bnd[1:]):
        dd = {k: v[s:e] for k, v in d.items()}
        t1 = time.perf_counter()
        frames.append(day_features(f"{m}-{int(day[s]):02d}", dd, nS, nB))
        times.append(time.perf_counter() - t1); rows.append(e - s)
F = pd.concat(frames, ignore_index=True)
F["symbol"] = np.array(st.symbols)[F.sym]
F.to_pickle(out)
times = np.array(times); rows = np.array(rows)
print(json.dumps({"feature_rows": len(F), "days": len(times), "total_sec": round(time.time()-t0, 1),
  "per_day_ms_median": round(1000*np.median(times), 1), "per_day_ms_p95": round(1000*np.percentile(times, 95), 1),
  "per_day_ms_max": round(1000*times.max(), 1), "max_day_rows": int(rows.max()),
  "trades_per_sec": int(rows.sum()/times.sum())}))
