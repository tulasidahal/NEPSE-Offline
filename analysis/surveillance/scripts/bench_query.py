import sys, glob, time, json, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1]); from store import Store
st = Store(sys.argv[2]); csvdir = sys.argv[3]
res = {}
# Q1: total turnover per symbol, full history
t0 = time.time(); tot = np.zeros(len(st.symbols))
for m in st.months:
    d = st.load(m, ["sym", "qty", "rate_c", "amt_r"])
    amt = d["qty"].astype(np.int64) * d["rate_c"] + d["amt_r"]
    tot += np.bincount(d["sym"], weights=amt, minlength=len(st.symbols))
res["Q1_turnover_by_symbol_store_sec"] = round(time.time()-t0, 2)
t0 = time.time(); tc = None
for f in sorted(glob.glob(f"{csvdir}/*.csv")):
    g = pd.read_csv(f, usecols=["symbol", "amount"]).groupby("symbol").amount.sum()
    tc = g if tc is None else tc.add(g, fill_value=0)
res["Q1_turnover_by_symbol_csv_sec"] = round(time.time()-t0, 2)
s_store = pd.Series(tot/100, index=st.symbols).sort_index(); s_csv = tc.sort_index()
res["Q1_results_match"] = bool(np.allclose(s_store.loc[s_csv.index].values, s_csv.values, rtol=1e-9))
# Q2: one month, broker pair matrix
t0 = time.time(); d = st.load("2024-01", ["buy", "sell", "qty"])
M = np.zeros((len(st.brokers), len(st.brokers))); np.add.at(M, (d["buy"], d["sell"]), d["qty"])
res["Q2_broker_pair_matrix_one_month_sec"] = round(time.time()-t0, 2)
print(json.dumps(res))
