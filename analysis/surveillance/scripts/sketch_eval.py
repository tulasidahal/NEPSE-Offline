"""Exact dense (sym,buy,sell) volume tensor vs Count-Min sketch over full history."""
import sys, time, json, numpy as np
sys.path.insert(0, sys.argv[1]); from store import Store
st = Store(sys.argv[2]); nS, nB = len(st.symbols), len(st.brokers)
K = nS * nB * nB
exact = np.zeros(K)
P = 2**61 - 1; rng = np.random.default_rng(7)
D = 4; A = rng.integers(1, 2**31, D); B = rng.integers(0, 2**31, D)
widths = [2**14, 2**16, 2**18]
cms = {W: np.zeros((D, W)) for W in widths}
t_ex = t_cm = 0
for m in st.months:
    d = st.load(m, ["sym", "buy", "sell", "qty"])
    key = (d["sym"].astype(np.int64) * nB + d["buy"]) * nB + d["sell"]; q = d["qty"].astype(np.float64)
    t = time.perf_counter(); exact += np.bincount(key, weights=q, minlength=K); t_ex += time.perf_counter() - t
    t = time.perf_counter()
    for i in range(D):
        h = (A[i] * key + B[i]) % P
        for W, C in cms.items():
            C[i] += np.bincount(h % W, weights=q, minlength=W)
    t_cm += time.perf_counter() - t
res = {"key_space": K, "exact_bytes": exact.nbytes,
       "exact_update_sec": round(t_ex, 2), "cm_update_sec_all_widths": round(t_cm, 2)}
nz = np.flatnonzero(exact); total = exact.sum()
top = nz[np.argsort(-exact[nz])[:1000]]
res["nonzero_keys"] = int(len(nz))
for W, C in cms.items():
    est = np.min(np.stack([C[i][((A[i] * top + B[i]) % P) % W] for i in range(D)]), 0)
    rel = (est - exact[top]) / exact[top]
    res[f"cm_w{W}"] = {"bytes": C.nbytes, "top1000_mean_rel_err": round(float(rel.mean()), 5),
                       "top1000_max_rel_err": round(float(rel.max()), 5)}
print(json.dumps(res, indent=1))
