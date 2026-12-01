"""Inject synthetic wash-trade rings into real 2025 trading days, then score every
(symbol, day) cell with several detectors and measure how well each ranks the injected cells.

Detectors
  D0 volume spike        : volume / median of previous 20 days         (baseline)
  D1 rules (robust z)    : max robust-z of recip_share, self_cross_share vs own 60-day history
  D2 isolation forest    : on relative features
  D3 dense subgraph      : greedy peeling densest subgraph on the reciprocal broker graph,
                           density normalised by day volume
  D4 ensemble            : mean rank of D1, D2, D3
"""
import sys, json, time, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1]); from store import Store; from features import day_features
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score

st = Store(sys.argv[2]); out_json = sys.argv[3]
nS, nB = len(st.symbols), len(st.brokers)
EVAL = [m for m in st.months if m.startswith("2025")]
HIST = [m for m in st.months if "2024-09" <= m < "2025-01"]           # warm-up history
rng = np.random.default_rng(42)

def load_days(months):
    for m in months:
        d = st.load(m, ["day", "sym", "buy", "sell", "qty", "rate_c", "amt_r"])
        day = d["day"]; bnd = np.r_[0, np.flatnonzero(np.diff(day)) + 1, len(day)]
        for s, e in zip(bnd[:-1], bnd[1:]):
            yield f"{m}-{int(day[s]):02d}", {k: v[s:e] for k, v in d.items()}

def densest_score(d):
    """Per symbol: greedy peeling densest subgraph on reciprocal-volume graph / day volume."""
    sym = d["sym"].astype(np.int64); b = d["buy"].astype(np.int64); s = d["sell"].astype(np.int64)
    q = d["qty"].astype(np.float64)
    out = {}
    for x in np.unique(sym):
        m = sym == x
        if m.sum() < 4: out[x] = 0.0; continue
        bb, ss_, qq = b[m], s[m], q[m]
        nodes = np.unique(np.r_[bb, ss_]); idx = np.searchsorted(nodes, bb); jdx = np.searchsorted(nodes, ss_)
        n = len(nodes); P = np.zeros((n, n)); np.add.at(P, (idx, jdx), qq)
        # keep only "balanced" brokers (bought ~ as much as sold): ring members are balanced
        bq = P.sum(1); sq = P.sum(0); bal = np.minimum(bq, sq) / np.maximum(np.maximum(bq, sq), 1)
        keep = bal >= 0.7
        if keep.sum() < 2: out[x] = 0.0; continue
        P = P[np.ix_(keep, keep)]; n = keep.sum()
        W = P + P.T; np.fill_diagonal(W, np.diag(P))              # symmetric flow among balanced brokers
        alive = np.ones(n, bool); deg = W.sum(1); tot = W.sum() - np.trace(W) / 2
        best = tot / n
        for _ in range(n - 1):
            i = np.flatnonzero(alive)[np.argmin(deg[alive])]
            tot -= deg[i] - W[i, i] / 2; alive[i] = False; deg -= W[:, i]
            k = alive.sum(); best = max(best, tot / k)
        out[x] = best / qq.sum()
    return out

def inject(d, x, frac, base_vol, vwap, sizes):
    """Append a ring of 2-3 brokers trading round trips in symbol x worth frac * base_vol."""
    k = rng.integers(2, 4); ring = rng.choice(nB, k, replace=False)
    target = max(frac * base_vol, 20); vol = 0; rows = []
    while vol < target:
        i = rng.integers(k); a, c = ring[i], ring[(i + 1) % k]
        qty = int(max(10, rng.choice(sizes)))
        px = int(round(vwap * 100 * (1 + rng.normal(0, 0.002))))
        rows.append((a, c, qty, px)); vol += qty
    n = len(rows); rows = np.array(rows, dtype=np.int64)
    add = {"day": np.full(n, d["day"][0], np.uint8), "sym": np.full(n, x, np.uint16),
           "buy": rows[:, 0].astype(np.uint8), "sell": rows[:, 1].astype(np.uint8),
           "qty": rows[:, 2].astype(np.uint32), "rate_c": rows[:, 3].astype(np.int32),
           "amt_r": np.zeros(n, np.int64)}
    return {k2: np.r_[d[k2], add[k2]] for k2 in d}

# ---- 1. clean features for history + eval period
t0 = time.time()
days = list(load_days(HIST + EVAL))
feat = pd.concat([day_features(dt, d, nS, nB) for dt, d in days], ignore_index=True)
eval_dates = [dt for dt, _ in days if dt >= "2025-01-01"]
print("features", len(feat), round(time.time() - t0, 1), flush=True)

# history-relative stats, computed per symbol from prior days only
feat = feat.sort_values(["sym", "date"]).reset_index(drop=True)
g = feat.groupby("sym")
for c in ["volume", "recip_share", "self_cross_share", "balanced_share", "buy_hhi", "top_net_buy_share", "n_trades"]:
    feat[c + "_med"] = g[c].transform(lambda s: s.shift(1).rolling(60, min_periods=10).median())
    feat[c + "_mad"] = g[c].transform(lambda s: (s.shift(1) - s.shift(1).rolling(60, min_periods=10).median()).abs().rolling(60, min_periods=10).median())
feat["vol_med20"] = g["volume"].transform(lambda s: s.shift(1).rolling(20, min_periods=5).median())
base = feat.set_index(["date", "sym"])

# candidate cells: eval period, enough history and activity
cand = feat[(feat.date >= "2025-01-01") & feat.vol_med20.notna() & (feat.n_trades_med >= 20)][["date", "sym"]]
print("candidate cells", len(cand), flush=True)

def score_period(inj):
    """inj: dict date -> list of (sym, frac). Returns scored DataFrame for eval cells."""
    rows = []; dens = []
    for dt, d in days:
        if dt < "2025-01-01": continue
        dd = d
        for x, frac in inj.get(dt, []):
            r = base.loc[(dt, x)]
            sizes = dd["qty"][dd["sym"] == x]
            dd = inject(dd, x, frac, r.vol_med20, r.vwap, sizes)
        f = day_features(dt, dd, nS, nB)
        ds = densest_score(dd); f["dense"] = f.sym.map(ds)
        rows.append(f)
    F = pd.concat(rows, ignore_index=True)
    hist = base.reset_index()[["date", "sym"] + [c for c in base.columns if c.endswith("_med") or c.endswith("_mad") or c == "vol_med20"]]
    F = F.merge(hist, on=["date", "sym"], how="inner")
    F = F[F.vol_med20.notna() & F.recip_share_med.notna() & (F.n_trades_med >= 20)].copy()
    eps = 1e-3
    rz = lambda c: (F[c] - F[c + "_med"]) / np.maximum(1.4826 * F[c + "_mad"], 0.05)
    F["D0_volume"] = F.volume / (F.vol_med20 + 1)
    F["D1_rules"] = np.maximum.reduce([rz("recip_share"), rz("self_cross_share"), rz("balanced_share")])
    X = np.c_[np.log1p(F.volume / (F.vol_med20 + 1)), F.recip_share, F.self_cross_share, F.buy_hhi, F.sell_hhi,
              F.top_net_buy_share, F.balanced_share, np.log1p(F.n_trades / (F.n_trades_med + 1)), rz("recip_share"), rz("self_cross_share"), rz("balanced_share")]
    X = np.nan_to_num(X)
    F["D2_iforest"] = -IsolationForest(n_estimators=200, random_state=0).fit(X).score_samples(X)
    F["D3_dense"] = F.dense
    for c in ["D0_volume", "D1_rules", "D2_iforest", "D3_dense"]:
        F[c] = F[c].replace([np.inf, -np.inf], np.nan).fillna(0)
    F["D4_ensemble"] = F[["D1_rules", "D2_iforest", "D3_dense"]].rank(pct=True).mean(1)
    return F

results = {}
for frac in [0.1, 0.3, 1.0]:
    t1 = time.time()
    pick = cand.sample(150, random_state=int(frac * 100))
    inj = {}
    for dt, x in zip(pick.date, pick.sym): inj.setdefault(dt, []).append((x, frac))
    F = score_period(inj)
    lab = pd.Series(0, index=pd.MultiIndex.from_frame(F[["date", "sym"]]))
    lab.loc[[(a, b) for a, b in zip(pick.date, pick.sym) if (a, b) in lab.index]] = 1
    y = lab.values; npos = int(y.sum())
    r = {"injected": npos, "cells": len(F)}
    for det in ["D0_volume", "D1_rules", "D2_iforest", "D3_dense", "D4_ensemble"]:
        s = F[det].values; order = np.argsort(-s)
        top1 = order[: max(1, len(s) // 100)]
        r[det] = {"auc": round(roc_auc_score(y, s), 4),
                  "precision_at_k": round(y[order[:npos]].mean(), 3),
                  "recall_at_top1pct": round(y[top1].sum() / npos, 3)}
    r["sec"] = round(time.time() - t1, 1)
    results[f"inject_{int(frac*100)}pct_of_median_volume"] = r
    print(frac, json.dumps(r), flush=True)
json.dump(results, open(out_json, "w"), indent=1)
