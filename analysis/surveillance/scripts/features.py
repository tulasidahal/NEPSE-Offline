"""Incremental daily feature store: one row per (date, symbol).
Each day is computed only from that day's trades, so a new day is an append.
"""
import numpy as np, pandas as pd

def day_features(date, d, n_sym, n_brk):
    sym = d["sym"].astype(np.int64); b = d["buy"].astype(np.int64); s = d["sell"].astype(np.int64)
    q = d["qty"].astype(np.float64); r = d["rate_c"] / 100.0
    amt = (d["qty"].astype(np.int64) * d["rate_c"] + d["amt_r"]) / 100.0 if "amt_r" in d else q * r
    present = np.unique(sym)
    bc = lambda key, w, n: np.bincount(key, weights=w, minlength=n)
    ntr = bc(sym, None, n_sym); vol = bc(sym, q, n_sym); turn = bc(sym, amt, n_sym)
    # per (sym, broker) buy / sell quantity
    kb = sym * n_brk + b; ks = sym * n_brk + s
    buyq = bc(kb, q, n_sym * n_brk).reshape(n_sym, n_brk)
    sellq = bc(ks, q, n_sym * n_brk).reshape(n_sym, n_brk)
    with np.errstate(invalid="ignore", divide="ignore"):
        bsh = buyq / vol[:, None]; ssh = sellq / vol[:, None]
        buy_hhi = np.nansum(bsh ** 2, 1); sell_hhi = np.nansum(ssh ** 2, 1)
        net = buyq - sellq
        top_net_buy_share = net.max(1) / vol
        self_cross = bc(sym, q * (b == s), n_sym) / vol
        # reciprocal (A->B and B->A) volume within the day
        kp = (sym * n_brk + b) * n_brk + s
        pair = bc(kp, q, n_sym * n_brk * n_brk).reshape(n_sym, n_brk, n_brk)
        recip = np.minimum(pair, pair.transpose(0, 2, 1))
        idx = np.arange(n_brk); recip[:, idx, idx] = 0
        recip_share = recip.sum((1, 2)) / vol
        # balanced churn: volume from brokers that both buy and sell the stock that day
        balanced_share = np.minimum(buyq, sellq).sum(1) / vol
    # price stats: trades are in sn order within a day, so last trade ~ close
    order = np.argsort(sym, kind="stable"); ss = sym[order]; rr = r[order]
    first = np.r_[0, np.flatnonzero(np.diff(ss)) + 1]; last = np.r_[first[1:] - 1, len(ss) - 1]
    hi = np.maximum.reduceat(rr, first); lo = np.minimum.reduceat(rr, first)
    out = pd.DataFrame({
        "date": date, "sym": present,
        "n_trades": ntr[present], "volume": vol[present], "turnover": turn[present],
        "vwap": turn[present] / vol[present], "open": rr[first], "close": rr[last], "high": hi, "low": lo,
        "n_buyers": (buyq[present] > 0).sum(1), "n_sellers": (sellq[present] > 0).sum(1),
        "buy_hhi": buy_hhi[present], "sell_hhi": sell_hhi[present],
        "top_net_buy_share": top_net_buy_share[present], "self_cross_share": self_cross[present],
        "recip_share": recip_share[present], "balanced_share": balanced_share[present], "avg_trade_size": vol[present] / ntr[present]})
    return out
