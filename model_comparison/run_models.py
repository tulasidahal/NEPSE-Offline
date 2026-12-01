"""Prior-NEPSE model comparison under the paper's protocol.

Reuses the v3 pipeline outputs, so every model sees the same features, labels,
walk-forward folds (2021-2026, purged + embargoed), and validated test rows as
run_exp.py. Also runs the same models under shuffled 5-fold CV, and a price-level
task (next-day close) scored with RMSE/MAPE against a persistence baseline.

Inputs (in --work):  panel_base.pkl, F_adj.pkl, F_fsf.pkl, F_mk.pkl, F_fund_pit.pkl
Outputs (in --out):  preds/<target>__<model>__<protocol>.pkl, summary.csv,
                     by_year.json, env.json, log.txt

Example:
  python run_models.py --work work --out model_out --models hgb,mlp,xgboost,lightgbm,catboost
  python run_models.py --work work --out model_out --models lstm,gru,cnn,tcn --device cuda
Re-running skips finished runs, so it can be resumed after a timeout.
"""
import argparse, json, os, sys, time, platform
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

ap = argparse.ArgumentParser()
ap.add_argument("--work", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--models", default="persistence,hgb,mlp,xgboost,lightgbm,catboost,lstm,gru,cnn,tcn")
ap.add_argument("--targets", default="dir1,limup,dir20,price1")
ap.add_argument("--protocols", default="walk_forward,shuffled_cv")
ap.add_argument("--window", type=int, default=20, help="look-back days for sequence models")
ap.add_argument("--epochs", type=int, default=8)
ap.add_argument("--batch", type=int, default=2048)
ap.add_argument("--max_train", type=int, default=0, help="cap training rows per fold (0 = all)")
ap.add_argument("--boot", type=int, default=1000, help="day-block bootstrap resamples")
ap.add_argument("--device", default="auto")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--no_summary", action="store_true", help="train only; skip the summary step")
ap.add_argument("--summary_only", action="store_true", help="skip training; rebuild summary from saved predictions")
a = ap.parse_args()

W = a.work.rstrip("/") + "/"; OUT = a.out.rstrip("/") + "/"
os.makedirs(OUT + "preds", exist_ok=True)
LOG = open(OUT + "log.txt", "a")
def log(*x):
    s = " ".join(str(v) for v in x); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()

# ---------------------------------------------------------------- data (as run_exp.py)
p = pd.read_pickle(W + "panel_base.pkl")
FAMS = ["adj", "fsf", "mk", "fund_pit"]
X = pd.concat([pd.read_pickle(W + f"F_{f}.pkl") for f in FAMS], axis=1).astype("float32")
assert len(X) == len(p), "feature files do not match the panel"
p["y_price1"] = np.log(p.next_close / p.close)
TGT = {"dir1": ("y_dir1", "next_date", 7, "cls"), "limup": ("y_limup", "next_date", 7, "cls"),
       "dir20": ("y_dir20", "date20", 30, "cls"), "price1": ("y_price1", "next_date", 7, "reg")}
YEARS = [2021, 2022, 2023, 2024, 2025, 2026]
rng_global = np.random.RandomState(a.seed)

# ---------------------------------------------------------------- models
def have(mod):
    try: __import__(mod); return True
    except Exception: return False

HGB_KW = dict(max_iter=200, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=1.0, random_state=0)

class Tab:
    """Tabular models on the row's own 53 features."""
    def __init__(self, name, kind): self.name, self.kind = name, kind
    def fit(self, Xtr, ytr):
        n, k = self.name, self.kind
        if n == "hgb":
            from sklearn.ensemble import HistGradientBoostingClassifier as C, HistGradientBoostingRegressor as R
            self.m = (C if k == "cls" else R)(**HGB_KW).fit(Xtr, ytr)
        elif n == "mlp":   # BPNN / MLP (Gurung et al.)
            from sklearn.neural_network import MLPClassifier as C, MLPRegressor as R
            self.med = np.nanmedian(Xtr, 0); self.sd = np.nanstd(Xtr, 0) + 1e-6
            Z = self._z(Xtr)
            self.m = (C if k == "cls" else R)(hidden_layer_sizes=(64, 32), alpha=1e-4, batch_size=1024,
                      learning_rate_init=1e-3, max_iter=100, early_stopping=True, n_iter_no_change=5,
                      random_state=0).fit(Z, ytr)
        elif n == "xgboost":
            import xgboost as xgb
            kw = dict(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                      min_child_weight=50, tree_method="hist", random_state=0, n_jobs=-1)
            self.m = (xgb.XGBClassifier(**kw) if k == "cls" else xgb.XGBRegressor(**kw)).fit(Xtr, ytr)
        elif n == "lightgbm":
            import lightgbm as lgb
            kw = dict(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=200, subsample=0.8,
                      subsample_freq=1, colsample_bytree=0.8, random_state=0, verbose=-1)
            self.m = (lgb.LGBMClassifier(**kw) if k == "cls" else lgb.LGBMRegressor(**kw)).fit(Xtr, ytr)
        elif n == "catboost":
            import catboost as cb
            kw = dict(iterations=600, learning_rate=0.05, depth=6, random_seed=0, verbose=0, thread_count=-1)
            self.m = (cb.CatBoostClassifier(**kw) if k == "cls" else cb.CatBoostRegressor(**kw)).fit(Xtr, ytr)
        return self
    def _z(self, A): return np.clip(np.nan_to_num((A - self.med) / self.sd), -5, 5)
    def predict(self, Xte):
        A = self._z(Xte) if self.name == "mlp" else Xte
        return self.m.predict_proba(A)[:, 1] if self.kind == "cls" else self.m.predict(A)

class Seq:
    """Sequence models (LSTM/GRU/CNN/TCN) on the last `window` days of the same features."""
    def __init__(self, name, kind): self.name, self.kind = name, kind
    def net(self, F):
        import torch.nn as nn
        H = 64
        class RNN(nn.Module):
            def __init__(s, cell): super().__init__(); s.r = cell(F, H, batch_first=True); s.o = nn.Linear(H, 1)
            def forward(s, x): h, _ = s.r(x); return s.o(h[:, -1]).squeeze(-1)
        class CNN(nn.Module):   # 1-D CNN (Pokhrel et al.)
            def __init__(s):
                super().__init__()
                s.c = nn.Sequential(nn.Conv1d(F, H, 3, padding=1), nn.ReLU(), nn.Conv1d(H, H, 3, padding=1), nn.ReLU(),
                                    nn.AdaptiveAvgPool1d(1)); s.o = nn.Linear(H, 1)
            def forward(s, x): return s.o(s.c(x.transpose(1, 2)).squeeze(-1)).squeeze(-1)
        class TCN(nn.Module):   # dilated causal convolutions with residuals (Bai et al.)
            def __init__(s):
                super().__init__(); s.inp = nn.Conv1d(F, H, 1); s.blocks = nn.ModuleList()
                for d in (1, 2, 4, 8):
                    s.blocks.append(nn.ModuleDict({"c1": nn.Conv1d(H, H, 3, dilation=d), "c2": nn.Conv1d(H, H, 3, dilation=d)}))
                s.dil = (1, 2, 4, 8); s.o = nn.Linear(H, 1)
            def forward(s, x):
                import torch.nn.functional as Fn
                h = s.inp(x.transpose(1, 2))
                for b, d in zip(s.blocks, s.dil):
                    z = Fn.relu(b["c1"](Fn.pad(h, (2 * d, 0)))); z = Fn.relu(b["c2"](Fn.pad(z, (2 * d, 0)))); h = Fn.relu(h + z)
                return s.o(h[:, :, -1]).squeeze(-1)
        return {"lstm": lambda: RNN(nn.LSTM), "gru": lambda: RNN(nn.GRU), "cnn": CNN, "tcn": TCN}[self.name]()

    def fit_predict(self, tr_rows, te_rows, Xall, yall, start, dates):
        import torch, torch.nn as nn
        dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
        torch.manual_seed(a.seed)
        med = np.nanmedian(Xall[tr_rows], 0); sd = np.nanstd(Xall[tr_rows], 0) + 1e-6
        Z = np.clip(np.nan_to_num((Xall - med) / sd), -5, 5).astype("float32")
        Zt = torch.from_numpy(Z)
        off = np.arange(a.window - 1, -1, -1)
        def windows(rows):
            ix = rows[:, None] - off[None, :]
            ix = np.maximum(ix, start[rows][:, None])      # repeat the first day before a symbol's history
            return Zt[torch.from_numpy(ix)]
        y = yall.astype("float32")
        if self.kind == "reg": ym, ys = float(np.mean(y[tr_rows])), float(np.std(y[tr_rows]) + 1e-9); y = (y - ym) / ys
        # last 10% of training dates = early-stopping validation
        cut = np.quantile(dates[tr_rows].astype("int64"), 0.9)
        fit_r = tr_rows[dates[tr_rows].astype("int64") < cut]; val_r = tr_rows[dates[tr_rows].astype("int64") >= cut]
        model = self.net(Z.shape[1]).to(dev); opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        lossf = nn.BCEWithLogitsLoss() if self.kind == "cls" else nn.MSELoss()
        def run(rows, train):
            model.train(train); tot = 0.0; outs = []
            order = rng_global.permutation(rows) if train else rows
            for i in range(0, len(order), a.batch):
                r = order[i:i + a.batch]; xb = windows(r).to(dev)
                with torch.set_grad_enabled(train):
                    o = model(xb)
                    if train:
                        l = lossf(o, torch.from_numpy(y[r]).to(dev)); opt.zero_grad(); l.backward(); opt.step(); tot += float(l) * len(r)
                    else: outs.append(o.detach().cpu().numpy())
            return tot / max(1, len(rows)) if train else np.concatenate(outs)
        def vloss():
            o = run(val_r, False)
            return float(np.mean((o - y[val_r]) ** 2)) if self.kind == "reg" else float(lossf(torch.from_numpy(o), torch.from_numpy(y[val_r])))
        best, bad, state = 1e9, 0, None
        for ep in range(a.epochs):
            run(fit_r, True); v = vloss()
            if v < best - 1e-5: best, bad, state = v, 0, {k: t.detach().clone() for k, t in model.state_dict().items()}
            else:
                bad += 1
                if bad >= 2: break
        if state: model.load_state_dict(state)
        o = run(te_rows, False)
        return (1 / (1 + np.exp(-o))) if self.kind == "cls" else o * ys + ym

SEQ = {"lstm", "gru", "cnn", "tcn"}
NEEDS = {"xgboost": "xgboost", "lightgbm": "lightgbm", "catboost": "catboost", "lstm": "torch", "gru": "torch", "cnn": "torch", "tcn": "torch"}

# ---------------------------------------------------------------- folds
def folds(tgt, protocol):
    ycol, endcol, emb, _ = TGT[tgt]
    base = p[ycol].notna() & (p.date >= "2019-01-01") & p.valid
    if protocol == "walk_forward":
        for Y in YEARS:
            ts = pd.Timestamp(f"{Y}-01-01"); te = pd.Timestamp(f"{Y+1}-01-01")
            tr = base & (p.date < ts) & (p[endcol] < ts - pd.Timedelta(days=emb))
            tm = p[ycol].notna() & (p.date >= ts) & (p.date < te) & p.valid
            yield Y, np.where(tr)[0], np.where(tm)[0]
    else:   # same split as run_exp.py's shuffled CV
        ix = np.where(base)[0]; fold = np.random.RandomState(0).randint(0, 5, len(ix))
        for k in range(5): yield k, ix[fold != k], ix[fold == k]

# ---------------------------------------------------------------- run
Xv = X.values; dates = p.date.values.astype("datetime64[ns]")
start = (np.arange(len(p)) - p.groupby("symbol", sort=False).cumcount().values).astype(np.int64)
models = [m for m in a.models.split(",") if m]
for m in models:
    if m in NEEDS and not have(NEEDS[m]): log(f"SKIP {m}: python package '{NEEDS[m]}' not installed")
models = [m for m in models if m not in NEEDS or have(NEEDS[m])]

for tgt in ([] if a.summary_only else a.targets.split(",")):
    ycol, endcol, emb, kind = TGT[tgt]
    for protocol in a.protocols.split(","):
        for m in models:
            if m == "persistence" and kind != "reg": continue
            key = f"{tgt}__{m}__{protocol}"; fn = OUT + "preds/" + key + ".pkl"
            if os.path.exists(fn): continue
            t0 = time.time(); parts = []
            yall = p[ycol].values
            for fold, tr, te in folds(tgt, protocol):
                if a.max_train and len(tr) > a.max_train: tr = np.sort(rng_global.choice(tr, a.max_train, replace=False))
                if m == "persistence": pr = np.zeros(len(te))
                elif m in SEQ: pr = Seq(m, kind).fit_predict(tr, te, Xv, np.nan_to_num(yall), start, dates)
                else: pr = Tab(m, kind).fit(Xv[tr], yall[tr]).predict(Xv[te])
                parts.append(pd.DataFrame({"idx": te, "fold": fold, "y": yall[te], "p": pr, "date": dates[te],
                                           "close": p.close.values[te], "next_close": p.next_close.values[te]}))
                log(f"{key} fold {fold}: train {len(tr)} test {len(te)} {time.time()-t0:.0f}s")
            P = pd.concat(parts); P["year"] = pd.to_datetime(P.date).dt.year; P["train_sec"] = round(time.time() - t0, 1)
            P.to_pickle(fn); log(f"DONE {key} {time.time()-t0:.0f}s")

# ---------------------------------------------------------------- summary
def _sorted(score, y):
    """Sort one score column once; reused by every bootstrap resample."""
    o = np.argsort(score, kind="mergesort"); s_ = score[o]
    return o, np.r_[0, np.cumsum(s_[1:] != s_[:-1])], y[o]

def _wauc(pre, w):
    """AUC with row weights (ties count 1/2) - equals AUC on the resampled rows."""
    o, grp, y_ = pre; w_ = w[o]
    wn = w_ * (1 - y_); wp = w_ * y_
    gneg = np.bincount(grp, weights=wn); below = np.cumsum(gneg) - gneg
    return float(np.sum(wp * (below[grp] + 0.5 * gneg[grp])) / (wp.sum() * wn.sum()))

def boot(P, Q=None, reps=a.boot):
    """Day-block bootstrap of AUC(P) or AUC(P)-AUC(Q) on identical rows (same draws as before)."""
    if Q is not None: P = P.merge(Q[["idx", "p"]], on="idx", suffixes=("", "_q"))
    codes, days = pd.factorize(P.date, sort=True); nd = len(days); y = P.y.values.astype(float)
    pa = _sorted(P.p.values, y); pb = _sorted(P.p_q.values, y) if Q is not None else None
    r = np.random.RandomState(0); out = []
    for _ in range(reps):
        w = np.bincount(r.choice(nd, nd), minlength=nd)[codes].astype(float)
        out.append(_wauc(pa, w) - (_wauc(pb, w) if pb is not None else 0))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))

if a.no_summary:
    log("training finished; summary skipped (--no_summary)"); sys.exit(0)
rows, by_year = [], {}
CACHE = OUT + "summary_cache/"; os.makedirs(CACHE, exist_ok=True)
for fn in sorted(os.listdir(OUT + "preds")):
    cf = CACHE + fn[:-4] + ".json"
    ref_fn = OUT + "preds/" + f"{fn.split('__')[0]}__hgb__{fn[:-4].split('__')[2]}.pkl"
    newest = max(os.path.getmtime(OUT + "preds/" + fn), os.path.getmtime(ref_fn) if os.path.exists(ref_fn) else 0)
    if os.path.exists(cf) and os.path.getmtime(cf) >= newest:      # resume: reuse finished files
        c = json.load(open(cf)); rows.append(c["row"])
        if c.get("by_year"): by_year[fn[:-4]] = {int(k): v for k, v in c["by_year"].items()}
        continue
    tgt, m, protocol = fn[:-4].split("__"); P = pd.read_pickle(OUT + "preds/" + fn); kind = TGT[tgt][3]
    r = {"model": m, "protocol": protocol, "target": tgt, "n_test": len(P), "train_sec": float(P.train_sec.iloc[0])}
    if kind == "cls":
        r["auc"] = round(roc_auc_score(P.y, P.p), 4); lo, hi = boot(P); r["auc_ci_low"], r["auc_ci_high"] = round(lo, 4), round(hi, 4)
        ref = OUT + f"preds/{tgt}__hgb__{protocol}.pkl"
        if m != "hgb" and os.path.exists(ref):
            Q = pd.read_pickle(ref); lo, hi = boot(P, Q); r["delta_vs_hgb_low"], r["delta_vs_hgb_high"] = round(lo, 4), round(hi, 4)
        by_year[fn[:-4]] = {int(y): round(roc_auc_score(g.y, g.p), 4) for y, g in P.groupby("year") if g.y.nunique() > 1}
    else:
        ok = P.next_close.notna() & P.close.notna() & np.isfinite(P.p)
        pred_close = P.close[ok] * np.exp(P.p[ok]); act = P.next_close[ok]
        r["rmse"] = round(float(np.sqrt(np.mean((pred_close - act) ** 2))), 3)
        r["mape"] = round(float(np.mean(np.abs(pred_close - act) / act) * 100), 3)
        r["rmse_logret"] = round(float(np.sqrt(np.mean((P.p[ok] - P.y[ok]) ** 2))), 5)
    rows.append(r); log(r)
    json.dump({"row": r, "by_year": by_year.get(fn[:-4])}, open(cf, "w"))
# keep results from earlier sessions whose prediction files are gone (cache only)
have = {fn[:-4] for fn in os.listdir(OUT + "preds")}
for cf in sorted(os.listdir(CACHE)):
    key = cf[:-5]
    if cf.endswith(".json") and key not in have:
        c = json.load(open(CACHE + cf)); r = dict(c["row"]); r["from_cache_only"] = True; rows.append(r)
        if c.get("by_year"): by_year[key] = {int(k): v for k, v in c["by_year"].items()}
        log(f"kept from cache (no prediction file this session): {key}")
cols = ["model", "protocol", "target", "n_test", "auc", "auc_ci_low", "auc_ci_high", "delta_vs_hgb_low", "delta_vs_hgb_high",
        "rmse", "mape", "rmse_logret", "train_sec", "from_cache_only"]
pd.DataFrame(rows).reindex(columns=cols).to_csv(OUT + "summary.csv", index=False)
json.dump(by_year, open(OUT + "by_year.json", "w"), indent=1)
env = {"python": sys.version.split()[0], "platform": platform.platform(), "cpu": os.cpu_count(), "args": vars(a)}
for mod in ["numpy", "pandas", "sklearn", "torch", "xgboost", "lightgbm", "catboost"]:
    try: env[mod] = __import__(mod).__version__
    except Exception: env[mod] = None
try:
    import torch; env["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
except Exception: env["gpu"] = None
json.dump(env, open(OUT + "env.json", "w"), indent=1)
log("SUMMARY written:", OUT + "summary.csv")
