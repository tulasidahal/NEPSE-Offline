"""Efficiency benchmark for three improvements to the NEPSE floorsheet pipeline.

  E1  Encoded Parquet: the hand-built store's encodings applied before writing Parquet
      (brokers as SMALLINT, prices and amounts as integer paisa, contract ID stored as the
      within-day sequence number), tried with two sort orders. Compared with the plain
      Parquet used in the paper (Table 4) on size, build time, and the same three queries.
  E2  Pre-aggregation: trades -> stock-day bars + buyer x seller x stock x day pairs.
      Daily features are computed from these two tables and checked against the
      trade-level features.
  E3  Incremental daily update: for each of the last K sessions, compare
      (a) a full rebuild of the daily feature table and its rolling features from all trades
      with (b) computing only the new session and updating the rolling features.
      Results are checked to be identical.

Usage:
  python bench_efficiency.py CSV_DIR OUT_DIR [--threads N] [--last K]
CSV_DIR holds the cleaned floorsheet_partNN_*.csv files (plain set, not Excel-safe).
OUT_DIR must be new or empty. Writes OUT_DIR/results_efficiency.json and prints it.
Needs only: duckdb.
"""
import argparse, glob, json, os, platform, statistics, sys, time
import duckdb

ap = argparse.ArgumentParser()
ap.add_argument("csv_dir"); ap.add_argument("out_dir")
ap.add_argument("--threads", type=int, default=os.cpu_count() or 1)
ap.add_argument("--last", type=int, default=10, help="sessions timed in E3")
ap.add_argument("--quick", action="store_true", help="first CSV file only, for a trial run")
a = ap.parse_args()

files = sorted(glob.glob(os.path.join(a.csv_dir, "*.csv")))
if not files:
    sys.exit("no CSV files found in " + a.csv_dir)
if a.quick:
    files = files[:1]
os.makedirs(a.out_dir, exist_ok=True)
if [f for f in os.listdir(a.out_dir) if f != "log.txt"]:
    sys.exit(f"{a.out_dir} is not empty; use a fresh OUT_DIR")

con = duckdb.connect()
con.execute(f"SET threads={a.threads}")
flist = "[" + ",".join("'" + f.replace("'", "''") + "'" for f in files) + "]"
CSV = (f"read_csv({flist}, header=true, delim=',', quote='\"', "
       "columns={'trade_date':'DATE','trade_time':'VARCHAR','sn':'BIGINT','symbol':'VARCHAR',"
       "'buyer':'VARCHAR','seller':'VARCHAR','quantity':'BIGINT','rate':'DOUBLE','amount':'DOUBLE'})")

def timed(sql, params=None):
    t = time.perf_counter()
    r = con.execute(sql, params).fetchall() if params else con.execute(sql).fetchall()
    return r, time.perf_counter() - t

def dir_bytes(d):
    return sum(os.path.getsize(p) for p in glob.glob(f"{d}/**/*.parquet", recursive=True))

def ms(x): return round(1000 * x, 1)

def stats(times):
    q = statistics.quantiles(times, n=20) if len(times) >= 20 else [max(times)] * 19
    return {"n": len(times), "total_sec": round(sum(times), 2), "median_ms": ms(statistics.median(times)),
            "p95_ms": ms(q[18]), "max_ms": ms(max(times))}

res = {"env": {"python": sys.version.split()[0], "duckdb": duckdb.__version__, "platform": platform.platform(),
               "cpu_count": os.cpu_count(), "threads": a.threads}}
try:
    res["env"]["ram_gb"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1)
except (ValueError, OSError, AttributeError):
    res["env"]["ram_gb"] = None
csv_bytes = sum(os.path.getsize(f) for f in files)

# ---------------------------------------------------------------- feature SQL
# Same daily features as the paper. {src} yields trades with columns
# trade_date, sn, symbol, buyer, seller, quantity, rate, amount; {where} filters them.
FEAT_TRADES = """
WITH t AS (SELECT * FROM {src} WHERE {where}),
s AS (SELECT symbol, trade_date, count(*) n, sum(quantity) v, sum(amount) a, min(rate) lo, max(rate) hi,
             arg_min(rate, sn) op, arg_max(rate, sn) cl,
             count(DISTINCT buyer) nb, count(DISTINCT seller) ns,
             sum(CASE WHEN buyer = seller THEN quantity ELSE 0 END) selfq
      FROM t GROUP BY symbol, trade_date),
bq AS (SELECT symbol, trade_date, buyer b, sum(quantity) q FROM t GROUP BY 1, 2, 3),
sq AS (SELECT symbol, trade_date, seller b, sum(quantity) q FROM t GROUP BY 1, 2, 3),
pr AS (SELECT symbol, trade_date, buyer, seller, sum(quantity) q FROM t WHERE buyer <> seller GROUP BY 1, 2, 3, 4)
"""
FEAT_PAIRS = """
WITH pp AS (SELECT * FROM {pairs} WHERE {where}),
s AS (SELECT b.symbol, b.trade_date, b.n, b.v, b.a, b.lo, b.hi, b.op, b.cl, x.nb, x.ns, x.selfq
      FROM (SELECT * FROM {bars} WHERE {where}) b
      JOIN (SELECT symbol, trade_date, count(DISTINCT buyer) nb, count(DISTINCT seller) ns,
                   sum(CASE WHEN buyer = seller THEN q ELSE 0 END) selfq
            FROM pp GROUP BY 1, 2) x ON b.symbol = x.symbol AND b.trade_date = x.trade_date),
bq AS (SELECT symbol, trade_date, buyer b, sum(q) q FROM pp GROUP BY 1, 2, 3),
sq AS (SELECT symbol, trade_date, seller b, sum(q) q FROM pp GROUP BY 1, 2, 3),
pr AS (SELECT symbol, trade_date, buyer, seller, q FROM pp WHERE buyer <> seller)
"""
FEAT_TAIL = """,
br AS (SELECT coalesce(bq.symbol, sq.symbol) symbol, coalesce(bq.trade_date, sq.trade_date) trade_date,
              coalesce(bq.q, 0) buy, coalesce(sq.q, 0) sell
       FROM bq FULL JOIN sq ON bq.symbol = sq.symbol AND bq.trade_date = sq.trade_date AND bq.b = sq.b),
agg AS (SELECT br.symbol, br.trade_date, sum(power(buy / s.v, 2)) buy_hhi, sum(power(sell / s.v, 2)) sell_hhi,
               max(buy - sell) / any_value(s.v) top_net_buy, sum(least(buy, sell)) / any_value(s.v) balanced
        FROM br JOIN s USING (symbol, trade_date) GROUP BY br.symbol, br.trade_date),
rc AS (SELECT p.symbol, p.trade_date, sum(least(p.q, r.q)) rq FROM pr p JOIN pr r
         ON p.symbol = r.symbol AND p.trade_date = r.trade_date AND p.buyer = r.seller AND p.seller = r.buyer
       GROUP BY 1, 2)
SELECT s.symbol, s.trade_date, n, v, a, a / v vwap, op, hi, lo, cl, nb, ns, buy_hhi, sell_hhi, top_net_buy,
       selfq / v self_cross, coalesce(rq, 0) / v recip, balanced
FROM s JOIN agg USING (symbol, trade_date) LEFT JOIN rc USING (symbol, trade_date)
ORDER BY s.symbol, s.trade_date
"""
def D(day): return f"DATE '{day}'"   # dates come from the data itself
def feat_trades(src, where): return "SELECT * FROM (" + FEAT_TRADES.format(src=src, where=where) + FEAT_TAIL + ")"
def feat_pairs(bars, pairs, where): return "SELECT * FROM (" + FEAT_PAIRS.format(bars=bars, pairs=pairs, where=where) + FEAT_TAIL + ")"

def same_rows(r1, r2, tol=1e-9):
    if len(r1) != len(r2):
        return False
    for x, y in zip(r1, r2):
        for u, v in zip(x, y):
            if isinstance(u, float) or isinstance(v, float):
                if u is None or v is None:
                    if u is not v: return False
                elif abs(u - v) > tol * max(1.0, abs(u), abs(v)): return False
            elif u != v:
                return False
    return True

CHK = ("SELECT count(*), count(DISTINCT sn), "
       "bit_xor(hash(trade_date, coalesce(trade_time,''), sn, symbol, buyer, seller, quantity, "
       "round(rate*100)::BIGINT, round(amount*100)::BIGINT)) FROM {src}")
csv_chk = con.execute(CHK.format(src=CSV)).fetchone()
res["subset"] = {"csv_files": len(files), "csv_bytes": csv_bytes, "rows": csv_chk[0], "distinct_sn": csv_chk[1]}

# ---------------------------------------------------------------- E1 storage variants
def copy_opts(extra):
    return "FORMAT PARQUET, PARTITION_BY (month), COMPRESSION ZSTD" + extra

# Same Parquet options for every variant, so only the encoding and sort order differ.
OPTION_TRIES = [", COMPRESSION_LEVEL 9, PARQUET_VERSION V2", ", COMPRESSION_LEVEL 9", ""]
OPTS_USED = None

def write_variant(name, select_sql, order_by):
    d = os.path.join(a.out_dir, name)
    tries = OPTION_TRIES if OPTS_USED is None else [OPTS_USED]
    last = None
    for extra in tries:
        if os.path.exists(d):
            for p in glob.glob(f"{d}/**/*", recursive=True)[::-1]:
                (os.remove(p) if os.path.isfile(p) else os.rmdir(p))
            os.rmdir(d)
        try:
            _, t = timed(f"COPY ({select_sql} ORDER BY {order_by}) TO '{d}' ({copy_opts(extra)})")
            return d, t, extra
        except duckdb.Error as e:
            last = e
    raise last

PLAIN_SEL = f"SELECT *, strftime(trade_date, '%Y-%m') AS month FROM {CSV}"
ENC_SEL = (f"SELECT trade_date, trade_time, (sn % 100000000)::INTEGER AS seq, symbol, "
           f"buyer::SMALLINT AS buyer, seller::SMALLINT AS seller, quantity::INTEGER AS quantity, "
           f"round(rate*100)::INTEGER AS rate_p, "
           f"(round(amount*100) - quantity * round(rate*100))::INTEGER AS amt_resid, "
           f"strftime(trade_date, '%Y-%m') AS month FROM {CSV}")

def plain_view(d): return f"read_parquet('{d}/*/*.parquet', hive_partitioning=true)"
def enc_view(d):
    # decode back to the original columns and types
    return (f"(SELECT trade_date, trade_time, "
            f"(CAST(strftime(trade_date, '%Y%m%d') AS BIGINT) * 100000000 + seq) AS sn, symbol, "
            f"buyer::VARCHAR AS buyer, seller::VARCHAR AS seller, quantity::BIGINT AS quantity, "
            f"rate_p / 100.0 AS rate, (quantity::BIGINT * rate_p + amt_resid) / 100.0 AS amount, month "
            f"FROM read_parquet('{d}/*/*.parquet', hive_partitioning=true))")

variants = [("plain", PLAIN_SEL, "trade_date, sn", plain_view),
            ("enc_date_sorted", ENC_SEL, "trade_date, seq", enc_view),
            ("enc_symbol_sorted", ENC_SEL, "symbol, trade_date, seq", enc_view)]
days = [r[0] for r in con.execute(f"SELECT DISTINCT trade_date::VARCHAR FROM {CSV} ORDER BY 1").fetchall()]
month0 = days[0][:7]
e1 = {}
ref_feat = None
for name, sel, order, view in variants:
    try:
        d, t_build, opts = write_variant(name, sel, order)
        OPTS_USED = opts
        src = view(d)
        chk = con.execute(CHK.format(src=src)).fetchone()
        r_q1, t_q1 = timed(f"SELECT symbol, sum(amount) FROM {src} GROUP BY symbol ORDER BY symbol")
        r_q2, t_q2 = timed(f"SELECT buyer, seller, sum(quantity) FROM {src} WHERE month = '{month0}' GROUP BY 1, 2")
        times = []; feats = []
        for day in days:
            r, t = timed(feat_trades(src, f"month = '{day[:7]}' AND trade_date = {D(day)}"))
            times.append(t); feats.extend(r)
        if ref_feat is None:  # first successful variant is the reference
            ref_feat = sorted(feats)
            feat_ok = True
        else:
            feat_ok = same_rows(sorted(feats), ref_feat)
        b = dir_bytes(d)
        e1[name] = {"sort": order, "options": opts.strip(", ") or "zstd default level", "bytes": b, "mb": round(b / 1e6, 1),
                    "ratio_vs_csv": round(csv_bytes / b, 2), "build_sec": round(t_build, 2),
                    "lossless": chk == csv_chk, "q1_turnover_sec": round(t_q1, 3),
                    "q2_pairs_one_month_sec": round(t_q2, 3), "daily_features": stats(times),
                    "features_match_plain": feat_ok, "stock_days": len(feats)}
        print(name, json.dumps(e1[name]), flush=True)
    except Exception as e:
        e1[name] = {"error": f"{type(e).__name__}: {e}"}
        print(name, "FAILED:", e, flush=True)
res["E1_encoded_parquet"] = e1

# ---------------------------------------------------------------- E2 pre-aggregation
try:
    best = min((k for k in e1 if k != "plain" and e1[k].get("lossless")), key=lambda k: e1[k]["bytes"], default="plain")
    SRC = (variants[[v[0] for v in variants].index(best)][3])(os.path.join(a.out_dir, best))
    con.execute(f"CREATE TABLE trades AS SELECT * FROM {SRC}")   # in memory, used by E2 and E3
    _, t_bars = timed("""CREATE TABLE bars AS
        SELECT symbol, trade_date, count(*) n, sum(quantity) v, sum(amount) a, min(rate) lo, max(rate) hi,
               arg_min(rate, sn) op, arg_max(rate, sn) cl FROM trades GROUP BY 1, 2""")
    _, t_pairs = timed("""CREATE TABLE pairs AS
        SELECT symbol, trade_date, buyer, seller, count(*) n, sum(quantity) q, sum(amount) a
        FROM trades GROUP BY 1, 2, 3, 4""")
    n_tr, n_bars, n_pairs = (con.execute(f"SELECT count(*) FROM {x}").fetchone()[0] for x in ("trades", "bars", "pairs"))
    pq_tmp = os.path.join(a.out_dir, "preagg")
    os.makedirs(pq_tmp)
    con.execute(f"COPY bars TO '{pq_tmp}/bars.parquet' (FORMAT PARQUET, COMPRESSION ZSTD)")
    con.execute(f"COPY pairs TO '{pq_tmp}/pairs.parquet' (FORMAT PARQUET, COMPRESSION ZSTD)")
    r_all_tr, t_all_tr = timed(feat_trades("trades", "TRUE"))
    r_all_pa, t_all_pa = timed(feat_pairs("bars", "pairs", "TRUE"))
    tt, tp = [], []
    for day in days:
        _, x = timed(feat_trades("trades", f"trade_date = {D(day)}")); tt.append(x)
        _, y = timed(feat_pairs("bars", "pairs", f"trade_date = {D(day)}")); tp.append(y)
    res["E2_preaggregation"] = {
        "source": best, "trade_rows": n_tr, "bar_rows": n_bars, "pair_rows": n_pairs,
        "row_reduction": round(n_tr / (n_bars + n_pairs), 1),
        "build_sec": round(t_bars + t_pairs, 2),
        "parquet_mb": round(dir_bytes(pq_tmp) / 1e6, 1),
        "all_sessions_features_sec": {"from_trades": round(t_all_tr, 3), "from_preagg": round(t_all_pa, 3),
                                      "speedup": round(t_all_tr / t_all_pa, 1)},
        "per_session_features": {"from_trades": stats(tt), "from_preagg": stats(tp),
                                 "median_speedup": round(statistics.median(tt) / statistics.median(tp), 1)},
        "features_match": same_rows(r_all_tr, r_all_pa) and same_rows(sorted(r_all_tr), ref_feat)}
    print("E2", json.dumps(res["E2_preaggregation"]), flush=True)
except Exception as e:  # keep the other experiments
    res["E2_preaggregation"] = {"error": f"{type(e).__name__}: {e}"}
    print("E2_preaggregation FAILED:", e, flush=True)

# ---------------------------------------------------------------- E3 incremental daily update
try:
    # Rolling features on top of the daily table: 20-session mean turnover and 60-session volume z-score,
    # both over each symbol's own last traded sessions.
    ROLL = """SELECT symbol, trade_date, a, v,
      avg(a) OVER w20 AS turn20,
      (v - avg(v) OVER w60) / nullif(stddev_samp(v) OVER w60, 0) AS vz60
    FROM {f}
    WINDOW w20 AS (PARTITION BY symbol ORDER BY trade_date ROWS BETWEEN 19 PRECEDING AND CURRENT ROW),
           w60 AS (PARTITION BY symbol ORDER BY trade_date ROWS BETWEEN 59 PRECEDING AND CURRENT ROW)"""
    K = min(a.last, len(days) - 1)
    start = len(days) - K
    # state before the timed window: bars, pairs and daily features for all earlier sessions only
    con.execute(f"CREATE TABLE bars3 AS SELECT * FROM bars WHERE trade_date < {D(days[start])}")
    con.execute(f"CREATE TABLE pairs3 AS SELECT * FROM pairs WHERE trade_date < {D(days[start])}")
    con.execute(f"CREATE TABLE F AS {feat_pairs('bars3', 'pairs3', f'trade_date < {D(days[start])}')}")
    INC_ROLL = lambda day: ROLL.format(f=f"""(SELECT * FROM F WHERE symbol IN (SELECT symbol FROM F WHERE trade_date = {D(day)})
                                 QUALIFY row_number() OVER (PARTITION BY symbol ORDER BY trade_date DESC) <= 60)""")
    full_t, inc_t, ok = [], [], True
    for day in days[start:]:
        # (a) full rebuild: daily features from all trades up to this session, then rolling features
        t0 = time.perf_counter()
        con.execute("DROP TABLE IF EXISTS F_full")
        con.execute(f"CREATE TABLE F_full AS {feat_trades('trades', f'trade_date <= {D(day)}')}")
        r_full = con.execute(f"SELECT * FROM ({ROLL.format(f='F_full')}) WHERE trade_date = {D(day)} ORDER BY symbol").fetchall()
        full_t.append(time.perf_counter() - t0)
        # (b) incremental: aggregate only the new session's trades, compute its features, update rolling features
        t0 = time.perf_counter()
        con.execute(f"""INSERT INTO bars3 SELECT symbol, trade_date, count(*), sum(quantity), sum(amount), min(rate),
                       max(rate), arg_min(rate, sn), arg_max(rate, sn) FROM trades WHERE trade_date = {D(day)}
                       GROUP BY 1, 2""")
        con.execute(f"""INSERT INTO pairs3 SELECT symbol, trade_date, buyer, seller, count(*), sum(quantity), sum(amount)
                       FROM trades WHERE trade_date = {D(day)} GROUP BY 1, 2, 3, 4""")
        con.execute(f"INSERT INTO F {feat_pairs('bars3', 'pairs3', f'trade_date = {D(day)}')}")
        r_inc = con.execute(f"SELECT * FROM ({INC_ROLL(day)}) WHERE trade_date = {D(day)} ORDER BY symbol").fetchall()
        inc_t.append(time.perf_counter() - t0)
        ok = ok and same_rows(r_full, r_inc)
    res["E3_incremental_update"] = {
        "sessions_timed": K, "first_timed": days[start], "last_timed": days[-1],
        "note": "incremental time covers aggregating the new session's trades, its daily features, and the rolling update",
        "full_rebuild": stats(full_t), "incremental": stats(inc_t),
        "median_speedup": round(statistics.median(full_t) / statistics.median(inc_t), 1),
        "results_match": ok}
    print("E3", json.dumps(res["E3_incremental_update"]), flush=True)
except Exception as e:  # keep the other experiments
    res["E3_incremental_update"] = {"error": f"{type(e).__name__}: {e}"}
    print("E3_incremental_update FAILED:", e, flush=True)

json.dump(res, open(os.path.join(a.out_dir, "results_efficiency.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
