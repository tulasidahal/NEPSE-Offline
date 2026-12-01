"""DuckDB + Parquet benchmark for the cleaned NEPSE floor sheet.

Runs the same measurements as the NumPy columnar store in the paper (Table 4):
  1. Parquet build time and size (month partitions, ZSTD)
  2. Round-trip check: row count + order-independent checksum, CSV vs Parquet
  3. Q1 turnover by symbol, full range: Parquet vs CSV, results compared
  4. Q2 buyer x seller volume matrix for one month
  5. Daily features per session (same features as the paper), time per session

Usage:
  python bench_duckdb.py CSV_DIR OUT_DIR [--threads N] [--month YYYY-MM]
CSV_DIR holds the cleaned floorsheet_partNN_*.csv files (the plain set, NOT the
Excel-safe set). Writes OUT_DIR/results_duckdb.json and prints it.
Needs: duckdb (pip install duckdb). Nothing else.
"""
import argparse, glob, json, os, platform, statistics, sys, time
import duckdb

ap = argparse.ArgumentParser()
ap.add_argument("csv_dir"); ap.add_argument("out_dir")
ap.add_argument("--threads", type=int, default=os.cpu_count() or 1)
ap.add_argument("--month", default=None, help="month for Q2, default = first full month in data")
a = ap.parse_args()

files = sorted(glob.glob(os.path.join(a.csv_dir, "*.csv")))
if not files:
    sys.exit("no CSV files found in " + a.csv_dir)
os.makedirs(a.out_dir, exist_ok=True)
pq_dir = os.path.join(a.out_dir, "parquet")
if os.path.exists(pq_dir) and os.listdir(pq_dir):
    sys.exit(f"{pq_dir} is not empty; use a fresh OUT_DIR")

con = duckdb.connect()
con.execute(f"SET threads={a.threads}")
flist = "[" + ",".join("'" + f.replace("'", "''") + "'" for f in files) + "]"
CSV = (f"read_csv({flist}, header=true, delim=',', quote='\"', "
       "columns={'trade_date':'DATE','trade_time':'VARCHAR','sn':'BIGINT','symbol':'VARCHAR',"
       "'buyer':'VARCHAR','seller':'VARCHAR','quantity':'BIGINT','rate':'DOUBLE','amount':'DOUBLE'})")
PQ = f"read_parquet('{pq_dir}/*/*.parquet', hive_partitioning=true)"

def timed(sql):
    t = time.perf_counter(); r = con.execute(sql).fetchall(); return r, time.perf_counter() - t

res = {"env": {"python": sys.version.split()[0], "duckdb": duckdb.__version__, "platform": platform.platform(),
               "cpu_count": os.cpu_count(), "threads": a.threads}}
try:
    res["env"]["ram_gb"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1)
except (ValueError, OSError, AttributeError):
    res["env"]["ram_gb"] = None

csv_bytes = sum(os.path.getsize(f) for f in files)

# 1. build Parquet
_, build = timed(f"""COPY (SELECT *, strftime(trade_date, '%Y-%m') AS month FROM {CSV}
                         ORDER BY trade_date, sn)
                  TO '{pq_dir}' (FORMAT PARQUET, PARTITION_BY (month), COMPRESSION ZSTD)""")
pq_bytes = sum(os.path.getsize(p) for p in glob.glob(f"{pq_dir}/**/*.parquet", recursive=True))
span = con.execute(f"SELECT min(trade_date)::VARCHAR, max(trade_date)::VARCHAR, count(DISTINCT trade_date) FROM {PQ}").fetchone()
res["subset"] = {"csv_files": len(files), "csv_bytes": csv_bytes, "first_date": span[0], "last_date": span[1], "sessions": span[2]}
res["parquet"] = {"bytes": pq_bytes, "build_sec": round(build, 2), "compression": "zstd",
                  "ratio_vs_csv": round(csv_bytes / pq_bytes, 2)}

# 2. round trip: row count + order-independent checksum over every column
CHK = ("SELECT count(*), count(DISTINCT sn), "
       "bit_xor(hash(trade_date, coalesce(trade_time,''), sn, symbol, buyer, seller, quantity, "
       "round(rate*100)::BIGINT, round(amount*100)::BIGINT)) FROM {src}")
c_csv, t_csv_chk = timed(CHK.format(src=CSV)); c_pq, t_pq_chk = timed(CHK.format(src=PQ))
res["roundtrip"] = {"csv_rows": c_csv[0][0], "parquet_rows": c_pq[0][0], "distinct_sn": c_pq[0][1],
                    "checksum_match": c_csv[0] == c_pq[0]}

# 3. Q1 turnover by symbol (cold-ish: first run of each)
q1 = "SELECT symbol, sum(amount) AS t FROM {src} GROUP BY symbol ORDER BY symbol"
r_pq, t_pq = timed(q1.format(src=PQ)); r_csv, t_csv = timed(q1.format(src=CSV))
match = len(r_pq) == len(r_csv) and all(x[0] == y[0] and abs(x[1] - y[1]) <= 1e-6 * max(1, abs(y[1]))
                                         for x, y in zip(r_pq, r_csv))
res["q1_turnover_by_symbol"] = {"parquet_sec": round(t_pq, 3), "csv_sec": round(t_csv, 3),
                                "speedup": round(t_csv / t_pq, 1), "results_match": match, "symbols": len(r_pq)}

# 4. Q2 broker x broker volume, one month (partition pruning)
month = a.month or con.execute(f"SELECT min(month) FROM {PQ}").fetchone()[0]
r2, t2 = timed(f"SELECT buyer, seller, sum(quantity) FROM {PQ} WHERE month = '{month}' GROUP BY buyer, seller")
res["q2_pair_matrix_one_month"] = {"month": month, "sec": round(t2, 3), "pairs": len(r2)}

# 5. daily features, one session at a time (same features as the paper's daily view)
con.execute(f"CREATE TEMP TABLE days AS SELECT DISTINCT trade_date FROM {PQ} ORDER BY 1")
days = [d[0] for d in con.execute("SELECT trade_date::VARCHAR FROM days").fetchall()]
FEAT = f"""
WITH t AS (SELECT * FROM {PQ} WHERE month = ? AND trade_date = ?::DATE),
s AS (SELECT symbol, count(*) n, sum(quantity) v, sum(amount) a, min(rate) lo, max(rate) hi,
             arg_min(rate, sn) op, arg_max(rate, sn) cl,
             count(DISTINCT buyer) nb, count(DISTINCT seller) ns,
             sum(CASE WHEN buyer = seller THEN quantity ELSE 0 END) selfq
      FROM t GROUP BY symbol),
bq AS (SELECT symbol, buyer b, sum(quantity) q FROM t GROUP BY 1, 2),
sq AS (SELECT symbol, seller b, sum(quantity) q FROM t GROUP BY 1, 2),
br AS (SELECT coalesce(bq.symbol, sq.symbol) symbol, coalesce(bq.q, 0) buy, coalesce(sq.q, 0) sell
       FROM bq FULL JOIN sq ON bq.symbol = sq.symbol AND bq.b = sq.b),
agg AS (SELECT br.symbol, sum(power(buy / s.v, 2)) buy_hhi, sum(power(sell / s.v, 2)) sell_hhi,
               max(buy - sell) / any_value(s.v) top_net_buy, sum(least(buy, sell)) / any_value(s.v) balanced
        FROM br JOIN s USING (symbol) GROUP BY br.symbol),
pr AS (SELECT symbol, buyer, seller, sum(quantity) q FROM t WHERE buyer <> seller GROUP BY 1, 2, 3),
rc AS (SELECT p.symbol, sum(least(p.q, r.q)) rq FROM pr p JOIN pr r
         ON p.symbol = r.symbol AND p.buyer = r.seller AND p.seller = r.buyer GROUP BY p.symbol)
SELECT s.symbol, n, v, a, a / v vwap, op, hi, lo, cl, nb, ns, buy_hhi, sell_hhi, top_net_buy,
       selfq / v self_cross, coalesce(rq, 0) / v recip, balanced
FROM s JOIN agg USING (symbol) LEFT JOIN rc USING (symbol)
"""
times = []; rows = 0
for d in days:
    t = time.perf_counter(); out = con.execute(FEAT, [d[:7], d]).fetchall(); times.append(time.perf_counter() - t)
    rows += len(out)
q = statistics.quantiles(times, n=20) if len(times) >= 20 else [max(times)] * 19
res["daily_features"] = {"sessions": len(days), "stock_days": rows, "total_sec": round(sum(times), 1),
                         "median_ms": round(1000 * statistics.median(times), 1),
                         "p95_ms": round(1000 * q[18], 1), "max_ms": round(1000 * max(times), 1)}

json.dump(res, open(os.path.join(a.out_dir, "results_duckdb.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
