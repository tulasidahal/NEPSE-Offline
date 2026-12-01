> Historical v18 notes. For the current offline workflow, use the root README and `reproduce.py`.

# Efficiency benchmark: run guide for ChatGPT

## Input
Upload two things to ChatGPT:
1. `bench_efficiency.py` (from this zip).
2. The four cleaned floorsheet CSVs used in the last DuckDB run (the plain set, not the Excel-safe set):
   - floorsheet_part30_2024-01-18_to_2024-02-07.csv
   - floorsheet_part31_2024-02-08_to_2024-03-18.csv
   - floorsheet_part32_2024-03-19_to_2024-05-08.csv
   - floorsheet_part33_2024-05-09_to_2024-06-16.csv

   Columns: trade_date, trade_time, sn, symbol, buyer, seller, quantity, rate, amount.
   Expected: 6,558,356 rows.

## Prompt to paste into ChatGPT

```
Put the four floorsheet CSVs in a folder named csv/. Install duckdb if missing (pip install duckdb).
First run a trial on one file:
    python bench_efficiency.py csv/ out_quick/ --quick --last 5
If it prints FAILED anywhere, show me the full error and stop.
If the trial is clean, run the full benchmark:
    python bench_efficiency.py csv/ out_full/ --last 10
Do not change the script. Then give me:
  1. the full contents of out_full/results_efficiency.json
  2. everything the script printed to the console
  3. the duckdb, Python and CPU/RAM details
Put results_efficiency.json and a console log (log.txt) in a zip for download.
```

## What it measures
- **E1, encoded Parquet:**
  - The plain Parquet layout from Table 4, compared with two encoded layouts:
    - brokers stored as SMALLINT;
    - prices and amounts stored as integer paisa;
    - contract ID stored as its within-day sequence number;
    - one layout sorted by date, the other by symbol.
  - All three use the same Parquet options.
  - Reports, for each layout:
    - size and build time;
    - a lossless check (row count, distinct IDs, and a checksum against the CSV);
    - the turnover and broker-pair queries;
    - per-session feature time;
    - whether the features match the plain layout.
- **E2, pre-aggregation:**
  - Builds stock-day bars plus buyer × seller × stock × day pair totals.
  - Reports:
    - row reduction;
    - build time and size;
    - feature time from trades vs from aggregates, for all sessions and per session;
    - whether the features match.
- **E3, incremental update:**
  - Covers the last K sessions.
  - Compares a full rebuild of the daily features and rolling features (20-session turnover, 60-session volume z-score) with:
    1. aggregating only the new day;
    2. computing that day's features;
    3. updating the rolling values.
  - Reports both times, the speedup, and whether the results are identical.

## Output format
`results_efficiency.json` contains:
```
env       {python, duckdb, platform, cpu_count, threads, ram_gb}
subset    {csv_files, csv_bytes, rows, distinct_sn}
E1_encoded_parquet.{plain, enc_date_sorted, enc_symbol_sorted}
          {sort, options, bytes, mb, ratio_vs_csv, build_sec, lossless,
           q1_turnover_sec, q2_pairs_one_month_sec,
           daily_features{n,total_sec,median_ms,p95_ms,max_ms},
           features_match_plain, stock_days}
E2_preaggregation  {source, trade_rows, bar_rows, pair_rows, row_reduction, build_sec, parquet_mb,
                    all_sessions_features_sec{from_trades, from_preagg, speedup},
                    per_session_features{from_trades{...}, from_preagg{...}, median_speedup},
                    features_match}
E3_incremental_update {sessions_timed, first_timed, last_timed, note,
                       full_rebuild{...}, incremental{...}, median_speedup, results_match}
```
If any experiment fails, its entry is `{"error": "..."}` and the other experiments still run.

## Gate before the numbers go into the paper
Before using any numbers, all of these must hold:
- `subset.rows` = 6,558,356.
- Every `lossless` is true.
- Every `features_match_plain` is true.
- `E2.features_match` is true.
- `E3.results_match` is true.

Note that the plain layout here uses the same compression level as the encoded layouts. Its size may therefore differ slightly from the 58.1 MB in Table 4, which used DuckDB's default level.
