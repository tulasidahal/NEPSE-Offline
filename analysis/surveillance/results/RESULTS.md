# NEPSE floorsheet surveillance prototype — results

Hardware: 2 vCPU, 8 GB RAM cloud VM. Python 3.13 with numpy, pandas and scikit-learn only
(no DuckDB, Arrow or Spark were available in this environment).
Data: 95,688,748 cleaned trades, 1 Oct 2018 – 5 Nov 2026, 649 symbols, 95 broker codes.
Jul–Sep 2026 is excluded because its contract IDs were destroyed in the source export.

## 1. Ingestion and cleaning (from the merge run)

| Item | Value |
|---|---|
| Source files | 249 original exports (212 daily SQL dumps, 1 SQL file, 36 quarterly CSVs) + 6 CSV copies of these delivered again |
| Duplicates removed (same contract ID, multiple sources) | 1,382,064 (1,324,570 from two files delivered twice; 57,494 reported by two independent exports) |
| Contract-ID conflicts (same ID, different trade details) | 0 |
| Rows with invalid price (0) dropped | 8 |
| Rows from a damaged export superseded by a clean source | 1,048,576 |
| Rows dropped because the ID was unrecoverable | 1,028,760 |
| Final unique contract IDs | 95,688,748 (verified: 0 repeats across the full set) |

## 2. Columnar store (`scripts/build_store.py`, `scripts/store.py`)

Month partitions; dictionary-encoded symbols and brokers; delta-encoded contract IDs;
prices stored as integer paisa; amount stored as a residual from quantity × rate.

| Metric | Value |
|---|---|
| CSV size | 5.30 GB |
| Store size | 438 MB (12.1× smaller) |
| Build time | 201 s |
| Round-trip check | 95,688,748 rows read back exactly (all columns) |
| Full-history turnover by symbol, store | 3.76 s |
| Same query over the CSV files | 35.3 s (store ≈ 9.4× faster, results identical) |
| Broker × broker volume matrix, one month | 0.17 s |

## 3. Incremental daily feature store (`scripts/features.py`)

One row per (date, symbol): volume, trades, turnover, VWAP, open/close/high/low, buyer and
seller counts, buy/sell HHI, top net-buyer share, self-cross share, reciprocal share,
balanced-churn share, average trade size.

| Metric | Value |
|---|---|
| Feature rows | 430,686 over 1,780 trading days |
| Full rebuild | 63 s |
| Time to add one new day | median 32 ms, p95 43 ms, max 75 ms |
| Largest day | 311,518 trades |
| Throughput | ≈ 1.6 million trades / s |

## 4. Exact counting vs sketches (`scripts/sketch_eval.py`)

Key = (symbol, buyer, seller), volume over the full history.

| Method | Memory | Update time (full history) | Error on 1,000 heaviest keys |
|---|---|---|---|
| Exact dense tensor | 46.9 MB | 1.6 s | 0 |
| Count-Min, w=2^14, d=4 | 0.5 MB | — | mean 131 % |
| Count-Min, w=2^16, d=4 | 2.1 MB | — | mean 31 % |
| Count-Min, w=2^18, d=4 | 8.4 MB | — | mean 7 %, max 144 % |

(All three sketches together took 9.0 s to update.) Finding: with only 95 brokers the
exact key space is 5.9 M cells, so exact counting is cheaper and more accurate than
sketching. Sketches are not needed at this exchange's scale.

## 5. Detection, with synthetic ring injection (`scripts/detect_eval.py`)

Setup: 2025 trading days; warm-up history from Sep–Dec 2024. 150 synthetic wash-trade rings
(2–3 brokers trading round the ring at ≈VWAP) injected per run into random active
(symbol, day) cells (prior 60-day median ≥ 20 trades). Population: 56,748 active cells.
Injection size = 10 %, 30 % or 100 % of the symbol's 20-day median volume.

Detectors: D0 volume spike (baseline); D1 robust-z rules on reciprocal, self-cross and
balanced-churn shares; D2 isolation forest; D3 densest subgraph on balanced brokers;
D4 rank ensemble of D1–D3.

ROC AUC:

| Injection | D0 volume | D1 rules | D2 iForest | D3 dense | D4 ensemble |
|---|---|---|---|---|---|
| 10 % | 0.553 | **0.667** | 0.580 | 0.564 | 0.637 |
| 30 % | 0.640 | **0.792** | 0.718 | 0.642 | 0.768 |
| 100 % | 0.842 | **0.922** | 0.895 | 0.792 | 0.916 |

Recall in top 1 % of ranked cells (≈ 567 alerts):

| Injection | D0 | D1 | D2 | D3 | D4 |
|---|---|---|---|---|---|
| 10 % | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 30 % | 0.000 | 0.007 | 0.007 | **0.187** | 0.067 |
| 100 % | 0.020 | 0.187 | 0.147 | **0.487** | 0.247 |

Development note: a first version scored only 0.63 AUC (D1, 100 %), for two reasons. A
robust z-score with no floor exploded on stocks whose MAD was 0, and 3-broker cycles
(A→B→C→A) have no reciprocal pairs. A spread floor and the balanced-churn feature fixed
both.

Why precision is low: real 2025 data already contains many ring-like days. Among active
cells, the balanced-churn share has median 0.27, p90 0.48 and p99 0.70, and 8.4 % of cells
exceed 0.5. Some cells reach 0.99 with reciprocal share up to 0.90; one symbol accounts for
5 of the top 8 such days. These are review candidates, not confirmed manipulation, so the
system is positioned as ranking alerts for human review. Persistence across days (the same
symbol and brokers repeating) is the next feature to add.

## 6. Export forensics (`scripts/forensics.py`, `scripts/forensics_sim.py`)

Checks: F1 ID precision loss, F2 scientific-notation IDs, F3 spreadsheet row-cap
truncation, F4 re-formatted dates, F5 ID/date mismatch, F6 sparse days.

On the 42 real uploaded CSV files:
- `floorsheet_data_2024_Q3.csv` → F1, F3, F4 (+F6): correctly identified as Excel-damaged
- `floorsheet_data_2026_Q3.csv` → F2, F4: correctly identified as Excel-damaged
- No F1–F5 alarms on any other file
- Gap: `2026_Q3` is uniformly thin (~17k rows/day vs ~100k nearby), which a single-file check
  cannot see. A cross-source volume check is needed.

Controlled test (36 clean month files; 27 given one corruption each, 9 left clean):

| Corruption | Files | Detected | Files with another alarm |
|---|---|---|---|
| precision loss | 6 | 6 | 0 |
| scientific notation | 6 | 6 | 0 |
| row-cap truncation | 3 | 3 | 1 (F6) |
| date re-format | 6 | 6 | 2 (F6) |
| sparse days | 6 | 6 | 0 |
| clean (control) | 9 | — | 2 (F6) |

All 27 corruptions were detected. F1–F5 raised no false alarms. F6 (sparse days) is the
noisy check: it also fires on genuinely quiet trading days.

## 7. Hand-built store vs DuckDB + Parquet (same data, same machine)

Run in ChatGPT's sandbox on 14 Nov 2026: 5 CPUs, 6.2 GB RAM, Python 3.13.5, DuckDB 1.4.2.
Data: parts 30–33, 6,558,356 trades, 18 Jan – 16 Jun 2024, 97 sessions, 402 symbols, 89 brokers.
Both checks passed: Parquet checksum equals CSV (6,558,356 rows, 6,558,356 distinct IDs), and
query results match.

| Measure | NumPy store | DuckDB + Parquet (ZSTD) |
|---|---|---|
| Size (CSV 353.3 MB) | 29.2 MB (12.1×) | 58.1 MB (6.1×) |
| Build | 15.6 s | 1.96 s |
| Turnover by symbol | 0.46 s | 0.045 s |
| Same query over CSV | 1.79 s (pandas) | 0.403 s (DuckDB) |
| Buyer × seller matrix, Jan 2024 | 0.09 s | 0.027 s |
| Session features: median / p95 / max | 15.9 / 19.8 / 146.9 ms | 26.3 / 36.6 / 84.6 ms |
| Threads | 1 | 5 |

Finding: DuckDB builds 8× faster and queries 3–10× faster; the hand-built store is 2× smaller
and faster per session at the median. The feature timings differ in scope: the NumPy timing
excludes loading the month into memory, the DuckDB timing includes reading Parquet.

## 8. Efficiency improvements (encoded Parquet, pre-aggregation, incremental update)

Run in ChatGPT's sandbox on 15 Nov 2026: 5 CPUs, 6.2 GB RAM, Python 3.13.5, DuckDB 1.4.2.
Data: parts 30–33, 6,558,356 trades, 97 sessions. All gates passed: every layout lossless
(row count, distinct IDs and checksum equal the CSV), features identical across layouts,
pre-aggregated features identical, incremental results identical to full rebuild.

| Layout (ZSTD level 9, Parquet v2) | Size | Build | Turnover | Pair matrix | Features median / p95 / max |
|---|---|---|---|---|---|
| Plain, sorted by date | 48.8 MB (7.2×) | 2.2 s | 0.024 s | 0.024 s | 26.6 / 36.7 / 82.0 ms |
| Encoded, sorted by date | 32.5 MB (10.9×) | 2.0 s | 0.042 s | 0.062 s | 31.6 / 49.6 / 139.2 ms |
| Encoded, sorted by symbol | 30.7 MB (11.5×) | 2.9 s | 0.059 s | 0.040 s | 31.4 / 49.3 / 120.4 ms |

Pre-aggregation: 30,004 bars + 4,228,940 pair rows (1.5× fewer rows); build 0.55 s; 29.7 MB.
All-session features 2.05 s → 1.45 s (1.4×); per session no gain (median 26.3 vs 26.9 ms). Not adopted.

Incremental update (last 10 sessions, 2024-06-03 to 2024-06-16): full rebuild median 1,712 ms
(p95 1,915), incremental 69 ms (p95 83), 24.7× faster. Trial on one file (history ~15 sessions): 316 ms vs 60 ms, 5.3×.

Finding: encoded Parquet is within 5% of the hand-built store (29.2 MB) and 37% smaller than plain
Parquet at the same settings, at a modest query cost. Incremental updates give the largest gain and
the gain grows with history.
