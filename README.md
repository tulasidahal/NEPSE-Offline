# NEPSE research artifact — offline reproduction

Research artifact prepared from the supplied `nepse_icde2027_project_v18.zip` for the ICDE 2027 Industry & Application Track. The computation is local: no Django server, MySQL, ClickHouse, credentials, API keys, or live market connection is required.

**Release status:** the archived aggregate results are unchanged; the raw historical inputs and manuscript were not part of v18. The adapters and smoke tests have been exercised locally, but a full real-data reproduction and manuscript-table audit have not yet been completed. Do not cite this package as an independently verified full reproduction until the original data are run and the resulting verification report is reviewed.

## 1. Download the original data

**Dataset:** [AUTHOR: insert the approved Google Drive folder URL before release].

Download the following into `data/`. You may leave all nine ZIPs compressed. Filenames with browser-added `(1)` or `(2)` suffixes are accepted for the ZIP bundles. Subdirectories are searched automatically.

```text
data/
  floorsheet_complete_verified_bundle_01_of_08.zip
  floorsheet_complete_verified_bundle_02_of_08.zip
  floorsheet_complete_verified_bundle_03_of_08.zip
  floorsheet_complete_verified_bundle_04_of_08.zip
  floorsheet_complete_verified_bundle_05_of_08.zip
  floorsheet_complete_verified_bundle_06_of_08_part_A.zip
  floorsheet_complete_verified_bundle_06_of_08_part_B.zip
  floorsheet_complete_verified_bundle_07_of_08.zip
  floorsheet_complete_verified_bundle_08_of_08.zip
  adjusted_ohlcv.sql
  fundamentals.sql
  SHA256SUMS                         # author-generated, recommended
```

| Source | Required original coverage |
|---|---:|
| Canonical floorsheet CSV parts | 61 |
| Floorsheet rows | 95,688,748 |
| Vendor OHLCV rows | 540,011 |
| Fundamentals rows | 5,625 |
| Panel dates (equities) | 2018-10-01 to 2026-11-05 |

The vendor OHLCV must include index rows with symbol `NEPSE`. It is the adjusted vendor series used by the original code. The historical v18 engine infers adjustment factors and raw-equivalent prices using floorsheet prices; a separate unadjusted OHLCV dump is **not an input to the original pipeline**. Keep it outside this artifact unless needed for other research.

The loader accepts ordinary uncompressed `.sql` exports (INSERT statements with explicit columns or a multiline CREATE TABLE schema) or `.csv` files. Names containing `daywiseadjusted`, `livedata_adjusted`, `adjusted_ohlcv` or `ohlcv`, and `fundamentals`, `symbolfundamentaldataall`, `fundamental_symbol_data_all`, or `fund_raw` are recognized. If there are multiple matching files or an unfamiliar name, pass the path explicitly. If a SQL dump has multiple tables, select the table using `--ohlcv-table` or `--fundamentals-table`. Do not supply an arbitrary full production database dump.

Required bar columns after mapping: `symbol`, `dt` (or `date`), `open`, `high`, `low`, `close`, `volume`; index rows must already be present. Optional metadata `id`, `ltp`, `sector_id` is not used by the forecasting code. Required fundamental columns: `symbol`, `date`, `eps`, `roe`, `debt_to_equity`, `revenue_growth`, `pe_ratio`, `pb_ratio`, `sector_id`. The adapter accepts common aliases and mixed ISO calendar dates, 9- or 10-digit Unix seconds and 12- or 13-digit Unix milliseconds within the same date column (including pre-2001 records). Invalid or missing dates fail with the input filename and example row indices. It does not guess ambiguous columns, deduplicate bars, or silently truncate new snapshots. The original nominal-date + 61-day availability proxy is retained; do not substitute a new publication calendar for the paper's original experiment.

The floorsheet adapter accepts direct ZIP members or extracted CSVs named `floorsheet_partNN_YYYY-MM-DD_to_YYYY-MM-DD.csv` with the original nine-column header. It ignores Excel-safe paths, detects conflicting duplicate part numbers, checks full coverage and preserves original trade order and bytes. Archives containing nested archives or a different schema need to be unpacked into their canonical plain CSVs first. The actual nine archives have not been supplied for this release, so their exact member layout has not been confirmed.

## 2. Install and run

Use Python **3.13** (original model and efficiency run: 3.13.5). Python 3.12 may also be usable but has not been tested for the full dependency set or results. A local SSD, ample RAM (16 GB or more recommended) and at least 30 GB free disk are practical starting points; these are recommendations, not measured requirements. Full-market data extraction, feature generation and all model training can take substantial time. Avoid paths containing single quotes for the legacy DuckDB scripts.

Windows PowerShell, from the extracted repository:

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m unittest discover -s tests -v
.venv\Scripts\python.exe reproduce.py
.venv\Scripts\python.exe verify_reproduction.py --strict
```

Linux/macOS:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python reproduce.py
python verify_reproduction.py --strict
```

On Linux you can install a compatible CPU PyTorch wheel from the official CPU index before installing the requirements if you do not need CUDA. The model comparison uses the recorded CPU sequence experiments. No cloud services are used by the computation.

To validate inputs without running experiments:

```bash
python reproduce.py --check-data --run-dir runs/input_check
```

This extracts the canonical CSVs and checks counts, so it requires disk space. The input-check run does not count as a reproduction. Each run uses a new output directory to prevent stale predictions or reference files from passing as freshly computed results.

For unusual filenames:

```bash
python reproduce.py --ohlcv data/my_vendor_dump.sql --fundamentals data/my_fund_dump.sql
```

Select individual experiments, with a separate run directory for each:

```bash
python reproduce.py --stage forecast --run-dir runs/forecast
python reproduce.py --stage surveillance --run-dir runs/surveillance
python reproduce.py --stage efficiency --run-dir runs/efficiency
python reproduce.py --stage models --run-dir runs/models
python verify_reproduction.py --run-dir runs/forecast --strict
```

`models` also runs the forecasting pipeline, which generates the required features. Repeating `--stage` selects multiple stages. Running without `--stage` selects all four main stages. The original-export forensics experiment requires the original damaged/uncleaned exports, not the cleaned historical corpus. If available and cleared for use, place them in a separate `original_exports/` folder and run:

```bash
python reproduce.py --stage forensics-real --original-exports original_exports --run-dir runs/forensics_real
```

## 3. What is reproduced

| Stage | Computation | Archived results |
|---|---|---|
| forecast | Trade/broker features, reconciliation, inferred corporate actions, panel and features, HGB ablations, LR baseline, shuffled and walk-forward evaluation, live simulation, conformal intervals, figure | `analysis/results/*.json` |
| surveillance | Dictionary/delta store, round trip, turnover queries, daily features, count-min sketch, synthetic ring detection, controlled export corruption | `analysis/surveillance/results/` |
| efficiency | Original January–June 2024 parts 30–33 subset, DuckDB and encoded Parquet, pre-aggregation, incremental updates | `analysis/efficiency/results/` and `analysis/surveillance/results/duckdb_comparison/` |
| models | CPU tabular and sequence model comparisons, 2021–2026 walk-forward and shuffled CV, 1,000 day-block bootstrap summaries | `model_comparison/results/` |
| forensics-real (optional) | Original export forensics | `analysis/surveillance/results/results_forensics_real.json` |

The scripts regenerate intermediate files locally, including `ohlcv.pkl`, `fund_raw.pkl`, `fs_daily.pkl`, `broker_feats.pkl`, `canon_join.pkl`, `ca_events2.pkl`, `panel_base.pkl`, and all required `F_*.pkl`. No pickle input is required from Drive. Never deserialize third-party pickle files. Only locally generated intermediates are used.

## 4. Read the verification report

```text
runs/reproduction/
  status.json
  input_manifest.json      # file hashes and observed input counts
  environment.json         # Python, dependency versions, thread setting
  commands.json            # original script commands executed
  logs/                    # stage logs, local/private
  work/                    # intermediate panel, predictions, figure and metrics
  surveillance/            # store, round-trip and detector results
  duckdb/                  # fresh benchmark results
  efficiency/              # fresh benchmark results
  models/                  # freshly trained predictions and summaries
  verification.json        # exact comparison against archived aggregate references
```

The launcher returns a nonzero exit code on an input, execution or verification failure. `MATCH` means the selected deterministic/reference checks matched, not that the entire manuscript was independently validated. `DIFFER` and `MISSING` identify the actual differences; `NOT_VERIFIED` is not a pass. Counts and Boolean correctness gates must match. Default verification uses zero absolute tolerance (with a 1e-12 relative floating-point allowance). For exploratory diagnosis only, `--float-atol` can report comparison under a stated tolerance. Do not present a relaxed pass as an exact match.

Runtime, throughput, compression size and speedup depend on the hardware, software, threading and filesystem, so their original values are kept as references and their fresh values are reported separately, not required to equal the historical measurements. The verifier checks logical benchmark gates and row counts. The original model reports span multiple software runs; the latest available v5 rows take precedence for matching model/target/protocol keys, while earlier rows fill gaps. Training libraries and CPU sequence runs can differ. The original main forecast evaluator uses 100 bootstrap resamples as in the supplied source; the model comparison uses 1,000. Do not alter seeds or thresholds to force agreement.

Some original result-generation steps were not in v18. In particular the daily aggregate merge, SQL normalization and `stats_extra.json` diagnostic calculation have been reconstructed from the visible source and result schema. Their numerical equivalence still needs the real-data run. The latest manuscript is not included; see `REPRODUCIBILITY.md` for limitations and a paper-result mapping checklist.

## 5. Data integrity and publication

Authors should generate a manifest **from the original approved files**, before uploading them:

```bash
python make_data_manifest.py
```

Upload `data/SHA256SUMS` with the dataset. Share the published checksum list in a versioned release as well so readers can detect changes. The launcher checks the supplied manifest and additionally records extracted CSV hashes. Without an author-issued checksum list, matching counts alone do not authenticate the original vintage.

Do not commit SQL dumps, raw trades, pickle files, logs, or generated results. `.gitignore` excludes them. Do not use `git add -f` on these files. Only share source data on Google Drive after confirming redistribution rights. The package deliberately does not assign a license on the authors' behalf; add the approved code license before public release. See `RELEASE_CHECKLIST.md`.

## 6. Local and CI tests

```bash
python -m unittest discover -s tests -v
```

Synthetic fixtures exercise the adapters, aggregation, broker features, compressed store, and verification logic only. They are not evidence for the paper's numerical results. GitHub Actions is configured for Windows and Ubuntu smoke tests, not full-corpus benchmarks.

## Alternative long-format fundamental dump (estimated-release)

The original wide quarterly snapshot (5,625 rows) remains required for strict paper reproduction. A separate mode accepts the corrected `fundamental_symbol_data_all` SQL dump containing `metric`, `value_1`, `date`, and `date_basis`. Place only one fundamental dump in `data/` or select it explicitly. This mode produces a new experiment, not a verified reproduction of the archived paper.

```powershell
.venv\Scripts\python.exe reproduce.py --fundamental-mode estimated-release --check-data --run-dir runs/input_check_v5
.venv\Scripts\python.exe reproduce.py --fundamental-mode estimated-release --stage forecast --run-dir runs/estimated_release
```

`nepse_repro/fundamentals.py` documents exact metric aliases and priority. Annualized EPS is preferred (generic, basic, then diluted; no TTM substitution). Conflicting observations for a selected metric are left missing. Revenue growth is used only if an explicitly named source metric exists; sector IDs remain missing because the dump contains no historical sector mapping. No financial value is fabricated. The actual supplied dump converted to 5,813 symbol-quarter rows, not 5,625. The alternative mode relaxes only the original fundamental row-count gate, not bar or trade counts. `fundamental_conversion.json` records coverage and conflicts. Publication dates are estimates (earlier dates extrapolated); PIT and simulated live joins use them directly, and the nominal ablation uses a constructed release-minus-61-days proxy. Retrospective revisions remain unverified. The verification report deliberately prevents this alternative from claiming an exact paper match, even if some reference outputs agree. The source SQL and archived reference outputs remain unchanged.
