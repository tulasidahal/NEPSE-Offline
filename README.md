# NEPSE-Offline

Offline research artifact for the ICDE 2027 Industry & Application Track, based on Laganisutra's Nepal Stock Exchange (NEPSE) analytics pipeline. It processes historical trade-level floorsheet data, adjusted daily OHLCV and quarterly financial statements to regenerate experimental results and compare them with archived reference results. No production database, API credentials or live market connection is required.

## What it does

| Stage | Experiments |
| --- | --- |
| `forecast` | Trade and broker features, OHLCV reconciliation, inferred corporate actions, point-in-time fundamentals, walk-forward forecasting, ablations and conformal prediction |
| `surveillance` | Compressed trade storage, round-trip correctness, turnover queries, Count-Min Sketch, synthetic broker-ring detection and controlled export corruption |
| `efficiency` | DuckDB and Parquet comparisons, pre-aggregation and incremental maintenance benchmarks |
| `models` | Tabular and sequence model comparisons, walk-forward evaluation and bootstrap confidence intervals |

## 1. Download the data

**Dataset:** [Google Drive folder URL to be added by the authors]

Download the following files into the repository's `data/` directory. Leave the floorsheet bundles compressed.

```text
data/
  floorsheet_complete_verified_bundle_01_of_08.zip
  floorsheet_complete_verified_bundle_02_of_08.zip
  floorsheet_complete_verified_bundle_03_of_08.zip
  floorsheet_complete_verified_bundle_04_of_08.zip
  floorsheet_complete_verified_bundle_05_of_08.zip
  floorsheet_complete_verified_bundle_06_of_08.zip
  floorsheet_complete_verified_bundle_07_of_08.zip
  floorsheet_complete_verified_bundle_08_of_08.zip
  adjusted_ohlcv.sql
  fundamentals.sql
  SHA256SUMS
```

The updated adapter supports the 61 `cleaned_csv_parts/floorsheet_cleaned_part_NNN.csv` members, as well as the original dated filenames. It normalizes column order and derives canonical filenames from the trade dates without changing the source ZIPs. The vendor OHLCV dump must include the `NEPSE` index. Intermediate panels and feature files (`*.pkl`) are generated locally; a separate unadjusted OHLCV dump is not needed.

| Dataset | Current input | Archived experiment |
| --- | ---: | ---: |
| Floorsheet CSV parts | 61 | 61 |
| Floorsheet trades (expected; pending full validation) | 95,688,748 | 95,688,748 |
| Vendor OHLCV rows | 540,729 | 540,011 |
| Quarterly fundamental records | 5,813 | 5,625 |

The current fundamental dump is in long format (387,474 metric rows) with estimated publication dates. Use `--fundamental-mode estimated-release` for this dataset. The current release configuration in `nepse_repro/inputs.py` must expect 540,729 vendor bars. Do not change the archived reference results to accommodate these counts.

## 2. Install

Python 3.13 is recommended. Run the commands from the repository root. An SSD, at least 16 GB RAM and 30 GB of free disk space are recommended starting points for full-market processing, not measured minimum requirements.

**Windows (PowerShell)**

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**Linux**

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The commands below use Windows PowerShell. On Linux, with the virtual environment activated, replace `.venv\Scripts\python.exe` with `python`.

## 3. Run and verify

**Step 1 — Run unit tests**

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

**Step 2 — Validate input files**

```powershell
.venv\Scripts\python.exe reproduce.py --fundamental-mode estimated-release --check-data --run-dir runs/input_check
```

This checks archive coverage, schemas, record counts and supplied checksums. It does not run the experiments.

**Step 3 — Run all experiments**

```powershell
.venv\Scripts\python.exe reproduce.py --fundamental-mode estimated-release --run-dir runs/reproduction
```

**Step 4 — Compare with archived results**

```powershell
.venv\Scripts\python.exe verify_reproduction.py --run-dir runs/reproduction --strict
```

To run individual stages, add `--stage forecast`, `--stage surveillance`, `--stage efficiency` or `--stage models` to the reproduction command. The models stage also runs forecasting. Use a new `--run-dir` for each run; the launcher does not reuse existing directories. The optional `forensics-real` stage requires the original uncleaned exports (`--original-exports original_exports`).

## 4. Inspect the results

| File (inside the selected run directory) | Contents |
| --- | --- |
| `status.json` | Input, execution and overall verification status |
| `input_manifest.json` | Observed counts and input checksums |
| `environment.json` | Python, package versions and thread setting |
| `fundamental_conversion.json` | Feature coverage, conflicts and date assumptions |
| `verification.json` | Comparison with archived aggregate results |
| `logs/`, `work/`, `surveillance/`, `duckdb/`, `efficiency/`, `models/` | Logs, generated features, predictions and experimental outputs |

`MATCH` indicates that the selected reference checks agree within the verifier's numerical comparison policy. `DIFFER` identifies mismatched results, `MISSING` identifies absent outputs, and `NOT_VERIFIED` indicates that the overall checks did not pass. `INPUTS_CHECKED` is not a completed experiment. The verifier uses zero absolute tolerance and a relative allowance of 1e-12 by default. Runtime, throughput and storage measurements are reported separately because they depend on the execution environment.

## 5. Reproducibility scope

The supplied current data and estimated-release protocol differ from the archived experiment. Estimated publication dates are used directly for availability; earlier dates are extrapolated, and the nominal ablation uses a release-minus-61-days proxy. Conflicting or unavailable fundamental values remain missing, including revenue growth and sector IDs in the current dump. Historical publication dates and retrospective revisions are not independently verified.

Consequently, a completed estimated-release run is a new experiment, not an exact reproduction of the archived paper. The verifier intentionally reports `NOT_VERIFIED` for forecasting under this mode, even if other checks match. A nonzero exit status may therefore indicate a reference mismatch rather than an execution failure; inspect `status.json` and `verification.json`.

To attempt strict reproduction of the original protocol, obtain the original wide fundamental snapshot (5,625 rows) and original OHLCV snapshot (540,011 rows), restore the corresponding expected counts in `nepse_repro/inputs.py`, and use `--fundamental-mode original` in Steps 2 and 3 with fresh run directories. That mode uses the original nominal-date + 61-day availability proxy. Counts alone do not prove dataset identity.

Full real-data reproduction and manuscript-table validation remain pending. Some original preprocessing steps were reconstructed from the archived source and result schema. See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for details. The archived aggregate results are preserved unchanged; unit tests use small synthetic fixtures and do not validate full-market findings.

## 6. Dataset integrity and publication

Authors should generate the checksum manifest once the intended dataset has been finalized and approved for sharing:

```powershell
.venv\Scripts\python.exe make_data_manifest.py
```

Publish the generated `data/SHA256SUMS` with the dataset and a versioned release. Reviewers should use the author-supplied manifest rather than regenerate it to suppress warnings. A manifest authenticates the published snapshot, not its historical provenance.

Keep raw datasets, SQL dumps, local databases, pickle files and generated run outputs outside GitHub. Publish only redistribution-approved data. See [RELEASE_CHECKLIST.md](RELEASE_CHECKLIST.md) and [CITATION.cff](CITATION.cff) for release and citation information. Add the approved code license and final paper citation before public release.
