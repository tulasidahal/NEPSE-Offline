> Historical v18 notes. For the current offline workflow, use the root README and `reproduce.py`.

# NEPSE ICDE 2027 Industry Track — project bundle (14 Nov 2026)

Authors: Tulasi Dahal, Kishor Basyal (Volcus Soft, Kathmandu). Submission deadline: 1 Dec 2026.

## What is inside

| Folder | Contents |
|---|---|
| `manuscript/` | `main.tex` (IEEEtran, v9), `refs.bib` (34 cited references), `figs/offline_vs_live.pdf`, `preview_draft.pdf` (clean preview), `preview_draft_tracked.pdf` (additions since v3 in blue) |
| `analysis/scripts/` | v3 forecasting pipeline: parsing, floorsheet aggregation, reconciliation, corporate-action inference, panel, features, experiments, evaluation, figure |
| `analysis/results/` | v3 result files used in the paper (`results.json`, `recon.json`, `ca2.json`, `conformal.json`, ...) |
| `analysis/surveillance/` | floorsheet merge, columnar store, export forensics, sketch test, wash-trade detection, DuckDB benchmark: scripts, results and `RESULTS.md` |
| `model_comparison/` | `run_models.py` and `RUN_MODELS.md`: prior-NEPSE models (MLP, LSTM, GRU, CNN, TCN, XGBoost, LightGBM, CatBoost) under the paper's protocol |

## Compiling the paper

Upload `manuscript/` to Overleaf (IEEEtran is built in) and compile `main.tex`.
Additions since v3 print in blue; change the line `\showchangestrue` to `\showchangesfalse` for the final copy.
The preview PDFs here were made without IEEEtran, so page breaks will differ slightly.

## Not included, and why

`model_comparison/run_models.py` needs 5 data files from the v3 pipeline's work folder:
`panel_base.pkl`, `F_adj.pkl`, `F_fsf.pkl`, `F_mk.pkl`, `F_fund_pit.pkl`.
They existed only in the temporary workspace of the chat that built v3 (`/home/claude/work/`)
and were never exported. To get them:

1. Ask the v3 chat to zip and send them (rerunning `build_panel.py` and `make_features.py` if needed), or
2. Rebuild them from the raw sources. The floorsheet (95.7M trades, 61 CSV parts) was delivered
   separately; the vendor daily-bar table (`ohlcv.pkl`, 540,011 rows) and the quarterly
   fundamentals table (`fund_raw.pkl`, 5,625 records) must come from your own sources.

Also not included: the cleaned floorsheet CSVs themselves (5.3 GB), delivered earlier as 61 parts.

## Still to fill in the paper (red placeholders)

- Production: in operation since, users, open-source status (LaganiSutra deployment details)
- Daily-bar collection method
- Serving-gate statistics: share withheld and reasons, daily latency, delivery channel
- Confirm that only 1-day forecasts are served
- Acknowledgment: funding, data, and exact use of generative AI tools

Known inconsistency to fix: the 20-day live-simulation AUC is 0.5075 in `results.json`;
the text says 0.508 and the figure shows 0.507. Use one value in both places.

## analysis/efficiency (v18)
Benchmark of encoded Parquet, pre-aggregation and incremental daily updates (bench_efficiency.py, RUN_EFFICIENCY.md) and the verified ChatGPT results.

## v18
All author-supplied placeholders filled (LaganiSutra deployment, users, latency, horizons, data licence, acknowledgment, AI disclosure). manuscript/main_submission.tex is main.tex with change marks off: compile it with the official IEEEtran class (e.g. on Overleaf) for submission.
