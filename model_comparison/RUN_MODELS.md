> Historical v18 notes. For the current offline workflow, use the root README and `reproduce.py`.

# Prior-NEPSE models under the paper's protocol

`run_models.py` trains every model on exactly the paper's features, labels, folds and test rows
(the same as `run_exp.py`), under two protocols:
- `walk_forward`: the paper's protocol (test years 2021–2026, purged and embargoed).
- `shuffled_cv`: the random 5-fold split used in many earlier studies.

It also runs a price-level task (`price1`: next-day close), scored the way earlier NEPSE papers
score, with RMSE and MAPE, next to a persistence baseline (tomorrow's close = today's close).

## 1. Input

From your v3 pipeline's work folder (the folder `run_exp.py` reads), copy 5 files into a folder named `work/`:

| File | Made by | Holds |
|---|---|---|
| `panel_base.pkl` | `build_panel.py` | prices, labels, dates, `valid` flag |
| `F_adj.pkl` | `make_features.py` | price, limit and liquidity features |
| `F_fsf.pkl` | `make_features.py` | floorsheet broker-flow features |
| `F_mk.pkl` | `make_features.py` | market context features |
| `F_fund_pit.pkl` | `make_features.py` | point-in-time fundamentals |

If you no longer have them, rerun `build_panel.py` and then `make_features.py` from v3 first.

## 2. Where to run

| Models | Where | Why |
|---|---|---|
| persistence, hgb, mlp | ChatGPT is fine | needs only scikit-learn |
| xgboost, lightgbm, catboost | Google Colab or your computer | these packages may not be in ChatGPT |
| lstm, gru, cnn, tcn | Google Colab with a GPU (Runtime → Change runtime type → T4 GPU) | needs PyTorch; slow on CPU |

On Colab, first run: `pip install xgboost lightgbm catboost` (PyTorch is preinstalled).

## 3. Run (in this order)

```
python run_models.py --work work --out model_out --models persistence,hgb,mlp
python run_models.py --work work --out model_out --models xgboost,lightgbm,catboost
python run_models.py --work work --out model_out --models lstm,gru,cnn,tcn --device cuda
```
- `--no_summary` trains only; `--summary_only` rebuilds `summary.csv` from saved predictions (fast).
- Use the same `--out` folder every time. Finished runs are skipped, so you can rerun after a
  timeout and it continues where it stopped. The summary is rebuilt at the end of each run.
- If a run is too slow, add `--targets dir1,price1` first (the most important), or
  `--max_train 400000` to cap training rows per fold. Say so when you send the results.

**Check before trusting anything (HGB, walk-forward):**
- test rows must match exactly: 339,444 (`dir1`), 339,444 (`limup`), 331,383 (`dir20`);
- AUC must be within 0.002 of the stored values 0.5860, 0.8622, 0.5353.

Small AUC gaps are expected: HGB sums in parallel, so a different CPU count shifts the third decimal.
If a row count differs, stop: the inputs are not the paper's. Use pandas 3.x; the input files were written with it.

## 4. Models

All models use the same 53 features. Tabular models see day *t*; sequence models see days *t−19…t*.

| Key | Model | Published NEPSE / source use | Settings |
|---|---|---|---|
| `persistence` | tomorrow's close = today's | baseline (price task only) | — |
| `hgb` | histogram gradient boosting | this paper's model | 200 iterations, learning rate 0.05, 31 leaves, ≥200 rows per leaf, L2 1.0 |
| `mlp` | back-propagation network (MLP) | Gurung et al. 2024 | hidden 64→32, ReLU, Adam 1e-3, ≤100 epochs, early stopping (patience 5) |
| `xgboost` | XGBoost | Chen & Guestrin 2016 | 400 trees, depth 6, learning rate 0.05, subsample 0.8, column sample 0.8 |
| `lightgbm` | LightGBM | Ke et al. 2017 | 400 trees, 31 leaves, learning rate 0.05, ≥200 rows per leaf |
| `catboost` | CatBoost | Prokhorenkova et al. 2018 | 600 iterations, depth 6, learning rate 0.05 |
| `lstm` | LSTM | Pokhrel 2022, Gurung 2024, Giri 2025, Mishra 2026 | 1 layer, 64 units, 20-day window |
| `gru` | GRU | Pokhrel 2022, Gurung 2024, Saud & Shakya 2020, Mishra 2026 | 1 layer, 64 units, 20-day window |
| `cnn` | 1-D CNN | Pokhrel 2022 | 2 conv layers, 64 filters, kernel 3, global average pooling |
| `tcn` | temporal convolutional network | Mishra 2026; Bai et al. 2018 | 4 dilated causal blocks (dilation 1, 2, 4, 8), 64 channels, residual |

Neural models: Adam 1e-3, batch 2048, up to 8 epochs, early stopping (patience 2) on the last 10%
of each training period; features standardized on training rows only.

These are re-implementations with common settings, not exact copies of each paper's network, which
used its own inputs and targets. The paper must say so.

Not included: Temporal Fusion Transformer (heavy; optional), graph neural networks (need a stock
graph), and GARCH (a volatility model, not a direction classifier).

## 5. Output — bring back these files from `model_out/`

1. `summary.csv`
```
model,protocol,target,n_test,auc,auc_ci_low,auc_ci_high,delta_vs_hgb_low,delta_vs_hgb_high,rmse,mape,rmse_logret,train_sec
```
   - `auc`, `auc_ci_*`: classification targets (`dir1`, `limup`, `dir20`), with a 95% day-block bootstrap interval (1,000 resamples).
   - `delta_vs_hgb_*`: 95% interval for AUC(model) − AUC(hgb) on identical rows, same protocol.
   - `rmse`, `mape` (%): price target `price1`, on next-day close in NPR; `rmse_logret` on log returns.
2. `by_year.json`: AUC per test year for every classification run.
3. `env.json`: versions, CPU/GPU, and the arguments used.
4. `log.txt`: full log, including any skipped models.

The `preds/` folder holds every prediction (for bootstrap checks later); keep it, but there is no need to send it.
