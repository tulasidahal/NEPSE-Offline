> Historical v18 notes. For the current offline workflow, use the root README and `reproduce.py`.

# Finishing the model comparison on CPU (ChatGPT) — kit v5

ChatGPT's workspace can be reset between sessions, which deletes `model_out/preds/`.
Kit v5 protects finished work: the summary step stores each result in `model_out/summary_cache/`
(small JSON files), and later summaries keep those results even if the prediction files are gone.
**After every summary, download `model_out/summary_cache/` as a zip.** In a new session, unzip it
back into `model_out/summary_cache/` before running anything.

Every command is resumable and skips runs whose prediction file already exists.
Never change `--epochs 5 --max_train 200000` for the sequence models.

## Session plan (about 1 hour; run summary + download after each block)

Setup: replace `run_models.py` with the v5 file. Keep `work/` and pandas 3.0.2.
If you have a `summary_cache.zip` from an earlier session, unzip it into `model_out/summary_cache/`.

Block 1 — HGB reference for the paired comparisons (~4 min), then CNN (~8 min):
```
python run_models.py --work work --out model_out --models hgb --no_summary
python run_models.py --work work --out model_out --models cnn --targets dir1,price1,limup,dir20 --device cpu --epochs 5 --max_train 200000 --no_summary
python run_models.py --work work --out model_out --summary_only
```
→ download `model_out/summary_cache/` as `summary_cache.zip`.

Block 2 — LSTM and GRU on limit-up (~11 min), plus any missing 20-day runs:
```
python run_models.py --work work --out model_out --models lstm,gru --targets limup,dir20 --device cpu --epochs 5 --max_train 200000 --no_summary
python run_models.py --work work --out model_out --summary_only
```
→ download `summary_cache.zip` again.

Block 3 — TCN on next-day direction and price (~20 min), plus any missing TCN runs:
```
python run_models.py --work work --out model_out --models tcn --targets dir1,price1,limup,dir20 --device cpu --epochs 5 --max_train 200000 --no_summary
python run_models.py --work work --out model_out --summary_only
```
→ download `summary_cache.zip` again.

Note: LSTM and GRU on `dir1`/`price1` are already in the paper; they do not need rerunning.
The paired comparison with HGB is computed only when HGB's prediction file for the same target is
present in the same session, which is why Block 1 runs HGB first.

## Bring back

`summary.csv`, `by_year.json`, `log.txt`, and the final `summary_cache.zip`.
