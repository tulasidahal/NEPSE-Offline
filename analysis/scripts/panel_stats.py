"""Recalculate the descriptive panel counts archived in stats_extra.json."""
import json
import pandas as pd
from paths import WORK

p = pd.read_pickle(WORK/'panel_base.pkl')
f = pd.read_pickle(WORK/'fund_raw.pkl')
post = p.date >= '2026-04-20'
valid = p.valid
raw_ret = p.raw_close / p.groupby('symbol').raw_close.shift() - 1
adj_ret = p.close / p.prev_close - 1
stats = {}
for target in ('dir1', 'dir20', 'limup'):
    y, raw = p[f'y_{target}'], p[f'y_{target}_raw']
    mask = valid & y.notna() & raw.notna()
    stats[f'{target}_label_flip_rows'] = int((mask & (y != raw)).sum())
    if target != 'limup':
        stats[f'{target}_rows'] = int(mask.sum())
stats.update(post_rows=int(post.sum()), post_limup_true=int(p.loc[post,'y_limup'].sum()),
    post_limup_if_10pct_rule=int(((p.next_close/p.close-1 >= .095)&post).sum()),
    raw_moves_beyond_band=int((raw_ret.abs()>p.band+.005).sum()), adj_moves_beyond_band=int((adj_ret.abs()>p.band+.005).sum()),
    panel_rows=len(p), symbols=p.symbol.nunique(), valid_rows=int(valid.sum()),
    date_min=str(p.date.min().date()), date_max=str(p.date.max().date()), fs_ok_rows=int(p.fs_ok.sum()),
    fs_missing_rows=int(p.n.isna().sum()), fund_rows=len(f), fund_symbols=f.symbol.nunique())
(WORK/'stats_extra.json').write_text(json.dumps(stats, indent=2), encoding='utf-8')
