import pandas as pd, numpy as np, json
from paths import W
IDX=['NEPSE','FINANCE','BANKING','HYDROPOWER','SENSITIVE','FLOAT','SENFLOAT','OTHERS','DEVBANK','HOTELS','MANUFACTURE','TRADING','MICROFINANCE','LIFEINSU','NONLIFEINSU','MUTUAL','INVESTMENT']
o=pd.read_pickle(W+'ohlcv.pkl'); o['date']=o.dt.dt.normalize()
idx=o[o.symbol=='NEPSE'][['date','close']].rename(columns={'close':'nepse'}).sort_values('date')
o=o[~o.symbol.isin(IDX)&(o.date>='2018-10-01')].drop(columns=['dt','id','sector_id','ltp'])
o=o[o.date.dt.dayofweek!=5]                                  # calendar quarantine (Saturday rows)
fs=pd.read_pickle(W+'fs_daily.pkl'); bf=pd.read_pickle(W+'broker_feats.pkl')
cj=pd.read_pickle(W+'canon_join.pkl')[['symbol','date','F','ag_volume','conv']]
p=o.merge(fs,on=['symbol','date'],how='left').merge(bf,on=['symbol','date'],how='left').merge(cj,on=['symbol','date'],how='left')
p=p.sort_values(['symbol','date']).reset_index(drop=True)
p['F']=p.groupby('symbol').F.transform(lambda x:x.ffill().bfill()).fillna(1.0)
p['valid']=(p[['open','high','low','close']]>0).all(axis=1)&(p.low<=p[['open','close']].min(axis=1)+1e-9)&(p[['open','close']].max(axis=1)<=p.high+1e-9)
p['band']=np.where(p.date>=pd.Timestamp('2026-04-20'),0.15,0.10)
p['fs_ok']=p.n.notna()&(p.ag_volume==True)
# trade-corrected range (adjusted units): use floorsheet extremes when the trade set is complete
p['hi_t']=np.where(p.fs_ok,np.maximum(p.high,p.hi*p.F),p.high); p['lo_t']=np.where(p.fs_ok,np.minimum(p.low,p.lo*p.F),p.low)
p=p.merge(idx,on='date',how='left'); p['nepse']=p.nepse.ffill()
g=p.groupby('symbol',sort=False)
p['prev_close']=g.close.shift()
p['r1']=np.log(p.close/p.prev_close)
# empirical check of band assumption
chk={}
pre=p[(p.date<'2026-04-20')&p.valid]; post=p[(p.date>='2026-04-20')&p.valid]
chk['pre_share_abs_r_gt_10.5pct']=float((pre.r1.abs()>np.log(1.105)).mean()); chk['post_share_abs_r_gt_10.5pct']=float((post.r1.abs()>np.log(1.105)).mean())
chk['post_share_abs_r_gt_15.5pct']=float((post.r1.abs()>np.log(1.155)).mean())
chk['pre_limitup_close_share']=float((pre.close>=pre.prev_close*1.095).mean()); chk['post_limitup_close_share_10']=float((post.close>=post.prev_close*1.095).mean()); chk['post_limitup_close_share_15']=float((post.close>=post.prev_close*1.145).mean())
# --- labels (always on verified adjusted series) ---
p['next_close']=g.close.shift(-1); p['next_band']=g.band.shift(-1)
p['y_dir1']=(p.next_close>p.close).astype(float); p.loc[p.next_close.isna(),'y_dir1']=np.nan
lim_ret=p.next_close/p.close-1
p['y_limup']=(lim_ret>=p.next_band-0.005).astype(float); p.loc[p.next_close.isna(),'y_limup']=np.nan
p['fwd20']=np.log(g.close.shift(-20)/p.close); p['y_dir20']=(p.fwd20>0).astype(float); p.loc[p.fwd20.isna(),'y_dir20']=np.nan
p['fwd5']=np.log(g.close.shift(-5)/p.close)
p['next_date']=g.date.shift(-1); p['date20']=g.date.shift(-20)
# raw-price labels for the "no corporate-action adjustment" ablation (what a naive pipeline would learn from)
rawc=p.close/p.F; p['raw_close']=rawc
p['y_dir1_raw']=(g.raw_close.shift(-1)>rawc).astype(float); p.loc[p.next_close.isna(),'y_dir1_raw']=np.nan
p['y_limup_raw']=((g.raw_close.shift(-1)/rawc-1)>=p.next_band-0.005).astype(float); p.loc[p.next_close.isna(),'y_limup_raw']=np.nan
p['y_dir20_raw']=(np.log(g.raw_close.shift(-20)/rawc)>0).astype(float); p.loc[p.fwd20.isna(),'y_dir20_raw']=np.nan
p.to_pickle(W+'panel_base.pkl')
json.dump(chk,open(W+'band_check.json','w'),indent=1); print(chk); print(p.shape, p.symbol.nunique())
print(p[['y_dir1','y_limup','y_dir20']].mean())
