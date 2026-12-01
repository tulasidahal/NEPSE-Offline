import pandas as pd, numpy as np, json
from paths import W
b=pd.read_pickle(W+'joined_F2.pkl').drop(columns=['conv','ag_close','ag_high','ag_low','ag_volume','fs_short','vol_raw_equiv'],errors='ignore')
R=json.load(open(W+'recon.json'))
tol=lambda a,c: np.abs(a/c-1)<=0.005
b['ag_open']=tol(b.open/b.F,b['first']); b['ag_close']=tol(b.close/b.F,b['last']); b['ag_high']=tol(b.high/b.F,b.hi); b['ag_low']=tol(b.low/b.F,b.lo)
v_raw=np.abs(b.qty/b.volume-1)<=0.005; v_adj=np.abs(b.qty/(b.volume*b.F)-1)<=0.005
disc=b.groupby('symbol').F.transform('min')<0.97
conv=pd.DataFrame({'raw':v_raw,'adj':v_adj,'symbol':b.symbol})[disc].groupby('symbol')[['raw','adj']].mean()
conv['conv']=np.where(conv.adj>conv.raw,'adjusted','raw')
R['volume_convention_symbols']=conv.conv.value_counts().to_dict()
b=b.merge(conv[['conv']],left_on='symbol',right_index=True,how='left'); b['conv']=b.conv.fillna('raw')
b['ag_volume']=np.where(b.conv=='adjusted',v_adj,v_raw)
ref=np.where(b.conv=='adjusted',b.volume*b.F,b.volume)
b['fs_short']=b.qty<ref*0.995; b['fs_excess']=b.qty>ref*1.005
F=['ag_open','ag_high','ag_low','ag_close','ag_volume']
R['agreement']={f:round(float(b[f].mean()),4) for f in F}; R['all_fields_agree']=round(float(b[F].all(axis=1).mean()),4)
R['volume_disagree']=int((~b.ag_volume).sum()); R['volume_disagree_fs_short']=int(((~b.ag_volume)&b.fs_short).sum())
# extremes: when volume agrees (complete trade set), how often is vendor range narrower than trade range?
c=b[b.ag_volume]
R['given_vol_agree']={'n':len(c),'vendor_low_above_trade_low':round(float(((c.low/c.F)>c.lo*1.005).mean()),4),
   'vendor_high_below_trade_high':round(float(((c.high/c.F)<c.hi*0.995).mean()),4),
   'vendor_low_below_trade_low':round(float(((c.low/c.F)<c.lo*0.995).mean()),4),
   'vendor_high_above_trade_high':round(float(((c.high/c.F)>c.hi*1.005).mean()),4)}
R['by_year']=b.groupby(b.date.dt.year)[F].mean().round(4).to_dict('index')
# self-trades share
R['self_trade_qty_share']=round(float(b.selfq.sum()/b.qty.sum()),4)
b.to_pickle(W+'canon_join.pkl')
json.dump(R,open(W+'recon.json','w'),indent=1,default=str)
print(json.dumps({k:R[k] for k in ['agreement','all_fields_agree','volume_convention_symbols','volume_disagree','volume_disagree_fs_short','given_vol_agree','self_trade_qty_share','by_year']},indent=1))
