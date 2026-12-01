import pandas as pd, numpy as np, sys
from features import price_feats, fs_feats, market_feats, fund_feats
from paths import W
p=pd.read_pickle(W+'panel_base.pkl')
adj=price_feats(p,p.close,p.open,p.hi_t,p.lo_t,p.volume)
adj_vendor=price_feats(p,p.close,p.open,p.high,p.low,p.volume)
raw=price_feats(p,p.close/p.F,p.open/p.F,p.hi_t/p.F,p.lo_t/p.F,p.volume)
noreg=price_feats(p,p.close,p.open,p.hi_t,p.lo_t,p.volume,band_aware=False)
fsf=fs_feats(p); mk=market_feats(p); fp=fund_feats(p,'pit'); fn=fund_feats(p,'nominal')
for name,x in dict(adj=adj,adj_vendor=adj_vendor,raw=raw,noreg=noreg,fsf=fsf,mk=mk,fund_pit=fp,fund_nom=fn).items():
    x.astype('float32').to_pickle(W+f'F_{name}.pkl'); print(name,x.shape)
# how many limit-up intraday touches does the vendor range miss (on complete-trade days)?
m=p.fs_ok&p.prev_close.notna()&p.valid
tt=(p.hi_t/p.prev_close-1)>=p.band-0.005; tv=(p.high/p.prev_close-1)>=p.band-0.005
td=(p.lo_t/p.prev_close-1)<=-(p.band-0.005); tvd=(p.low/p.prev_close-1)<=-(p.band-0.005)
import json; json.dump({'touch_up_trades':int((tt&m).sum()),'touch_up_vendor':int((tv&m).sum()),'touch_dn_trades':int((td&m).sum()),'touch_dn_vendor':int((tvd&m).sum())},open(W+'touch.json','w'))
print(json.load(open(W+'touch.json')))
