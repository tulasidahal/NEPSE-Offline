import pandas as pd, numpy as np, json
from paths import W
b=pd.read_pickle(W+'joined_F2.pkl').sort_values(['symbol','date'])
ev=pd.read_pickle(W+'ca_events2.pkl')
b['prev_last']=b.groupby('symbol')['last'].shift(); b['prev_close']=b.groupby('symbol').close.shift()
b['rg']=np.log(b['first']/b.prev_last); b['ag']=np.log(b.open/b.prev_close)
G={s:g for s,g in b.groupby('symbol')}
res=[]
for r in ev.itertuples():
    g=G[r.symbol]; w=g[(g.date>r.prev_date)&(g.date<=r.ex_date)]
    lr=np.log(r.ratio); best=None
    for x in w.itertuples():
        if not np.isfinite(x.rg) or not np.isfinite(x.ag): continue
        if abs(x.rg)>=0.5*abs(lr) and np.sign(x.rg)==-np.sign(lr) and abs(x.ag)<abs(x.rg)/2 and abs(x.rg+lr)<abs(x.rg)/2:
            best=x.date; break
    res.append(best)
ev['ex_date_raw']=res; ev['confirmed']=ev.ex_date_raw.notna()
ev.to_pickle(W+'ca_events2.pkl'); ev.to_csv(W+'ca_events.csv',index=False)
R=dict(candidates=len(ev),symbols=int(ev.symbol.nunique()),confirmed=int(ev.confirmed.sum()),
       confirmed_up=int((ev.confirmed&(ev.ratio>1)).sum()),confirmed_down=int((ev.confirmed&(ev.ratio<1)).sum()),
       unconfirmed=int((~ev.confirmed).sum()))
ev['size']=np.abs(np.log(ev.ratio))
R['confirm_rate_by_size']={f'{lo}-{hi}':round(float(ev[(ev['size']>=lo)&(ev['size']<hi)].confirmed.mean()),3) for lo,hi in [(0.01,0.03),(0.03,0.06),(0.06,0.15),(0.15,9)]}
cu=ev[ev.confirmed&(ev.ratio>1)]
R['confirmed_up_pct_median']=round(float(((cu.ratio-1)*100).median()),2)
R['confirmed_up_round_share']=round(float((np.abs((cu.ratio-1)*100-np.round((cu.ratio-1)*100*2)/2)<0.05).mean()),3)
json.dump(R,open(W+'ca2.json','w'),indent=1); print(json.dumps(R,indent=1))
for s,d in [('NABIL','2020-12-30'),('NABIL','2019-02-26'),('HBL','2020-01-27'),('KPCL','2023-01-01'),('CHCL','2023-12-24'),('CHCL','2023-12-21')]:
    e=ev[(ev.symbol==s)&(abs((ev.ex_date-pd.Timestamp(d)).dt.days)<=10)]
    print(s,d,e[['ex_date','ex_date_raw','ratio','confirmed']].to_dict('records'))
