import pandas as pd, numpy as np, json
from paths import W
b=pd.read_pickle(W+'joined_F.pkl').sort_values(['symbol','date']).reset_index(drop=True)
b['lq']=np.log(b.open/b['first'])
# usable days: positive prices, volume agrees in either convention-independent sense (qty==volume or any) -> rely on price fields
ok=(b.open>0)&(b['first']>0)
b['use']=ok
K=5; JUMP=0.015
EV=[]; FL=np.full(len(b),np.nan)
for s,g in b[b.use].groupby('symbol',sort=False):
    lq=g.lq.values; d=g.date.values; n=len(lq); idx=g.index.values
    if n<2*K: 
        FL[idx]=np.exp(np.median(lq)); continue
    back=pd.Series(lq).rolling(K).median().values          # median of t-K+1..t
    fwd=pd.Series(lq[::-1]).rolling(K).median().values[::-1]# median of t..t+K-1
    jump=np.full(n,0.0); jump[1:]=fwd[1:]-back[:-1]
    cps=[]
    i=K
    while i<n-K+1:
        if abs(jump[i])>JUMP:
            j=i+np.argmax(np.abs(jump[i:i+K]))   # local peak
            cps.append(j); i=j+K
        else: i+=1
    bounds=[0]+cps+[n]
    lev=np.empty(n)
    for a,c in zip(bounds[:-1],bounds[1:]): lev[a:c]=np.median(lq[a:c])
    FL[idx]=np.exp(lev)
    for j in cps:
        prev_last=g['last'].values[j-1]; first=g['first'].values[j]
        EV.append(dict(symbol=s,ex_date=pd.Timestamp(d[j]),prev_date=pd.Timestamp(d[j-1]),F_before=np.exp(lev[j-1]),F_after=np.exp(lev[j]),
                       raw_gap=first/prev_last, adj_gap=g.open.values[j]/g.close.values[j-1]))
b['F']=FL
b['F']=b.groupby('symbol').F.transform(lambda x:x.ffill().bfill())
ev=pd.DataFrame(EV); ev['ratio']=ev.F_after/ev.F_before
# confirmation: raw opening gap explains the factor (raw drops by ~1/ratio) while adjusted gap stays inside band
ev['implied_raw_gap']=1/ev.ratio
lr=np.log(ev.ratio); lg=np.log(ev.raw_gap); la=np.log(ev.adj_gap)
ev['confirmed']=(np.sign(lg)==-np.sign(lr))&(np.abs(lg)>=0.5*np.abs(lr))&(np.abs(la)<np.abs(lg))
ev['direction']=np.where(ev.ratio>1,'up','down')
ev.to_pickle(W+'ca_events.pkl'); b.to_pickle(W+'joined_F.pkl')
R=dict(events=len(ev),symbols=int(ev.symbol.nunique()),ratio_gt1=int((ev.ratio>1).sum()),ratio_lt1=int((ev.ratio<1).sum()),
       confirmed=int(ev.confirmed.sum()),confirmed_up=int((ev.confirmed&(ev.ratio>1)).sum()))
cu=ev[ev.confirmed&(ev.ratio>1)]
R['confirmed_up_implied_pct_quantiles']=((cu.ratio-1)*100).quantile([.1,.25,.5,.75,.9]).round(2).to_dict()
R['per_year_confirmed']=cu.groupby(cu.ex_date.dt.year).size().to_dict()
json.dump(R,open(W+'ca.json','w'),indent=1,default=str); print(json.dumps(R,indent=1,default=str))
print(ev[~ev.confirmed].sample(10,random_state=0)[['symbol','ex_date','F_before','F_after','raw_gap','adj_gap']].to_string())
print(cu.sample(10,random_state=0)[['symbol','ex_date','ratio','raw_gap','adj_gap']].to_string())
