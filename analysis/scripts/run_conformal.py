import pandas as pd, numpy as np, json
from sklearn.ensemble import HistGradientBoostingRegressor as HGR
from paths import W
p=pd.read_pickle(W+'panel_base.pkl')
X=pd.concat([pd.read_pickle(W+f'F_{n}.pkl') for n in ['adj','fsf','mk','fund_pit']],axis=1)
p['date5']=p.groupby('symbol').date.shift(-5)
base=p.fwd5.notna()&p.valid&(p.date>='2019-01-01')
A=0.10; out=[]
mk=lambda q: HGR(loss='quantile',quantile=q,max_iter=200,learning_rate=0.05,max_leaf_nodes=31,min_samples_leaf=200,random_state=0)
for Y in [2021,2022,2023,2024,2025,2026]:
    ts=pd.Timestamp(f'{Y}-01-01'); te=pd.Timestamp(f'{Y+1}-01-01')
    tr_all=base&(p.date<ts)&(p.date5<ts-pd.Timedelta(days=10))
    d=p.loc[tr_all,'date']; cut=d.quantile(0.85)
    tr=tr_all&(p.date<cut-pd.Timedelta(days=10)); ca=tr_all&(p.date>=cut)
    lo=mk(A/2).fit(X[tr],p.fwd5[tr]); hi=mk(1-A/2).fit(X[tr],p.fwd5[tr])
    s=np.maximum(lo.predict(X[ca])-p.fwd5[ca],p.fwd5[ca]-hi.predict(X[ca]))
    n=ca.sum(); qhat=np.quantile(s,min(1,np.ceil((n+1)*(1-A))/n))
    tm=base&(p.date>=ts)&(p.date<te)
    L=lo.predict(X[tm]); H=hi.predict(X[tm]); y=p.fwd5[tm].values
    out.append(pd.DataFrame({'date':p.date[tm].values,'y':y,'lo_raw':L,'hi_raw':H,'lo':L-qhat,'hi':H+qhat,'year':Y}))
    print(Y,'raw cov',np.mean((y>=L)&(y<=H)).round(3),'cqr cov',np.mean((y>=L-qhat)&(y<=H+qhat)).round(3),flush=True)
O=pd.concat(out); O.to_pickle(W+'exp/conformal.pkl')
O['cov_raw']=(O.y>=O.lo_raw)&(O.y<=O.hi_raw); O['cov']=(O.y>=O.lo)&(O.y<=O.hi); O['w']=O.hi-O.lo
R={'by_year':O.groupby('year')[['cov_raw','cov','w']].mean().round(4).to_dict('index'),
   'overall':O[['cov_raw','cov','w']].mean().round(4).to_dict(),
   'post_20260420':O[O.date>='2026-04-20'][['cov_raw','cov','w']].mean().round(4).to_dict(),
   'pre_20260420_2026':O[(O.date<'2026-04-20')&(O.year==2026)][['cov_raw','cov','w']].mean().round(4).to_dict()}
json.dump(R,open(W+'conformal.json','w'),indent=1); print(json.dumps(R,indent=1))
