import pandas as pd, numpy as np, os
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.metrics import roc_auc_score
from paths import W
OUT=W+'exp/'
p=pd.read_pickle(W+'panel_base.pkl')
ev=pd.read_pickle(W+'ca_events2.pkl'); ev=ev[ev.confirmed].copy(); ev['ex']=pd.to_datetime(ev.ex_date_raw).astype('datetime64[ns]')
ev=ev.sort_values('ex')[['symbol','ex','ratio']]
left=p[['symbol','date']].reset_index(); left['date']=left.date.astype('datetime64[ns]'); left=left.sort_values('date')
m=pd.merge_asof(left,ev,left_on='date',right_on='ex',by='symbol',direction='backward').set_index('index').sort_index()
C=pd.DataFrame(index=p.index)
C['ca_days_since']=(m.date-m.ex).dt.days; C['ca_last_logratio']=np.log(m.ratio)
C['ca_recent60']=(C.ca_days_since<=60).astype(float)
C.astype('float32').to_pickle(W+'F_cafe.pkl')
X=pd.concat([pd.read_pickle(W+f'F_{n}.pkl') for n in ['adj','fsf','mk','fund_pit','cafe']],axis=1)
for tgt,(ycol,endcol,emb) in {'dir1':('y_dir1','next_date',7),'dir20':('y_dir20','date20',30)}.items():
    key=f'{tgt}__full_ca'
    base=p[ycol].notna()&(p.date>='2019-01-01')&p.valid; preds=[]
    for Y in [2021,2022,2023,2024,2025,2026]:
        ts=pd.Timestamp(f'{Y}-01-01'); te=pd.Timestamp(f'{Y+1}-01-01')
        tr=base&(p.date<ts)&(p[endcol]<ts-pd.Timedelta(days=emb)); tm=base&(p.date>=ts)&(p.date<te)
        mdl=HGB(max_iter=200,learning_rate=0.05,max_leaf_nodes=31,min_samples_leaf=200,l2_regularization=1.0,random_state=0).fit(X[tr],p.loc[tr,ycol])
        preds.append(pd.DataFrame({'idx':p.index[tm],'year':Y,'y':p.loc[tm,ycol].values,'p':mdl.predict_proba(X[tm])[:,1],'date':p.loc[tm,'date'].values}))
    P=pd.concat(preds); P.to_pickle(OUT+key+'.pkl'); print(key,round(roc_auc_score(P.y,P.p),4),flush=True)
