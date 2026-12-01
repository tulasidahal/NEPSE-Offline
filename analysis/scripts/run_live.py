# Train with the leaky (nominal-date) fundamentals join, but score test rows with what would actually be published (live simulation)
import pandas as pd, numpy as np, sys, os
from features import fund_feats
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.metrics import roc_auc_score
from paths import W
OUT=W+'exp/'
p=pd.read_pickle(W+'panel_base.pkl')
if not os.path.exists(W+'F_fund_live.pkl'): fund_feats(p,'nominal_live').astype('float32').to_pickle(W+'F_fund_live.pkl')
common=[pd.read_pickle(W+f'F_{n}.pkl') for n in ['adj','fsf','mk']]
Xtr=pd.concat(common+[pd.read_pickle(W+'F_fund_nom.pkl')],axis=1); Xte=pd.concat(common+[pd.read_pickle(W+'F_fund_live.pkl')],axis=1)[Xtr.columns]
TGT={'dir1':('y_dir1','next_date',7),'dir20':('y_dir20','date20',30)}
for tgt,(ycol,endcol,emb) in TGT.items():
    key=f'{tgt}__no_pit_live'
    if os.path.exists(OUT+key+'.pkl'): continue
    base=p[ycol].notna()&(p.date>='2019-01-01')&p.valid; preds=[]
    for Y in [2021,2022,2023,2024,2025,2026]:
        ts=pd.Timestamp(f'{Y}-01-01'); te=pd.Timestamp(f'{Y+1}-01-01')
        tr=base&(p.date<ts)&(p[endcol]<ts-pd.Timedelta(days=emb)); tm=base&(p.date>=ts)&(p.date<te)
        m=HGB(max_iter=200,learning_rate=0.05,max_leaf_nodes=31,min_samples_leaf=200,l2_regularization=1.0,random_state=0).fit(Xtr[tr],p.loc[tr,ycol])
        preds.append(pd.DataFrame({'idx':p.index[tm],'year':Y,'y':p.loc[tm,ycol].values,'p':m.predict_proba(Xte[tm])[:,1],'date':p.loc[tm,'date'].values}))
    P=pd.concat(preds); P.to_pickle(OUT+key+'.pkl'); print(key,round(roc_auc_score(P.y,P.p),4),flush=True)
